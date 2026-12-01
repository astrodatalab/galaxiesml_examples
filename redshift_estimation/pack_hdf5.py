"""Prepare persistent Bitshuffle/LZ4 images for the GalaxiesML CUDA input path."""

import argparse
from contextlib import contextmanager
import errno
import hashlib
import json
from math import prod
import os
from pathlib import Path
import shutil
import tempfile
from time import monotonic

import h5py
import numpy as np

from .hdf5_cache import _row_ranges, _selected_rows
from .bitshuffle_layout import BLOCK_ELEMENTS, IMAGE_SHAPES, chunk_size_bounds
from .packed_index import prepare_packet_index


_FORMAT = "galaxiesml-bitshuffle-lz4-v1"
_STAGING_BYTES = 10 * 1024**2
_BITSHUFFLE_ID = 32008
_HDF5_MARGIN = 16 * 1024


def _supported(file):
    images = file.get("image")
    return (isinstance(images, h5py.Dataset) and images.shape is not None
            and images.shape[1:] in IMAGE_SHAPES and images.dtype.str == "<f4"
            and images.file.id == file.id and not images.is_virtual
            and not images.id.get_create_plist().get_external_count())


def supports_packing(source):
    """Check the image layout without reading image data or loading a codec."""
    with h5py.File(source, "r") as file:
        return _supported(file)


def _source_signature(path):
    stat = path.stat()
    identity = [_FORMAT, str(path), stat.st_dev, stat.st_ino, stat.st_size,
                stat.st_mtime_ns, stat.st_ctime_ns]
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


def _cache_hit(path, signature, count, rows, shape):
    """Only accept a finished file with the expected identity, rows and codec."""
    if not os.path.lexists(path):
        return False
    try:
        with h5py.File(path, "r") as file:
            if file.attrs.get("signature") == signature:
                image = file["image"]
                layout = image.id.get_create_plist()
                codec, _, options, _ = layout.get_filter(0)
                if (image.shape == (count, *shape) and image.chunks == (1, *shape)
                        and image.dtype.str == "<f4" and layout.get_nfilters() == 1
                        and codec == _BITSHUFFLE_ID and options[2:] == (4, BLOCK_ELEMENTS, 2)
                        and file.attrs["all_rows"] == (rows is None)
                        and (rows is None or np.array_equal(file["source_rows"][:], rows))):
                    return True
    except (OSError, KeyError, IndexError, ValueError, TypeError, AttributeError):
        pass
    raise FileExistsError(f"Invalid or unrelated file at cache path {path}. "
                          "Move it aside or choose another cache directory.")


@contextmanager
def _build_lock(directory, signature):
    # On Linux, serialize writers for a given source (including full vs subset).
    # The kernel releases the lock on exit or death. Keep the inode for waiters.
    if os.name == "posix":
        import fcntl
        with (directory / f".{signature}.lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield
    else:
        # Atomic no-clobber publication also protects concurrent offline Windows runs.
        yield


def _block_capacity(path, file_limit, reserve, requested, max_chunk_bytes):
    available = shutil.disk_usage(os.path.dirname(path)).free
    code = errno.ENOSPC
    if file_limit is not None:
        remaining = file_limit - os.path.getsize(path)
        if remaining < available:
            available, code = remaining, errno.EFBIG
    if available < reserve + (max_chunk_bytes if requested else 0):
        reason = "per-file size limit" if code == errno.EFBIG else "available disk space"
        raise OSError(code, f"Packed HDF5 output would exceed {reason}", path)
    return min(requested, (available - reserve) // max_chunk_bytes)


def _write_pack(path, images, signature, rows):
    count = len(images) if rows is None else len(rows)
    shape = images.shape[1:]
    block_rows = max(1, _STAGING_BYTES // (images.dtype.itemsize * prod(shape)))
    frame_bytes, max_chunk_bytes = chunk_size_bounds(shape)
    file_limit = None
    if os.name == "posix":
        import resource
        soft, _ = resource.getrlimit(resource.RLIMIT_FSIZE)
        if soft != resource.RLIM_INFINITY:
            file_limit = soft

    # Reserve the chunk index, per-image framing and optional source row map.
    index_bytes = 32 * count
    metadata = _HDF5_MARGIN + index_bytes + (0 if rows is None else rows.nbytes)
    _block_capacity(path, file_limit, metadata + count * frame_bytes, 0, max_chunk_bytes)

    try:
        import hdf5plugin
    except ImportError as error:
        raise ImportError("Preparing packed images requires hdf5plugin. "
                          "Install it with: python -m pip install hdf5plugin") from error
    if (not h5py.h5z.filter_avail(_BITSHUFFLE_ID)
            or not h5py.h5z.get_filter_info(_BITSHUFFLE_ID) & h5py.h5z.FILTER_CONFIG_ENCODE_ENABLED):
        raise ImportError("The HDF5 Bitshuffle encoder is unavailable. "
                          "Install hdf5plugin built for the active h5py/HDF5 library.")

    # HDF5 1.10 can index a fixed grid of chunks by row in a compact array.
    # Only an empty selection needs a growable first axis to permit a one-row chunk.
    with h5py.File(path, "w", libver=("v110", "v110")) as file:
        packed = file.create_dataset("image", (count, *shape), dtype="<f4",
                                     maxshape=(count or None, *shape), chunks=(1, *shape),
                                     **hdf5plugin.Bitshuffle(nelems=BLOCK_ELEMENTS, cname="lz4"))
        if rows is not None:
            file.create_dataset("source_rows", data=rows)
        file.attrs["all_rows"] = rows is None
        file.attrs["signature"] = signature
        file.flush()
        stage = np.empty((min(block_rows, count), *shape), dtype="<f4")
        start = 0
        while start < count:
            # HDF5 allocates the chunk index on its first image write. Flush each
            # block so the next budget reflects the actual compressed file size.
            reserve = _HDF5_MARGIN + (index_bytes if start == 0 else 0)
            size = _block_capacity(path, file_limit, reserve, min(block_rows, count - start),
                                   max_chunk_bytes)
            stop = start + size
            ranges = ([(start, stop)] if rows is None
                      else _row_ranges(rows[start:stop], len(images)))
            offset = 0
            for first, last in ranges:
                size = last - first
                images.read_direct(stage[offset:offset + size], np.s_[first:last])
                offset += size
            packed.write_direct(stage[:stop - start], dest_sel=np.s_[start:stop])
            file.flush()
            start = stop


def _prepare_images(source, *, rows=None, cache_dir=None):
    """Create or locate the immutable image pack."""
    source = Path(source).resolve(strict=True)
    directory = (Path(cache_dir).resolve() if cache_dir is not None
                 else source.parent / ".galaxiesml-packed")
    signature = _source_signature(source)

    def check_source_identity():
        if _source_signature(source) != signature:
            raise RuntimeError(f"Source changed during preparation of {source}. Retry preparation.")

    with h5py.File(source, "r") as file:
        if not _supported(file):
            raise ValueError(f"{source}: expected a local 64×64 or 127×127 five-band little-endian float32 "
                             "image dataset with storage in the source file")
        images = file["image"]
        count = len(images)
        rows = _selected_rows(rows, count)
        stem = f"{source.stem[:24]}-{signature}"
        full = directory / f"{stem}-full.h5"
        if rows is None:
            target = full
        else:
            rows = np.asarray(rows, dtype="<i8")
            digest = hashlib.sha256(rows).hexdigest()
            target = directory / f"{stem}-{digest}.h5"

        def cached():
            if rows is not None and _cache_hit(target, signature, len(rows), rows, images.shape[1:]):
                check_source_identity()
                return target
            if _cache_hit(full, signature, count, None, images.shape[1:]):
                check_source_identity()
                return full
            return None

        hit = cached()
        if hit is not None:
            return hit
        directory.mkdir(parents=True, exist_ok=True)
        with _build_lock(directory, signature):
            hit = cached()
            if hit is not None:
                return hit
            selected_count = count if rows is None else len(rows)
            print(f"Packing {selected_count:,} rows from {source} ...", flush=True)
            started = monotonic()
            # Close the HDF5 writer before publication. A failed/interrupted pack
            # can never become a cache hit, and a racing process cannot clobber it.
            fd, temp = tempfile.mkstemp(prefix=".pack-", suffix=".partial", dir=directory)
            os.close(fd)
            try:
                _write_pack(temp, images, signature, rows)
                with open(temp, "r+b") as completed:
                    os.fsync(completed.fileno())
                check_source_identity()
                try:
                    os.link(temp, target)
                except FileExistsError:
                    if not _cache_hit(target, signature, selected_count, rows, images.shape[1:]):
                        raise
            finally:
                os.unlink(temp)
            mib = target.stat().st_size / 1024**2
            print(f"Prepared {mib:,.1f} MiB in {monotonic() - started:,.2f} seconds.", flush=True)
        return target


def prepare_packed(source, *, rows=None, cache_dir=None):
    """Return the image pack for physical source rows and prepare its packet index.

    A full pack has the root attribute `all_rows=True` and can serve any subset.
    A subset has `all_rows=False` and `source_rows[i]` gives the original index
    of packed image i. Labels and other metadata remain in the source file.
    """
    pack = _prepare_images(source, rows=rows, cache_dir=cache_dir)
    prepare_packet_index(pack, _build_lock(pack.parent, pack.stem))
    return pack


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path, help="Source HDF5 training or validation files")
    parser.add_argument("--cache-dir", type=Path, help="Default: .galaxiesml-packed beside each source")
    args = parser.parse_args(argv)
    for source in args.sources:
        try:
            path = prepare_packed(source, cache_dir=args.cache_dir)
        except (OSError, ValueError, ImportError, RuntimeError) as error:
            parser.exit(1, f"{source}: {error}\n")
        print(f"Packed image file ready at {path}", flush=True)


if __name__ == "__main__":
    main()
