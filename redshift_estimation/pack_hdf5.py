"""Prepare persistent Bitshuffle/LZ4 image files for the 64×64 CUDA input path."""

import argparse
from contextlib import contextmanager
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from time import monotonic

import h5py
import numpy as np

from .hdf5_cache import _row_ranges, _selected_rows


_FORMAT = "galaxiesml-bitshuffle-lz4-v1"
_IMAGE_SHAPE = (5, 64, 64)
_CHUNK = (1, *_IMAGE_SHAPE)
_BLOCK_ROWS = 128  # 10 MiB of uncompressed images
_BITSHUFFLE_ID = 32008
# Ten blocks per image; LZ4_compressBound(n) = n + n//255 + 16.
_MAX_CHUNK_BYTES = 12 + 10 * (4 + 8192 + 8192 // 255 + 16)
_HDF5_MARGIN = 16 * 1024


def _supported(file):
    images = file.get("image")
    return (isinstance(images, h5py.Dataset) and images.shape is not None
            and images.shape[1:] == _IMAGE_SHAPE and images.dtype.str == "<f4"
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


def _cache_hit(path, signature, count, rows):
    """Only accept a finished file with the expected identity, rows and codec."""
    if not os.path.lexists(path):
        return False
    try:
        with h5py.File(path, "r") as file:
            if file.attrs.get("signature") == signature:
                image = file["image"]
                layout = image.id.get_create_plist()
                codec, _, options, _ = layout.get_filter(0)
                if (image.shape == (count, *_IMAGE_SHAPE) and image.chunks == _CHUNK
                        and image.dtype.str == "<f4" and layout.get_nfilters() == 1
                        and codec == _BITSHUFFLE_ID and options[2:] == (4, 2048, 2)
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


def _block_capacity(path, file_limit, reserve, requested):
    available = shutil.disk_usage(os.path.dirname(path)).free
    code = errno.ENOSPC
    if file_limit is not None:
        remaining = file_limit - os.path.getsize(path)
        if remaining < available:
            available, code = remaining, errno.EFBIG
    if available < reserve + (_MAX_CHUNK_BYTES if requested else 0):
        reason = "per-file size limit" if code == errno.EFBIG else "available disk space"
        raise OSError(code, f"Packed HDF5 output would exceed {reason}", path)
    return min(requested, (available - reserve) // _MAX_CHUNK_BYTES)


def _write_pack(path, images, signature, rows):
    count = len(images) if rows is None else len(rows)
    file_limit = None
    if os.name == "posix":
        import resource
        soft, _ = resource.getrlimit(resource.RLIMIT_FSIZE)
        if soft != resource.RLIM_INFINITY:
            file_limit = soft

    # Allow for the fixed-array chunk index, ten block lengths and an image header
    # per row, and the subset's contiguous row map, before creating HDF5 metadata.
    index_bytes = 32 * count
    metadata = _HDF5_MARGIN + index_bytes + (0 if rows is None else rows.nbytes)
    _block_capacity(path, file_limit, metadata + count * (12 + 10 * 4), 0)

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
        packed = file.create_dataset("image", (count, *_IMAGE_SHAPE), dtype="<f4",
                                     maxshape=(count or None, *_IMAGE_SHAPE), chunks=_CHUNK,
                                     **hdf5plugin.Bitshuffle(nelems=2048, cname="lz4"))
        if rows is not None:
            file.create_dataset("source_rows", data=rows)
        file.attrs["all_rows"] = rows is None
        file.attrs["signature"] = signature
        file.flush()
        stage = np.empty((min(_BLOCK_ROWS, count), *_IMAGE_SHAPE), dtype="<f4")
        start = 0
        while start < count:
            # HDF5 allocates the chunk index on its first image write. Flush each
            # block so the next budget reflects the actual compressed file size.
            reserve = _HDF5_MARGIN + (index_bytes if start == 0 else 0)
            size = _block_capacity(path, file_limit, reserve, min(_BLOCK_ROWS, count - start))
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


def prepare_packed(source, *, rows=None, cache_dir=None):
    """Return the image pack for physical source rows, reusing a full pack if present.

    A full pack has the root attribute `all_rows=True`. A subset has
    `all_rows=False` and `source_rows[i]` gives the original index of image i.
    Labels and other metadata remain in the source file.
    """
    source = Path(source).resolve(strict=True)
    directory = (Path(cache_dir).resolve() if cache_dir is not None
                 else source.parent / ".galaxiesml-packed")
    signature = _source_signature(source)

    def check_source_identity():
        if _source_signature(source) != signature:
            raise RuntimeError(f"Source changed during preparation of {source}. Retry preparation.")

    with h5py.File(source, "r") as file:
        if not _supported(file):
            raise ValueError(f"{source}: expected a local (N,5,64,64) little-endian float32 "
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
            if rows is not None and _cache_hit(target, signature, len(rows), rows):
                check_source_identity()
                return target
            if _cache_hit(full, signature, count, None):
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
                    if not _cache_hit(target, signature, selected_count, rows):
                        raise
            finally:
                os.unlink(temp)
            mib = target.stat().st_size / 1024**2
            print(f"Prepared {mib:,.1f} MiB in {monotonic() - started:,.2f} seconds.", flush=True)
        return target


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
