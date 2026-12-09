"""A regenerable map from packed row number to compressed packet offset and size."""

from functools import lru_cache
import hashlib
import os
from pathlib import Path
import struct
import tempfile
import warnings

import h5py
import numpy as np

from .bitshuffle_layout import chunk_size_bounds


_MAGIC = b"GLXIDX01"
_HEADER = struct.Struct("<8s32s32s")  # format, pack identity, SHA-256 of entries
_ENTRY = struct.Struct("<QI")
_DTYPE = np.dtype([("offset", "<u8"), ("length", "<u4")])


def _identity(stream):
    stat = os.fstat(stream.fileno())
    fields = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return hashlib.sha256(repr(fields).encode("ascii")).digest()


def _digest(file):
    result = hashlib.sha256()
    file.seek(_HEADER.size)
    for block in iter(lambda: file.read(1024**2), b""):
        result.update(block)
    return result.digest()


@lru_cache(maxsize=64)
def _verified(path, identity, digest):
    # Only a new or changed sidecar needs a sequential integrity check.
    with path.open("rb") as file:
        return _identity(file) == identity and _digest(file) == digest


def mapped_packet_index(pack, stream, count):
    """Open a validated index for this exact open pack, or use normal HDF5 lookup."""
    path = Path(str(pack) + ".idx")
    try:
        with path.open("rb") as file:
            if os.fstat(file.fileno()).st_size != _HEADER.size + count * _ENTRY.size:
                return None
            magic, pack_id, digest = _HEADER.unpack(file.read(_HEADER.size))
            if (magic != _MAGIC or pack_id != _identity(stream)
                    or not _verified(path, _identity(file), digest)):
                return None
            if count == 0:
                return np.empty(0, dtype=_DTYPE)
            return np.memmap(file, dtype=_DTYPE, mode="r", offset=_HEADER.size, shape=(count,))
    except (OSError, ValueError, struct.error):
        return None


def _write_index(file, images, stream):
    count = len(images)
    if os.name == "posix":
        import resource
        limit, _ = resource.getrlimit(resource.RLIMIT_FSIZE)
        if limit != resource.RLIM_INFINITY and _HEADER.size + count * _ENTRY.size > limit:
            raise OSError("Packet index would exceed the per-file size limit")
    pack_id = _identity(stream)
    pack_size = os.fstat(stream.fileno()).st_size
    minimum, maximum = chunk_size_bounds(images.shape[1:])
    file.write(bytes(_HEADER.size))
    written = 0
    next_row = 0

    def record(info):
        nonlocal written, next_row
        row, *origin = info.chunk_offset
        if (any(origin) or not 0 <= row < count or info.filter_mask or info.byte_offset is None
                or not minimum <= info.size <= maximum or info.byte_offset + info.size > pack_size):
            raise ValueError("Invalid compressed image chunk metadata")
        if row != next_row:
            file.seek(_HEADER.size + row * _ENTRY.size)
        file.write(_ENTRY.pack(info.byte_offset, info.size))
        written += 1
        next_row = row + 1

    if hasattr(images.id, "chunk_iter"):
        images.id.chunk_iter(record)
    else:  # Older h5py/HDF5 builds still expose chunk information by coordinate.
        for row in range(count):
            record(images.id.get_chunk_info_by_coord((row, 0, 0, 0)))
    if written != count:
        raise ValueError("Missing compressed image chunks")
    checksum = _digest(file)
    if _identity(stream) != pack_id:
        raise OSError("Pack changed while indexing its chunks")
    file.seek(0)
    file.write(_HEADER.pack(_MAGIC, pack_id, checksum))
    file.flush()
    os.fsync(file.fileno())


def prepare_packet_index(pack, lock):
    """Build from HDF5 metadata only. A read-only pack remains usable without an index."""
    path = Path(str(pack) + ".idx")
    try:
        with pack.open("rb") as stream, h5py.File(stream, "r") as packed:
            images = packed["image"]
            if mapped_packet_index(pack, stream, len(images)) is not None:
                return
            with lock:
                if mapped_packet_index(pack, stream, len(images)) is not None:
                    return
                if path.exists():
                    with path.open("rb") as existing:
                        if existing.read(len(_MAGIC)) != _MAGIC:
                            raise FileExistsError(f"Unrecognized index file {path}")
                fd, name = tempfile.mkstemp(dir=pack.parent, prefix=".index-", suffix=".partial")
                temporary = Path(name)
                try:
                    with os.fdopen(fd, "w+b") as file:
                        _write_index(file, images, stream)
                    os.replace(temporary, path)
                finally:
                    temporary.unlink(missing_ok=True)
    except (OSError, ValueError, RuntimeError) as error:
        warnings.warn(f"Could not prepare the packet index for {pack}. Using HDF5 chunk lookup: "
                      f"{error}", RuntimeWarning, stacklevel=2)
