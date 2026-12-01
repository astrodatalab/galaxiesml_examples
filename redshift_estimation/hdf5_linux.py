"""Linux page-cache warming for contiguous, file-backed HDF5 image rows."""

import errno
import mmap
import sys
from math import prod

import h5py


_MAP_BYTES = 32 * 1024 * 1024
# Linux UAPI value, also usable on Python builds that omit the symbolic name.
_POPULATE_READ = getattr(mmap, "MADV_POPULATE_READ", 22)


def warm_contiguous_pages(images, start_row, stop_row):
    """Synchronously fault in [start_row, stop_row), or return False for fallback."""
    if sys.platform != "linux" or not hasattr(mmap.mmap, "madvise"):
        return False

    # An external link can place the dataset in a different file from its key.
    # Only sec2 exposes a POSIX fd whose offsets correspond to HDF5 addresses.
    file = images.file
    if file.driver != "sec2" or file.mode != "r" or not images.shape:
        return False
    layout = images.id.get_create_plist()
    if (
        layout.get_layout() != h5py.h5d.CONTIGUOUS
        or layout.get_external_count()
        or images.dtype.hasobject
    ):
        return False
    offset = images.id.get_offset()
    if offset is None:  # HDF5 can synthesize fill values for unallocated space.
        return False
    if not 0 <= start_row <= stop_row <= images.shape[0]:
        raise ValueError("Image row range is outside the dataset")
    if start_row == stop_row:
        return True

    row_bytes = prod(images.shape[1:]) * images.id.get_type().get_size()
    start = offset + start_row * row_bytes
    end = offset + stop_row * row_bytes
    position = start - start % mmap.ALLOCATIONGRANULARITY
    fd = file.id.get_vfd_handle()
    try:
        while position < end:
            length = min(_MAP_BYTES, end - position)
            with mmap.mmap(fd, length, access=mmap.ACCESS_READ, offset=position) as pages:
                pages.madvise(_POPULATE_READ)
            position += length
    except OSError as exc:
        if exc.errno in (errno.EINVAL, errno.ENOSYS, errno.ENODEV, errno.EOPNOTSUPP,
                         errno.EPERM, errno.EACCES):
            return False
        raise
    return True
