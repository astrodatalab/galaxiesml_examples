import errno
from math import prod
from mmap import PAGESIZE
from time import perf_counter

import h5py
import numpy as np

if __package__:
    from .hdd_memory import warm_cache_budget_bytes
    from .hdf5_linux import warm_contiguous_pages
else:  # train_cnn_v3.py also runs as a standalone script.
    from hdd_memory import warm_cache_budget_bytes
    from hdf5_linux import warm_contiguous_pages


_MIB = 1024 * 1024
_BUFFER_BYTES = 32 * _MIB


def _selected_rows(rows, count):
    if rows is None:
        return None
    rows = np.asarray(rows)
    if rows.ndim != 1 or (rows.size and rows.dtype.kind not in "iu"):
        raise ValueError("rows must be a one-dimensional sequence of integer file indices")
    selected = np.unique(rows)
    if selected.size and (selected[0] < 0 or selected[-1] >= count):
        raise ValueError("rows contain an index outside the image dataset")
    return None if len(selected) == count else selected


def _working_set_bytes(images, rows):
    count = len(images) if rows is None else len(rows)
    if not count or not images.nbytes:
        return 0
    if not images.chunks:
        row_bytes = prod(images.shape[1:]) * images.dtype.itemsize
        offset = images.id.get_offset()
        if offset is None:
            return count * row_bytes
        # A single pixel can keep a whole page resident. Count shared pages once.
        end_page = pages = 0
        for first, last in _row_ranges(rows, len(images)):
            start_page = (offset + first * row_bytes) // PAGESIZE
            stop_page = (offset + last * row_bytes + PAGESIZE - 1) // PAGESIZE
            pages += stop_page - max(start_page, end_page)
            end_page = stop_page
        return pages * PAGESIZE
    # The filter reads whole chunks, even when only one image in a chunk was selected.
    chunks = images.chunks
    grid = tuple((n + c - 1) // c for n, c in zip(images.shape, chunks))
    groups = None if rows is None else np.unique(rows // chunks[0])
    chunk_count = (grid[0] if groups is None else len(groups)) * prod(grid[1:])
    raw_bytes = prod(chunks) * images.dtype.itemsize
    if not images.id.get_create_plist().get_nfilters():
        # Each chunk has an independent file offset and can straddle a page.
        pages_per_chunk = (raw_bytes + 2 * (PAGESIZE - 1)) // PAGESIZE
        return chunk_count * pages_per_chunk * PAGESIZE

    if groups is None:
        # Filters can expand data. Bound both partially occupied edge pages
        # per chunk without a separate extent lookup for each chunk.
        disk_bytes = images.id.get_storage_size() + chunk_count * 2 * (PAGESIZE - 1)
    else:
        disk_bytes = 0
        for group in groups:
            for inner in np.ndindex(grid[1:]):
                origin = tuple(i * c for i, c in zip((int(group), *inner), chunks))
                info = images.id.get_chunk_info_by_coord(origin)
                if info.byte_offset is not None and info.size:
                    first_page = info.byte_offset // PAGESIZE
                    last_page = (info.byte_offset + info.size - 1) // PAGESIZE
                    disk_bytes += (last_page - first_page + 1) * PAGESIZE
    return max(chunk_count * raw_bytes, disk_bytes)


def _row_ranges(rows, count):
    if rows is None:
        yield 0, count
    elif len(rows):
        start = previous = int(rows[0])
        for index in rows[1:]:
            current = int(index)
            if current != previous + 1:
                yield start, previous + 1
                start = current
            previous = current
        yield start, previous + 1


def _scan_buffered(images, rows):
    # Split along an inner dimension if one image exceeds the scratch buffer.
    for axis in range(images.ndim):
        tail = images.shape[axis + 1:]
        stride = prod(tail) * images.dtype.itemsize
        if stride <= _BUFFER_BYTES:
            break
    block_len = min(images.shape[axis], max(1, _BUFFER_BYTES // stride))
    if axis == 0 and rows is not None:
        block_len = min(block_len, len(rows))
    buffer = np.empty((block_len, *tail), dtype=images.dtype)

    def read_blocks(prefix, first, last):
        for start in range(first, last, block_len):
            stop = min(start + block_len, last)
            images.read_direct(buffer[:stop - start], prefix + (slice(start, stop),))

    for first, last in _row_ranges(rows, len(images)):
        if axis == 0:
            read_blocks((), first, last)
        else:
            for row in range(first, last):
                for inner in np.ndindex(images.shape[1:axis]):
                    read_blocks((row, *inner), 0, images.shape[axis])


def warm_image_cache(path, image_key="image", *, rows=None, max_mib=None):
    """Warm the selected physical image rows in file order if they fit the cache budget.

    Return False when setup skips the scan so training can start streaming immediately.
    The budget covers estimated image data, not process RSS or kernel read-ahead.
    """
    started = perf_counter()
    budget = warm_cache_budget_bytes(max_mib)
    with h5py.File(path, "r") as file:
        images = file[image_key]
        if not isinstance(images, h5py.Dataset) or not images.shape:
            raise ValueError(f"{image_key!r} must be a dataset with a sample dimension")
        if (images.dtype.hasobject or images.is_virtual
                or images.id.get_create_plist().get_external_count()):
            print("Skipping image warm-up: the source working set cannot be estimated for "
                  "this dataset. Streaming batches.", flush=True)
            return False
        rows = _selected_rows(rows, len(images))
        count = len(images) if rows is None else len(rows)
        size_mib = count * prod(images.shape[1:]) * images.dtype.itemsize / _MIB
        footprint = _working_set_bytes(images, rows)
        if footprint > budget:
            print(f"Skipping image warm-up: {footprint/_MIB:,.1f} MiB estimated for "
                  f"{count:,} rows exceeds the {budget/_MIB:,.1f} MiB budget. Streaming batches.",
                  flush=True)
            return False
        print(f"Scanning {path} [{image_key}] ({count:,} rows, {size_mib:,.1f} MiB) "
              "to warm the OS file cache...", flush=True)
        if footprint:
            # Sparse runs are cheaper to dispatch with one reusable h5py buffer.
            try:
                mapped = (rows is None and images.nbytes >= _MIB and
                          warm_contiguous_pages(images, 0, len(images)))
                if not mapped:
                    _scan_buffered(images, rows)
            except (MemoryError, OSError) as error:
                if isinstance(error, OSError) and error.errno != errno.ENOMEM:
                    raise
                print("Stopped image warm-up after a memory allocation failed. Streaming batches.",
                      flush=True)
                return False

    elapsed = perf_counter() - started
    print(f"Scanned {size_mib:,.1f} MiB in {elapsed:.2f} s ({size_mib/elapsed:,.1f} MiB/s).",
          flush=True)
    return True
