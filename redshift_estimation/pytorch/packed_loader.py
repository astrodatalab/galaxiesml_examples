"""Stream packed HDF5 image chunks to the training process's CUDA decoder."""

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
import os
from pathlib import Path
import sys

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .data_manage import HDF5ImageGenerator, _read_rows
from ..bitshuffle_layout import chunk_header, chunk_size_bounds
from ..packed_index import mapped_packet_index


_READ_BYTES = 4 * 1024**2
_READ_DEPTH = 8
_MAP_CACHE_BYTES = 8 * 1024**2
_AUTO_STREAM = object()


def _physical_rows(dataset, indices):
    rows = np.asarray(indices, dtype=np.intp)
    while isinstance(dataset, Subset):
        selection = dataset.indices
        if isinstance(selection, np.ndarray):
            rows = selection[rows]
        else:
            rows = np.asarray([int(selection[i]) for i in rows], dtype=np.intp)
        dataset = dataset.dataset
    return dataset._indices[rows]


def _lookup(sorted_rows, rows):
    positions = np.searchsorted(sorted_rows, rows)
    if np.any(positions == len(sorted_rows)) or np.any(sorted_rows[positions] != rows):
        raise ValueError("Requested source row is missing from the packed image file")
    return positions


class _RowMap:
    """Locate physical rows in compact packs without loading an unbounded index."""

    def __init__(self, packed):
        self.rows = None if packed.attrs["all_rows"] else packed["source_rows"]
        self.page_size = 0
        if self.rows is not None:
            if self.rows.nbytes <= _MAP_CACHE_BYTES:
                self.rows = self.rows[:]
            else:
                self.page_size = max(2048, (len(self.rows) + 65535) // 65536)
                self.first_rows = self.rows[::self.page_size]

    def locate(self, rows):
        if self.rows is None:
            return rows
        if not self.page_size:
            return _lookup(self.rows, rows)
        pages = np.searchsorted(self.first_rows, rows, side="right") - 1
        if np.any(pages < 0):
            raise ValueError("Requested source row is missing from the packed image file")
        positions = np.empty(len(rows), dtype=np.intp)
        for page in np.unique(pages):
            start = int(page) * self.page_size
            mask = pages == page
            positions[mask] = start + _lookup(self.rows[start:start + self.page_size], rows[mask])
        return positions


def _hdf5_location(images, row):
    info = images.id.get_chunk_info_by_coord((row, 0, 0, 0))
    if info.filter_mask or info.byte_offset is None:
        raise ValueError(f"Unexpected packed image chunk at row {row}")
    return info.byte_offset, info.size


def _rotational_file(stream):
    if not sys.platform.startswith("linux"):
        return False
    device = os.fstat(stream.fileno()).st_dev
    try:
        disk = (Path("/sys/dev/block") / f"{os.major(device)}:{os.minor(device)}").resolve(strict=True)
        if (disk / "partition").exists():
            disk = disk.parent
        return (disk / "queue/rotational").read_text().strip() == "1"
    except (OSError, RuntimeError):
        return False


def _input_blocks():
    import resource
    return resource.getrusage(resource.RUSAGE_THREAD).ru_inblock


def _packet_runs(chunks):
    first = 0
    while first < len(chunks):
        start, size, _ = chunks[first]
        end = start + size
        stop = first + 1
        while stop < len(chunks):
            offset, size, _ = chunks[stop]
            if offset != end or offset + size - start > _READ_BYTES:
                break
            end += size
            stop += 1
        yield start, end, first, stop
        first = stop


def _read_concurrently(pool, remaining, read_at):
    def drain():
        while True:
            try:
                run = remaining.popleft()
            except IndexError:
                return
            read_at(run)

    # Each worker holds one block and writes disjoint sampler slots. Keep
    # exceptions and the number of futures bounded as well as payload bytes.
    tasks = [pool.submit(drain) for _ in range(min(_READ_DEPTH, len(remaining)))]
    wait(tasks)
    for task in tasks:
        task.result()


def _read_packets(images, stream, rows, packet_index=None, read_pool=None):
    header = chunk_header(images.shape[1:])
    minimum, maximum = chunk_size_bounds(images.shape[1:])
    # Look up each chunk once, including when a Subset samples a row repeatedly.
    positions = defaultdict(list)
    for index, row in enumerate(rows):
        positions[int(row)].append(index)
    sizes = np.empty(len(rows), dtype=np.int64)
    chunks = []
    unique_bytes = 0
    if packet_index is None:
        locations = (_hdf5_location(images, row) for row in positions)
    else:
        unique_rows = np.fromiter(positions, dtype=np.intp, count=len(positions))
        locations = packet_index[unique_rows].tolist()
    for (row, destinations), (offset, size) in zip(positions.items(), locations):
        if not minimum <= size <= maximum:
            raise ValueError(f"Unexpected packed image chunk at row {row}")
        chunks.append((offset, size, destinations))
        unique_bytes += size
        sizes[destinations] = size
    total = int(sizes.sum())
    if total > np.iinfo(np.int32).max:
        raise ValueError("Packed batch exceeds the decoder's 32-bit offsets. Reduce batch_size.")
    bounds = np.empty(len(rows) + 1, dtype=np.int32)
    bounds[0] = 0
    np.cumsum(sizes, out=bounds[1:])
    data = np.empty(total, dtype=np.uint8)
    dest = memoryview(data)

    def scatter(run, block):
        start, end, first, stop = run
        block = memoryview(block)
        if len(block) != end - start:
            raise OSError("Short read from the packed HDF5 image file")
        for offset, size, destinations in chunks[first:stop]:
            packet = block[offset - start:offset - start + size]
            if packet[:len(header)] != header:
                raise ValueError("Unexpected bitshuffle header in packed image")
            for index in destinations:
                dest[bounds[index]:bounds[index + 1]] = packet

    def read_at(run):
        start, end, _, _ = run
        scatter(run, os.pread(stream.fileno(), end - start, start))

    chunks.sort()
    # A dense batch can span several capped reads. Leave it to sequential
    # readahead unless the gaps add more than 25% to the packet span.
    sparse = (len(chunks) >= 6 and
              chunks[-1][0] + chunks[-1][1] - chunks[0][0] > unique_bytes * 1.25)
    runs = _packet_runs(chunks)
    before = _input_blocks() if read_pool is not None and sparse else None
    for ordinal, run in enumerate(runs, start=1):
        start, end, _, _ = run
        stream.seek(start)
        scatter(run, stream.read(end - start))
        # On a rotational volume, sample this batch's first four reads. A
        # cache hit needs no pool dispatch. Recheck on every new batch.
        if ordinal == 4 and before is not None and _input_blocks() > before:
            remaining = deque(runs)
            if len(remaining) >= 2:
                _read_concurrently(read_pool, remaining, read_at)
            elif remaining:
                read_at(remaining[0])
            break
    return torch.from_numpy(data), torch.from_numpy(bounds)


class _PackedEpoch:
    def __init__(self, batches, count):
        self.batches = batches
        self.count = count

    def __len__(self):
        return self.count

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.batches)

    def close(self):
        self.batches.close()


def _overlap_decode(source, stream):
    """Decode one batch ahead and keep its allocations alive on the training stream."""
    end = object()

    def decode(previous_use):
        with torch.cuda.device(stream.device), torch.cuda.stream(stream):
            # While the caller trains on N, decode N+1 once N-1 has finished.
            if previous_use is not None:
                previous_use.synchronize()
            batch = next(source, end)
            if batch is end:
                return end
            return batch, stream.record_event()

    with ExitStack() as stack:
        stack.callback(source.close)
        stack.callback(stream.synchronize)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        previous_use = None
        pending = pool.submit(decode, previous_use)
        while True:
            item = pending.result()
            if item is end:
                return
            batch, ready = item
            consumer = torch.cuda.current_stream(stream.device)
            consumer.wait_event(ready)
            # Pixels are CUDA allocations. The labels stay in pinned host memory.
            batch[0].record_stream(consumer)
            pending = pool.submit(decode, previous_use)
            yield batch
            previous_use = consumer.record_event()
            del batch, item


class PackedCUDADataLoader(DataLoader):
    """Overlap CUDA decoding by default. Pass a shared stream, or None for serial decoding."""

    def __init__(self, dataset, packed_path, decoder, *, shuffle, batch_size, decode_stream=_AUTO_STREAM):
        # RandomSampler rejects zero-length splits. A sequential sampler is empty too.
        super().__init__(dataset, shuffle=shuffle and len(dataset) > 0,
                         batch_size=batch_size, num_workers=0, pin_memory=True)
        base = dataset
        while isinstance(base, Subset):
            base = base.dataset
        if not isinstance(base, HDF5ImageGenerator):
            raise TypeError("Packed image loading requires an HDF5ImageGenerator")
        if base.X_key != "image" or base._row_maps:
            raise ValueError("Packed loading requires the original image field and a local target")
        if base.scaler or base.y_scaler or base.labels_encoding or (base.augmenter and base.mode == "train"):
            raise ValueError("Packed image loading requires unscaled images and labels without training transforms")
        self.base = base
        self.packed_path = packed_path
        self.decoder = decoder
        if decode_stream is _AUTO_STREAM:
            device = getattr(decoder, "device", None)
            decode_stream = (torch.cuda.Stream(device=device)
                             if device is not None and torch.device(device).type == "cuda" else None)
        self.decode_stream = decode_stream

    def __iter__(self):
        # PyTorch consumes its usual worker seed at iter(loader) and its sampler
        # seed at the first next(). No original image data is fetched here.
        indices = DataLoader(range(len(self.dataset)), batch_sampler=self.batch_sampler,
                             collate_fn=list, generator=self.generator)
        batches = self._batches(iter(indices))
        if self.decode_stream is not None:
            batches = _overlap_decode(batches, self.decode_stream)
        return _PackedEpoch(batches, len(self))

    def _batches(self, batches):
        first = next(batches, None)
        if first is None:
            return
        pin = torch.cuda.is_available()
        with ExitStack() as stack:
            # Using the same file object for chunk locations and raw bytes keeps
            # both reads on the same inode if a new pack replaces the path.
            stream = stack.enter_context(open(self.packed_path, "rb", buffering=0))
            packed = stack.enter_context(h5py.File(stream, "r"))
            images = packed["image"]
            packet_index = mapped_packet_index(self.packed_path, stream, len(images))
            read_pool = None
            if packet_index is not None and _rotational_file(stream):
                read_pool = stack.enter_context(ThreadPoolExecutor(max_workers=_READ_DEPTH))
            row_map = _RowMap(packed)
            labels = self.base._cached_labels
            if labels is None:
                source = stack.enter_context(h5py.File(self.base.src, "r"))
                labels = source[self.base.y_key]
            source_length = self.base.dataset_length
            if labels.shape not in ((source_length,), (source_length, 1)):
                raise ValueError(f"Expected scalar redshift labels in {self.base.y_key!r}")

            def read(indices):
                rows = _physical_rows(self.dataset, indices)
                payload, bounds = _read_packets(images, stream, row_map.locate(rows), packet_index, read_pool)
                if isinstance(labels, np.ndarray):
                    values = labels[rows]
                else:
                    values = _read_rows(labels, rows, np.argsort(rows, kind="stable"))
                values = np.asarray(values, dtype=np.float32).reshape(-1)
                return payload, bounds, torch.from_numpy(values)

            # Closing the executor joins the single producer before either HDF5
            # handle is closed, including on early exit or a decoder exception.
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            pending = pool.submit(read, first)
            while pending is not None:
                batch = pending.result()
                indices = next(batches, None)
                pending = pool.submit(read, indices) if indices is not None else None
                if pin:
                    batch = tuple(tensor.pin_memory() for tensor in batch)
                # ChunkDecoder checks the kernel status before returning, so its
                # pinned input has already reached the device.
                decoded = self.decoder(batch)
                del batch
                yield decoded
                del decoded
