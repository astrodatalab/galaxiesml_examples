"""Compare seek scheduling, chunk indexes and physical shards on an existing full image pack."""

import argparse
import ctypes
from dataclasses import dataclass
import hashlib
import io
import mmap
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
from time import perf_counter

import h5py
import numpy as np


MIB = 1024**2
ALIGN = 4096
INDEX = np.dtype([("offset", "<u8"), ("length", "<u4")])
ENTRY = struct.Struct("<QI")


@dataclass
class Layout:
    name: str
    path: Path
    images: h5py.Dataset
    index: Path | None = None
    shard_rows: int = 0

    def location(self, row, index):
        if index is None:
            info = self.images.id.get_chunk_info_by_coord((row, 0, 0, 0))
            return 0, info.byte_offset, info.size
        offset, length = index[row]
        shard = row // self.shard_rows if self.shard_rows else 0
        base = int(index[shard * self.shard_rows]["offset"]) if shard else 0
        return shard, int(offset) - base, int(length)

    def filename(self, shard):
        return self.path / f"shard-{shard}.bin" if self.shard_rows else self.path


def prepare(images, folder, rows, shard_rows):
    """Copy the same packets to one flat stream and to separate row-range files."""
    source = Path(images.file.filename)
    shape = images.shape[1:]
    codec = images.id.get_create_plist()
    if (not images.file.attrs.get("all_rows") or not 0 < rows <= len(images)
            or shard_rows < 1 or images.chunks != (1, *shape)
            or codec.get_nfilters() != 1 or codec.get_filter(0)[0] != 32008
            or codec.get_filter(0)[2][2:] != (4, 2048, 2)):
        raise ValueError("Expected a full GalaxiesML Bitshuffle/LZ4 pack and a valid row range")
    source_index, flat_index = folder / "pack.idx", folder / "flat.idx"
    flat = folder / "flat.bin"
    header = struct.pack(">QI", int(np.prod(shape)) * 4, 8192)
    with source_index.open("xb") as a, flat_index.open("xb") as b, flat.open("xb") as payload:
        for row in range(rows):
            coord = (row, 0, 0, 0)
            info = images.id.get_chunk_info_by_coord(coord)
            mask, packet = images.id.read_direct_chunk(coord)
            if mask or len(packet) != info.size or not packet.startswith(header):
                raise ValueError(f"Unexpected compressed packet at row {row}")
            a.write(ENTRY.pack(info.byte_offset, info.size))
            b.write(ENTRY.pack(payload.tell(), info.size))
            payload.write(packet)
        payload.flush()
        os.fsync(payload.fileno())

    with flat.open("rb") as src, flat_index.open("rb") as index:
        for first in range(0, rows, shard_rows):
            stop = min(rows, first + shard_rows)
            index.seek(ENTRY.size * (stop - 1))
            offset, length = ENTRY.unpack(index.read(ENTRY.size))
            remaining = offset + length - src.tell()
            with (folder / f"shard-{first // shard_rows}.bin").open("xb") as dest:
                while remaining:
                    chunk = src.read(min(remaining, MIB))
                    if not chunk:
                        raise OSError("Short read while copying a shard")
                    dest.write(chunk)
                    remaining -= len(chunk)
                dest.flush()
                os.fsync(dest.fileno())
    return [Layout("HDF5", source, images), Layout("HDF5+index", source, images, source_index),
            Layout("flat+index", flat, images, flat_index),
            Layout("shards+index", folder, images, flat_index, shard_rows)]


def open_reader(path, direct):
    if not direct:
        return path.open("rb", buffering=0)
    if os.name != "nt":
        if not hasattr(os, "O_DIRECT"):
            raise OSError("This benchmark requires Windows unbuffered I/O or Linux O_DIRECT")
        return io.FileIO(os.open(path, os.O_RDONLY | os.O_DIRECT), "rb")
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    create.restype = wintypes.HANDLE
    # GENERIC_READ, share read/write/delete, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING.
    handle = create(str(path), 0x80000000, 7, None, 3, 0x20000000, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except OSError:
        kernel.CloseHandle(wintypes.HANDLE(handle))
        raise
    return io.FileIO(fd, "rb")


def sweep_range(layout, requested):
    # Select unrelated bytes near EOF, past every packet in the measured prefix.
    index = np.memmap(layout.index, dtype=INDEX, mode="r")
    last = 0
    for start in range(0, len(index), 8192):
        page = index[start:start + 8192]
        last = max(last, int((page["offset"] + page["length"]).max()))
    end = layout.path.stat().st_size // ALIGN * ALIGN
    first = max((last + ALIGN - 1) // ALIGN * ALIGN, end - requested)
    return end, max(0, end - first)


def sweep_device(path, end, length):
    if length:
        with open_reader(path, True) as stream, mmap.mmap(-1, MIB) as slab, memoryview(slab) as buf:
            stream.seek(end - length)
            while length:
                size = min(MIB, length)
                if stream.readinto(buf[:size]) != size:
                    raise OSError("Short device-cache control read")
                length -= size


def measure(layout, order, batch_size, window, budget, direct):
    """Schedule reads by location, then hash each batch in original sampler order."""
    index = np.memmap(layout.index, dtype=INDEX, mode="r") if layout.index else None
    try:
        import psutil
        process = psutil.Process()
    except ImportError:
        process = None
    reads = transferred = peak_window = rss = 0
    digests, waits = [], []
    stream, active_shard = None, None
    started = last = perf_counter()
    lookup_seconds = 0.0
    try:
        with mmap.mmap(-1, MIB) as slab, memoryview(slab) as scratch:
            cursor = 0
            while cursor < len(order):
                entries, ends = [], []
                size = 0
                lookup_start = perf_counter()
                # Deliver the first batch immediately, then stage at most one window.
                for _ in range(window if cursor else 1):
                    rows = order[cursor:cursor + batch_size]
                    if not len(rows):
                        break
                    places = [layout.location(int(row), index) for row in rows]
                    batch_bytes = sum(length for _, _, length in places)
                    if batch_bytes > budget:
                        raise ValueError("One compressed batch exceeds the window budget")
                    if size + batch_bytes > budget:
                        break
                    for shard, offset, length in places:
                        entries.append((shard, offset, length, size))
                        size += length
                    ends.append(size)
                    cursor += len(rows)
                lookup_seconds += perf_counter() - lookup_start
                entries.sort()
                peak_window = max(peak_window, size)
                with memoryview(bytearray(size)) as dest:
                    pos = 0
                    while pos < len(entries):
                        shard, offset, length, _ = entries[pos]
                        start = offset // ALIGN * ALIGN
                        end = (offset + length + ALIGN - 1) // ALIGN * ALIGN
                        stop = pos + 1
                        while stop < len(entries):
                            next_shard, off, length, _ = entries[stop]
                            hi = (off + length + ALIGN - 1) // ALIGN * ALIGN
                            if next_shard != shard or off // ALIGN * ALIGN > end or hi - start > MIB:
                                break
                            end = max(end, hi)
                            stop += 1
                        if end - start > MIB:
                            raise ValueError("Packed row exceeds the I/O slab")
                        if shard != active_shard:
                            if stream is not None:
                                stream.close()
                            stream = open_reader(layout.filename(shard), direct)
                            active_shard = shard
                        stream.seek(start)
                        got = stream.readinto(scratch[:end - start])
                        reads += 1
                        transferred += got
                        for _, off, length, target in entries[pos:stop]:
                            lo = off - start
                            if lo + length > got:
                                raise OSError("Short packed image read")
                            dest[target:target + length] = scratch[lo:lo + length]
                        pos = stop
                    if process:
                        rss = max(rss, process.memory_info().rss)
                    elif sys.platform.startswith("linux"):
                        pages = int(Path("/proc/self/statm").read_text().split()[1])
                        rss = max(rss, pages * os.sysconf("SC_PAGE_SIZE"))
                    begin = 0
                    for end in ends:
                        digests.append(hashlib.sha256(dest[begin:end]).digest())
                        now = perf_counter()
                        waits.append(now - last)
                        last, begin = now, end
    finally:
        if stream is not None:
            stream.close()
    return dict(digests=digests, seconds=last-started, first=waits[0],
                stall=max(waits[1:], default=0), reads=reads, read_bytes=transferred,
                window_bytes=peak_window, rss=rss, lookup_ms=1000*lookup_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path, help="Full pack from redshift_estimation.pack_hdf5")
    parser.add_argument("--scratch-dir", type=Path, help="Writable directory on the same HDD")
    parser.add_argument("--rows", type=int, default=16384, help="Consecutive pack rows to compare")
    parser.add_argument("--shard-rows", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--batches", type=int, default=12)
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--window-mib", type=int, default=64, help="Compressed payload per window")
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--sweep-mib", type=int, default=384,
                        help="Read up to this many unrelated MiB before each direct trial")
    args = parser.parse_args()
    path = args.pack.resolve(strict=True)
    scratch = args.scratch_dir or path.parent
    count = args.batch_size * args.batches
    if min(args.rows, args.shard_rows, args.batch_size, args.batches, args.seeds,
           args.window, args.window_mib) < 1 or count > args.rows or args.window < 2 or args.sweep_mib < 0:
        parser.error("Check the row, batch, seed and window counts")
    if scratch.stat().st_dev != path.stat().st_dev:
        parser.error("Use scratch on the same volume as the pack")
    with h5py.File(path) as file, tempfile.TemporaryDirectory(dir=scratch, prefix="pack-shards-") as tmp:
        images = file["image"]
        if args.rows > len(images):
            parser.error("--rows exceeds the source length")
        row_bytes = int(np.prod(images.shape[1:])) * images.dtype.itemsize
        if shutil.disk_usage(scratch).free < 2.1 * args.rows * (row_bytes + 128) + 32*MIB:
            parser.error("Insufficient free space for two temporary packet copies")
        print(f"{path}\n{args.rows:,}/{len(images):,} rows, {count} shuffled per trace, "
              f"batch {args.batch_size}, window up to {args.window_mib} MiB. "
              f"{sys.platform}, h5py {h5py.__version__}, HDF5 {h5py.version.hdf5_version}.", flush=True)
        start = perf_counter()
        layouts = prepare(images, Path(tmp), args.rows, args.shard_rows)
        sweep_end, sweep_length = sweep_range(layouts[1], args.sweep_mib * MIB)
        print(f"Prepared in {perf_counter()-start:.2f}s. "
              f"{len(range(0, args.rows, args.shard_rows))} physical shards, "
              f"{layouts[2].path.stat().st_size / MIB:.1f} MiB of packets per copy, "
              f"{args.rows * ENTRY.size / 1024:.1f} KiB per mapped index. "
              f"Untimed direct sweep before each direct trial: {sweep_length / MIB:.1f} MiB.", flush=True)
        cases = [(layout, width) for layout in layouts for width in (1, args.window)]
        times = {(layout.name, width, mode): [] for layout, width in cases for mode in ("direct", "replay")}
        print("seed mode     layout        win  total_s first_s stall_s reads read_MiB window_MiB RSS_MiB lookup_ms")
        for trial in range(args.seeds):
            seed = 5897 + trial
            order = np.random.default_rng(seed).choice(args.rows, count, replace=False)
            # Independent oracle uses HDF5's direct-chunk API and the requested batch boundaries.
            expected = []
            for i in range(0, count, args.batch_size):
                digest = hashlib.sha256()
                for row in order[i:i + args.batch_size]:
                    digest.update(images.id.read_direct_chunk((int(row), 0, 0, 0))[1])
                expected.append(digest.digest())
            for layout, width in (list(reversed(cases)) if trial % 2 else cases):
                for mode in ("direct", "prime", "replay"):
                    if mode == "direct":
                        sweep_device(path, sweep_end, sweep_length)
                    stats = measure(layout, order, args.batch_size, width, args.window_mib * MIB,
                                    mode == "direct")
                    if stats["digests"] != expected:
                        raise RuntimeError(f"{layout.name} changed the delivered batch bytes")
                    if mode != "prime":
                        times[layout.name, width, mode].append(stats["seconds"])
                        rss = f"{stats['rss']/MIB:.1f}" if stats["rss"] else "n/a"
                        print(f"{seed} {mode:7} {layout.name:12} {width:2} {stats['seconds']:8.3f} "
                              f"{stats['first']:7.3f} {stats['stall']:7.3f} {stats['reads']:5} "
                              f"{stats['read_bytes']/MIB:8.1f} {stats['window_bytes']/MIB:10.1f} "
                              f"{rss:>7} {stats['lookup_ms']:9.1f}", flush=True)
        print("PASS every batch matched the source packets in sampler order. "
              "Direct reads bypass OS payload caching. Device caches may contribute. "
              "Replay follows a buffered priming pass. RSS is sampled with each window.")
        print("Median seconds across shuffled traces\nlayout        win direct_s replay_s")
        for layout, width in cases:
            print(f"{layout.name:12} {width:3} {np.median(times[layout.name,width,'direct']):8.3f} "
                  f"{np.median(times[layout.name,width,'replay']):8.3f}")


if __name__ == "__main__":
    main()
