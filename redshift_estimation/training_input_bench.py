"""Matched end-to-end disk-to-ResNet18 training benchmark for Linux."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes
from hashlib import sha256
import json
import math
import mmap
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
from time import monotonic, sleep
from types import SimpleNamespace
import zipfile

import h5py
import numpy as np

from .hdd_memory import warm_cache_budget_bytes
from .bitshuffle_layout import BLOCK_ELEMENTS, IMAGE_SHAPES

MIB = 1024**2
DEFAULT_FILE = "/data/HSC/HSC_v6/step2A/64x64/5x64x64_training.hdf5"


def prefetched(source):
    """At most one next() in flight. Join the producer even on early close."""
    end = object()
    it = iter(source)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(next, it, end)
            while True:
                item = future.result()
                if item is end:
                    break
                future = pool.submit(next, it, end)
                yield item
    finally:
        if hasattr(it, "close"):
            it.close()


def check_limits(nrows, row_bytes, batch_size, loader_mib):
    # Includes input arrays, collated/pinned tensors, packed chunks, in-flight
    # producer and consumer, indices, label cache, and HDF5 workspace margin.
    estimate = 10 * row_bytes * batch_size + nrows * 8 + 32 * MIB
    if estimate > loader_mib * MIB:
        raise ValueError(f"Estimated loader buffers {estimate / MIB:.0f} MiB exceed "
                         f"the {loader_mib} MiB loader budget. Reduce --batch-size.")


def memory_check(rss_mib):
    if warm_cache_budget_bytes() < rss_mib * MIB:
        raise SystemExit(f"Insufficient verified host/cgroup headroom for a {rss_mib} MiB worker.")


def check_source(path):
    with h5py.File(path, "r") as src:
        image, labels = src["image"], src["specz_redshift"]
        if (image.shape[1:] not in IMAGE_SHAPES or image.dtype.str != "<f4"
                or image.id.get_offset() is None or image.chunks or image.file.id != src.id
                or image.id.get_create_plist().get_external_count()):
            raise ValueError("Expected local contiguous 64×64 or 127×127 five-band little-endian float32 images.")
        if labels.shape not in [(len(image),), (len(image), 1)] or labels.dtype.kind not in "fiu":
            raise ValueError("Expected a scalar specz_redshift label for each image.")
        return image.shape


def private_dir(path, supplied, required):
    device = path.stat().st_dev
    mount = path.parent
    while mount.parent != mount and mount.parent.stat().st_dev == device:
        mount = mount.parent
    choices = ([supplied] if supplied else
               [path.parent, mount / Path.home().name, mount, Path.cwd(), Path.home()])
    for parent in dict.fromkeys(choices):
        if (parent.is_dir() and parent.stat().st_dev == device
                and shutil.disk_usage(parent).free > required + 512 * MIB):
            try:
                return tempfile.TemporaryDirectory(dir=parent, prefix=".galaxies-train-")
            except PermissionError:
                continue
    raise SystemExit(f"Need a writable directory on {mount} with {(required/MIB)+512:.0f} MiB "
                     "free. Supply --scratch-dir /path/on/the/same/HDD.")


def prepare(path, folder, args):
    import hdf5plugin
    n, *shape = check_source(path)
    rows = np.sort(np.random.default_rng(5897).choice(n, args.samples + args.batch_size,
                                                      replace=False))
    np.save(folder / "rows.npy", rows)
    layouts = {"lz4": hdf5plugin.Bitshuffle(nelems=BLOCK_ELEMENTS, cname="lz4")}
    if args.compare_original:
        resident, pages = cache_state(path, rows, evict=True)
        print(f"Before packing: {resident}/{pages} selected source pages resident.", flush=True)
    else:
        layouts = {"raw": {}, **layouts}
    start = monotonic()
    with ExitStack() as stack:
        src = stack.enter_context(h5py.File(path, "r"))
        files = [stack.enter_context(h5py.File(folder / f"{name}.h5", "x")) for name in layouts]
        datasets = []
        for f, codec in zip(files, layouts.values()):
            image = f.create_dataset("image", (len(rows), *shape), dtype="<f4",
                                     chunks=(1, *shape), **codec)
            label = f.create_dataset("specz_redshift", (len(rows),), dtype=src["specz_redshift"].dtype)
            datasets.append((image, label))
        image, label = src["image"], src["specz_redshift"]
        # Only eight rows are live per staging operation even for a much larger input.
        for start_row in range(0, len(rows), 8):
            group = rows[start_row:start_row + 8]
            pixels = np.stack([image[int(i)] for i in group])
            values = label[group].reshape(-1)
            for dest, y in datasets:
                dest[start_row:start_row+len(group)] = pixels
                y[start_row:start_row+len(group)] = values
        for f in files:
            f.flush()
            os.fsync(f.id.get_vfd_handle())
    elapsed = monotonic()-start
    sizes = ", ".join(f"{name} {(folder/f'{name}.h5').stat().st_size/MIB:.2f} MiB" for name in layouts)
    print(f"Packed {len(rows)} rows in {elapsed:.3f} s. {sizes}.", flush=True)


def image_spans(image, rows, packet_index=None):
    page = mmap.PAGESIZE
    ranges = []
    offset = image.id.get_offset()
    row_bytes = math.prod(image.shape[1:]) * image.dtype.itemsize
    for row in rows:
        if packet_index is not None:
            lo, length = map(int, packet_index[int(row)])
        elif offset is None:
            info = image.id.get_chunk_info_by_coord((int(row), 0, 0, 0))
            lo, length = info.byte_offset, info.size
        else:
            lo, length = offset + int(row) * row_bytes, row_bytes
        ranges.append((lo // page * page, (lo + length + page - 1) // page * page))
    merged = []
    for lo, hi in sorted(ranges):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    return merged


def cache_state(path, rows, evict, indexed_pack=False):
    with path.open("rb", buffering=0) as stream, h5py.File(stream, "r") as f:
        index = None
        if indexed_pack:
            from .index_eval import require_index
            index = require_index(path, stream, len(f["image"]))
        spans = image_spans(f["image"], rows, index)
        fd = stream.fileno()
        if evict:
            for lo, hi in spans:
                os.posix_fadvise(fd, lo, hi-lo, os.POSIX_FADV_DONTNEED)
        pages = sum(hi-lo for lo,hi in spans) // mmap.PAGESIZE
        stat = os.fstat(fd)
        if stat.st_uid != os.geteuid() and not os.access(path, os.W_OK):
            return None, pages
        fn = ctypes.CDLL(None, use_errno=True).mincore
        fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        resident = 0
        for lo, hi in spans:
            for off in range(lo, hi, 4*MIB):
                length = min(hi, stat.st_size, off+4*MIB) - off
                bits = (ctypes.c_ubyte * math.ceil(length/mmap.PAGESIZE))()
                with mmap.mmap(fd, length, offset=off, access=mmap.ACCESS_COPY) as mapped:
                    ptr = ctypes.addressof(ctypes.c_char.from_buffer(mapped))
                    if fn(ptr, length, bits):
                        return None, pages
                resident += sum(b & 1 for b in bits)
        return resident, pages


def read_bytes():
    with open("/proc/self/io") as f:
        return int(dict(line.strip().split(": ") for line in f)["read_bytes"])


def make_model(device):
    import torch
    from .pytorch import hdf5_training as t
    try:
        model = t._default_model()
    except (ImportError, RuntimeError, AttributeError):
        # Same torchvision implementation bundled in the upload for training-only environments.
        from .bench_resnet18 import ResNet, BasicBlock
        torch.manual_seed(t.GLOBAL_SEED)
        model = ResNet(BasicBlock, [2,2,2,2], num_classes=1)
        model.conv1 = torch.nn.Conv2d(5,64,7,stride=2,padding=3,bias=False)
        torch.nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
    return model.to(device)


def worker(args):
    import resource
    import torch
    import hdf5plugin
    from .bench_chunk_gpu import ChunkDecoder, raw_batches
    from .pytorch import hdf5_training as t
    from .pytorch.data_manage import HDF5ImageGenerator

    family, mode = args.worker.split("-")
    fit = t
    if mode == "original":
        from .original.data_manage import HDF5ImageGenerator
        from .original import training as fit
    gpu = args.device == "cuda"
    torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
    t.set_seed(42)
    torch.use_deterministic_algorithms(True)
    if gpu:
        free, total = torch.cuda.mem_get_info()
        cap = min(args.gpu_mib*MIB, free-1024*MIB)
        if cap < 768*MIB:
            raise RuntimeError("Insufficient free GPU memory for the benchmark.")
        torch.cuda.set_per_process_memory_fraction(cap/total)
    def sync():
        if gpu:
            torch.cuda.synchronize()
    decode_gpu = mode == "gpu"
    production_pack = family == "packed"
    decoder = ChunkDecoder(image_shape=args.image_shape) if decode_gpu or production_pack else None
    rows = np.load(args.folder/"rows.npy")
    if production_pack:
        prepared = json.loads((args.folder / "evaluation.json").read_text())
        path = Path(prepared["path"])
        cache_rows = rows if prepared["all_rows"] else np.arange(len(rows))
    else:
        path = args.file if family == "source" else args.folder/f"{family}.h5"
        cache_rows = rows if family == "source" else np.arange(len(rows))
    trace = np.random.default_rng(5898).permutation(len(rows))
    ids = rows if family == "source" or production_pack else np.arange(len(rows))
    train_ids, val_ids = np.split(ids[trace], [args.samples])
    config = SimpleNamespace(device=args.device, channels_last=False, lr=1e-4, scheduler=False)
    metrics = {}
    with ExitStack() as stack:
        if decode_gpu:
            file = stack.enter_context(h5py.File(path, "r"))
        else:
            ds = HDF5ImageGenerator(str(args.file if production_pack else path), X_key="image", y_key="specz_redshift",
                                    shuffle=False, scaler=False, labels_encoding=False)
            if mode != "original":
                stack.callback(ds.close)
        counters = {"cold_dispatches": 0}
        if production_pack:
            from .index_eval import packed_batches
            production_batches = packed_batches(stack, ds, path, mode, decoder, args.batch_size, counters)

        def batches(order):
            if production_pack:
                return production_batches(order)
            if decode_gpu:
                return raw_batches(file, order, args.batch_size)
            options = dict(sampler=order.tolist(), batch_size=args.batch_size, num_workers=0,
                           pin_memory=gpu, generator=torch.Generator().manual_seed(42))
            if mode == "original":
                # Match the uploaded Linux loader: four nonpersistent readers, two
                # prefetched batches each. The fixed sampler matches rows across arms.
                options.update(num_workers=4, prefetch_factor=2, multiprocessing_context="fork")
            if mode == "window8" and order is train_ids:
                return t.HDDWindowDataLoader(ds, hdd_window_batches=8, hdd_window_mib=160, **options)
            return torch.utils.data.DataLoader(ds, **options)

        class TimedBatches:
            def __init__(self, order):
                self.order = order
                self.steps = 0
                self.waits = []
                self.first_done = None

            def __len__(self):
                return math.ceil(len(self.order)/args.batch_size)

            def __iter__(self):
                start = monotonic()
                items = batches(self.order)
                source = prefetched(items) if mode in ("ahead", "gpu") else iter(items)
                try:
                    last = start
                    for batch in source:
                        self.waits.append(monotonic()-last)
                        yield decoder(batch) if decode_gpu else batch
                        if gpu:
                            # Time this update without charging the next batch's decode to it.
                            torch.cuda.current_stream().synchronize()
                        self.steps += 1
                        if self.steps == 1:
                            self.first_done = monotonic()-start
                        last = monotonic()
                finally:
                    if hasattr(source, "close"):
                        source.close()

        def new_fit():
            model = make_model(args.device)
            optimizer, _ = fit.setup_optimizer_and_scheduler(model, config)
            return model, optimizer

        # Pay CUDA/library initialization once on a synthetic batch before measuring disk I/O.
        model, optimizer = new_fit()
        fake = (torch.zeros((args.batch_size, *args.image_shape)), torch.ones(args.batch_size))
        fit.train_one_epoch(model, [fake], optimizer, config, 0)
        sync()
        del model, optimizer, fake
        for state in ("cold","replay"):
            model, optimizer = new_fit()
            initial_head = model.fc.weight.detach().clone()
            if args.evict_whole_file and state == "cold":
                with path.open("rb") as stream:
                    os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            resident, pages = cache_state(path, cache_rows, evict=state=="cold", indexed_pack=production_pack)
            counters["cold_dispatches"] = 0
            if gpu:
                torch.cuda.reset_peak_memory_stats()
            train, val = TimedBatches(train_ids), TimedBatches(val_ids)
            before = read_bytes()
            begin = monotonic()
            loss = fit.train_one_epoch(model, train, optimizer, config, 0)
            train_s = monotonic()-begin
            val_loss = fit.validate(model, val, config, 0)
            sync()
            seconds = monotonic()-begin
            storage = read_bytes()-before
            if not (math.isfinite(loss) and math.isfinite(val_loss) and
                    train.steps == len(train) and val.steps == len(val)
                    and not torch.equal(initial_head, model.fc.weight)):
                raise RuntimeError("A training update, validation step, or loss check failed.")
            weights = sha256()
            for tensor in model.state_dict().values():
                weights.update(tensor.detach().cpu().contiguous().numpy().tobytes())
            record = dict(total_s=seconds, train_s=train_s, first_step_s=train.first_done,
                          wait_s=sum(train.waits), max_wait_s=max(train.waits), read_bytes=storage,
                          rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                          gpu_mib=torch.cuda.max_memory_reserved()/MIB if gpu else 0,
                          resident=resident, pages=pages, train_loss=loss, val_loss=val_loss,
                          updates=train.steps, val_steps=val.steps, weights=weights.hexdigest())
            if record["rss_mib"] > args.max_rss_mib:
                raise RuntimeError("Worker exceeded the process RSS budget.")
            metrics[state] = record
            dispatches = (f" cold_dispatches={counters['cold_dispatches']}"
                          if mode == "adaptive" else "")
            print(f"{args.worker:16} {state:6} total={seconds:.3f}s train={train_s:.3f}s "
                  f"first_update={train.first_done:.3f}s wait={record['wait_s']:.3f}s "
                  f"read={storage/MIB:.1f}MiB RSSpeak={record['rss_mib']:.0f}MiB "
                  f"GPUreserved={record['gpu_mib']:.0f}MiB resident={resident}/{pages}{dispatches}", flush=True)
            del model, optimizer, initial_head
        # Untimed verification of the loader input, including GPU-decoded output.
        digest = sha256()
        for order in (train_ids,val_ids):
            for item in TimedBatches(order):
                digest.update(len(item[0]).to_bytes(8,"little"))
                for tensor in item:
                    digest.update(tensor.detach().cpu().contiguous().numpy())
        metrics["inputs"] = digest.hexdigest()
    (args.folder/f"{args.worker}.json").write_text(json.dumps(metrics))


def run_child(args, case, folder):
    command = [sys.executable, "-u", str(Path(sys.argv[0]).resolve()), *sys.argv[1:],
               "--worker",case,"--folder",str(folder)]
    with subprocess.Popen(command, start_new_session=True) as proc:
        try:
            next_memory_check = monotonic() + 1
            while proc.poll() is None:
                if monotonic() >= next_memory_check:
                    if case == "source-original":
                        # Count fork-shared pages proportionally across the training process
                        # and its DataLoader workers rather than charging every worker in full.
                        pids = [proc.pid]
                        try:
                            children = Path(f"/proc/{proc.pid}/task/{proc.pid}/children")
                            pids.extend(int(pid) for pid in children.read_text().split())
                        except FileNotFoundError:
                            pass
                        total_kib = 0
                        for pid in pids:
                            try:
                                entries = Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines()
                            except (FileNotFoundError, ProcessLookupError):
                                continue
                            total_kib += sum(int(line.split()[1]) for line in entries
                                             if line.startswith("Pss:"))
                        if total_kib > args.max_rss_mib * 1024:
                            raise RuntimeError("Original loader and workers exceeded the memory budget.")
                    if warm_cache_budget_bytes() < 128 * MIB:
                        raise RuntimeError("Host or cgroup memory headroom fell below 256 MiB.")
                    next_memory_check = monotonic() + 1
                try:
                    status = Path(f"/proc/{proc.pid}/status").read_text()
                except FileNotFoundError:
                    continue
                for line in status.splitlines():
                    if line.startswith("VmHWM:") and int(line.split()[1]) > args.max_rss_mib*1024:
                        raise RuntimeError(f"{case} exceeded the {args.max_rss_mib} MiB RSS budget.")
                sleep(0.1)
            if proc.returncode:
                raise RuntimeError(f"{case} exited with code {proc.returncode}")
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    return json.loads((folder/f"{case}.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=Path(DEFAULT_FILE))
    parser.add_argument("--scratch-dir", type=Path, help="writable directory on the source HDD")
    parser.add_argument("--samples", type=int, default=2048, help="training rows; one more batch is held out")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--loader-mib", type=int, default=384)
    parser.add_argument("--max-rss-mib", type=int, default=4096)
    parser.add_argument("--gpu-mib", type=int, default=8192)
    parser.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    parser.add_argument("--evict-subset", action="store_true", help="request eviction of selected image pages")
    parser.add_argument("--evict-whole-file", action="store_true",
                        help="also evict the entire current input before cold trials; use on private copies")
    parser.add_argument("--compare-original", action="store_true",
                        help="compare the uploaded four-worker starting code with the current paths")
    comparisons = parser.add_mutually_exclusive_group()
    comparisons.add_argument("--compare-index", action="store_true",
                             help="compare raw against serial packed reads with and without the index")
    comparisons.add_argument("--compare-reads", action="store_true",
                             help="compare raw, serial indexed and adaptive indexed reads")
    parser.add_argument("--full-pack", action="store_true",
                        help="use or prepare a persistent full pack for the packed comparisons")
    parser.add_argument("--cache-dir", type=Path, help="persistent --full-pack directory on the source HDD")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--folder", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not sys.platform.startswith("linux") or not args.evict_subset:
        parser.error("Run on Linux with --evict-subset while the training file is idle.")
    args.file = args.file.resolve(strict=True)
    source_shape = check_source(args.file)
    n, args.image_shape = source_shape[0], source_shape[1:]
    row_bytes = math.prod(args.image_shape) * 4
    if not (2 <= args.batch_size <= 1024 and args.batch_size <= args.samples <= 65536
            and args.samples+args.batch_size <= n and args.max_rss_mib > 0 and args.gpu_mib > 0):
        parser.error("Check sample count, batch size, and memory limits against source length.")
    compare_packed = args.compare_index or args.compare_reads
    # The concurrent path holds at most eight extra 4 MiB read buffers.
    check_limits(n, row_bytes, args.batch_size, args.loader_mib - (32 if args.compare_reads else 0))
    if compare_packed and (args.compare_original or args.device != "cuda"):
        parser.error("Packed comparisons require CUDA and already include the original loader.")
    if (args.full_pack and not compare_packed) or (args.cache_dir and not args.full_pack):
        parser.error("--cache-dir requires --full-pack and a packed comparison.")
    if args.compare_original or compare_packed:
        from importlib.util import find_spec
        if find_spec("redshift_estimation.original") is None:
            parser.error("This comparison needs the archive built with --original-dir.")
        if shutil.disk_usage("/dev/shm").free < 8 * args.batch_size * (row_bytes + 4) + 2*MIB:
            parser.error("Four original readers need additional /dev/shm space. Reduce --batch-size.")
    if args.worker:
        worker(args)
        return
    memory_check(args.max_rss_mib)
    if sys.maxsize <= 2**32 or os.uname().machine != "x86_64":
        parser.error("The packaged codec requires Linux x86-64.")
    os.environ.update(OMP_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8", TQDM_DISABLE="1")
    needed = 3*(args.samples+args.batch_size)*(row_bytes+4096)
    with private_dir(args.file, args.scratch_dir, needed) as scratch, tempfile.TemporaryDirectory() as libs:
        folder = Path(scratch)
        # Unpack the original portable wheel privately. No installation or network access.
        wheel = Path(libs)/"codec.whl"
        with zipfile.ZipFile(sys.argv[0]) as app, app.open("vendor/codec.whl") as bundled, wheel.open("wb") as out:
            if shutil.disk_usage(libs).free < app.getinfo("vendor/codec.whl").file_size + 32*MIB:
                raise SystemExit("Insufficient temporary space to unpack the bundled codec.")
            shutil.copyfileobj(bundled, out, 1024**2)
        with zipfile.ZipFile(wheel) as package:
            if shutil.disk_usage(libs).free < sum(i.file_size for i in package.infolist()) + 32*MIB:
                raise SystemExit("Insufficient temporary space for the bundled codec libraries.")
            package.extractall(libs)
        wheel.unlink()
        sys.path.insert(0, libs)
        os.environ["PYTHONPATH"] = os.pathsep.join([libs,os.environ.get("PYTHONPATH","")])
        if args.device == "cuda":
            # A short-lived process checks the GPU before reading scattered source rows.
            preflight = ("import torch; assert torch.cuda.is_available(), "
                         "'CUDA is unavailable. Use the training environment or --device cpu.'")
            if compare_packed:
                preflight += ("; print('PyTorch', torch.__version__, 'CUDA', torch.version.cuda, "
                              "torch.cuda.get_device_name(0), flush=True)")
            subprocess.run([sys.executable, "-c", preflight], check=True)
        print(f"Source {args.file}\nPrivate same-filesystem scratch {folder}\n"
              f"Training {args.samples} rows, validation {args.batch_size}, batch {args.batch_size}, "
              f"device {args.device}. One pending batch in async modes.", flush=True)
        if compare_packed:
            from .index_eval import evaluate, prepare_evaluation
            print(f"h5py {h5py.__version__}, HDF5 {h5py.version.hdf5_version}. "
                  "Residency checks cover selected image pages in the Linux file cache.", flush=True)
            setup_s = prepare_evaluation(args, folder, n, row_bytes)
            evaluate(args, folder, setup_s)
            return
        prepare(args.file, folder, args)
        cases = ["source-sync", "source-window8", "source-ahead", "raw-sync", "raw-ahead",
                 "lz4-sync", "lz4-ahead"]
        if args.device == "cuda":
            cases.append("lz4-gpu")
        if args.compare_original:
            cases = ["source-original", "source-sync", "lz4-ahead"]
            if args.device == "cuda":
                cases.append("lz4-gpu")
        results = {}
        for case in cases:
            memory_check(args.max_rss_mib)
            got = run_child(args, case, folder)
            results[case] = got
            baseline = results[cases[0]]
            for state in ("cold","replay"):
                if (got["inputs"] != baseline["inputs"] or
                        got[state]["weights"] != baseline["cold"]["weights"] or
                        got[state]["train_loss"] != baseline["cold"]["train_loss"] or
                        got[state]["val_loss"] != baseline["cold"]["val_loss"]):
                    raise RuntimeError(f"{case} {state}: input, loss or model state differs from baseline")
        print("\nPASS identical batch pixels, labels, order, losses and final model state in all trials.")
        if args.compare_original:
            best = results[cases[-1]]
            print(f"Baseline is the uploaded four-worker loader and original training functions.")
            for state in ("cold", "replay"):
                pair = (baseline[state], best[state])
                comparable = all(r["resident"] == (0 if state == "cold" else r["pages"]) for r in pair)
                if comparable:
                    print(f"Original / {cases[-1]} {state}: "
                          f"{pair[0]['total_s']:.3f} / {pair[1]['total_s']:.3f} = "
                          f"{pair[0]['total_s']/pair[1]['total_s']:.2f}x (packed file ready)")
                else:
                    print(f"{state} speedup unverified: check page residency in both arms.")
        print("case             cold_s replay_s cold_vs_source replay_vs_source  RSS_peak_MiB GPU_reserved_MiB")
        for case, got in results.items():
            cold, replay = got["cold"], got["replay"]
            deltas = []
            for state in ("cold","replay"):
                pair = (baseline[state], got[state])
                comparable = all(r["resident"] == (0 if state=="cold" else r["pages"]) for r in pair)
                delta = 100*(got[state]["total_s"]/baseline[state]["total_s"]-1)
                deltas.append(f"{delta:+.1f}%" if comparable else "unverified")
            print(f"{case:16} {cold['total_s']:6.2f} {replay['total_s']:8.2f}"
                  f" {deltas[0]:>14} {deltas[1]:>16}"
                  f" {max(cold['rss_mib'],replay['rss_mib']):13.0f} "
                  f"{max(cold['gpu_mib'],replay['gpu_mib']):17.0f}")
        print(f"Each pass completed {baseline['cold']['updates']} Adam updates and "
              f"{baseline['cold']['val_steps']} held-out validation batch. "
              "Cold residency is verified only on rows reporting 0 resident pages.", flush=True)
