"""Matched original, packed and indexed ResNet18 trials for the Linux evaluation archive."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
from statistics import median
from time import monotonic

import h5py
import numpy as np

from .pack_hdf5 import _source_signature, prepare_packed
from .packed_index import mapped_packet_index


def require_index(path, stream, count):
    table = mapped_packet_index(path, stream, count)
    if table is None:
        raise RuntimeError(f"A verified index is required for this comparison: {path}.idx")
    return table


def prepare_evaluation(args, folder, n, row_bytes):
    rows = np.sort(np.random.default_rng(5897).choice(n, args.samples + args.batch_size, replace=False))
    np.save(folder / "rows.npy", rows)
    cache = folder
    full_exists = False
    if args.full_pack:
        cache = args.cache_dir or args.file.parent / ".galaxiesml-packed"
        name = f"{args.file.stem[:24]}-{_source_signature(args.file)}-full.h5"
        if args.cache_dir is None and not (cache / name).exists():
            if not os.access(cache if cache.exists() else cache.parent, os.W_OK | os.X_OK):
                cache = folder.parent / ".galaxiesml-packed"
        cache.mkdir(parents=True, exist_ok=True)
        if cache.stat().st_dev != args.file.stat().st_dev:
            raise ValueError("Use a full-pack cache on the same filesystem as the source HDD.")
        full_exists = (cache / name).is_file()
        if not full_exists and shutil.disk_usage(cache).free < n * (row_bytes * 1.01 + 512) + 512 * 1024**2:
            raise OSError("Insufficient free space for full-pack preparation. Use the compact comparison.")
    print(f"Preparing {'persistent full' if args.full_pack else 'private compact'} pack in {cache}", flush=True)
    if not args.full_pack:
        from .training_input_bench import cache_state
        resident, pages = cache_state(args.file, rows, evict=True)
        print(f"Before compact preparation: {resident}/{pages} selected source pages resident.", flush=True)
    elif not full_exists:
        print("Full preparation reads the entire source once. Its starting cache residency is uncontrolled.", flush=True)
    start = monotonic()
    pack = prepare_packed(args.file, rows=None if args.full_pack else rows, cache_dir=cache)
    with pack.open("rb") as stream, h5py.File(stream, "r") as f:
        require_index(pack, stream, len(f["image"]))
        all_rows = bool(f.attrs["all_rows"])
    setup_s = monotonic() - start
    (folder / "evaluation.json").write_text(json.dumps({"path": str(pack), "all_rows": all_rows}))
    print(f"Pack ready: {pack}\nPack/index setup {setup_s:.3f}s "
          f"({'reused full image pack' if full_exists else 'built image pack'}); "
          f"pack {pack.stat().st_size/1024**2:.2f} MiB; "
          f"index {Path(str(pack)+'.idx').stat().st_size/1024**2:.3f} MiB.", flush=True)
    return setup_s


def packed_batches(stack: ExitStack, dataset, pack, mode, decoder, batch_size, counters):
    """Run the serial comparison readers or the default packed CUDA pipeline."""
    from unittest.mock import patch
    import torch
    from torch.utils.data import Subset
    from .pytorch import packed_loader

    lookup = (lambda path, stream, count: None) if mode == "hdf5" else require_index
    stack.enter_context(patch.object(packed_loader, "mapped_packet_index", lookup))
    decode_stream = None
    if mode != "adaptive":
        stack.enter_context(patch.object(packed_loader, "_rotational_file", return_value=False))
    else:
        # Match training: reuse one decode stream across both splits and all passes.
        decode_stream = torch.cuda.Stream(device=decoder.device)
        concurrent_read = packed_loader._read_concurrently

        def count_dispatch(pool, runs, read_at):
            counters["cold_dispatches"] += 1
            return concurrent_read(pool, runs, read_at)

        stack.enter_context(patch.object(packed_loader, "_read_concurrently", count_dispatch))

    def batches(order):
        return packed_loader.PackedCUDADataLoader(
            Subset(dataset, order), pack, decoder, shuffle=False, batch_size=batch_size,
            decode_stream=decode_stream)
    return batches


def comparison(rounds, before, after, state):
    for run in rounds:
        for case in (before, after):
            row = run[case][state]
            if row["resident"] != (0 if state == "cold" else row["pages"]):
                return None
    return tuple(median(run[case][state]["total_s"] for run in rounds) for case in (before, after))


def evaluate(args, folder, setup_s):
    from .training_input_bench import memory_check, run_child
    rounds = []
    reference = None
    cases = (("source-original", "packed-indexed", "packed-adaptive") if args.compare_reads else
             ("source-original", "packed-hdf5", "packed-indexed"))
    candidate = cases[-1]
    for order in (cases, tuple(reversed(cases))):
        print(f"Round {len(rounds)+1}: {' / '.join(order)}", flush=True)
        results = {}
        for case in order:
            memory_check(args.max_rss_mib)
            result = run_child(args, case, folder)
            for state in ("cold", "replay"):
                row = result[state]
                signature = (result["inputs"], row["train_loss"], row["val_loss"], row["weights"],
                             row["updates"], row["val_steps"])
                if reference is None:
                    reference = signature
                if signature != reference:
                    raise RuntimeError(f"{case} {state}: batches, losses, update count or final weights differ")
            results[case] = result
        rounds.append(results)
    print("\nPASS identical batches, losses, update counts and final weights across both rounds.")
    print("Medians; train images/s and ms/update include input wait. Total includes validation.")
    print("case            state    total_s  train_img/s  ms/update  first_update_s  train_wait_s  cache_state")
    for case in cases:
        for state in ("cold", "replay"):
            rows = [run[case][state] for run in rounds]
            verified = comparison(rounds, case, case, state) is not None
            print(f"{case:15} {state:6} {median(r['total_s'] for r in rows):8.3f} "
                  f"{median(args.samples/r['train_s'] for r in rows):12.0f} "
                  f"{median(1000*r['train_s']/r['updates'] for r in rows):10.1f} "
                  f"{median(r['first_step_s'] for r in rows):15.3f} "
                  f"{median(r['wait_s'] for r in rows):13.3f}  "
                  f"{'verified' if verified else 'unverified'}")
    for state in ("cold", "replay"):
        for case in cases[:-1]:
            pair = comparison(rounds, case, candidate, state)
            if pair is None:
                print(f"{state} {case} vs {candidate}: cache residency unverified")
            else:
                old, new = pair
                print(f"{state} {case} -> {candidate}: {old:.3f}s -> {new:.3f}s; "
                      f"time saved {old-new:+.3f}s ({100*(old-new)/old:+.1f}%); {old/new:.2f}x")
                if case == "source-original" and state == "cold":
                    print(f"Measured pack/index setup + {candidate} cold median: {setup_s+new:.3f}s.")
