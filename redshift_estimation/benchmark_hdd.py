"""Read-only check of the GalaxiesML HDD loaders on the host that runs training."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
from importlib.util import find_spec
from itertools import islice
from multiprocessing import get_context
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import h5py
import numpy as np

DEFAULT_FILE = Path("/data/HSC/HSC_v6/step2A/64x64/5x64x64_training.hdf5")
BATCH_SIZE = 256
BATCHES = 8
MAGNITUDES = [f"{band}_cmodel_mag" for band in "grizy"]


def process_read_bytes():
    """Storage reads charged to this process by Linux, including readahead."""
    try:
        counters = dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())
        return int(counters["read_bytes"])
    except (OSError, KeyError):
        return None


def read_mib(before, after):
    if before is None or after is None:
        return "n/a"
    return f"{(after - before) / 2**20:.1f}"


def measure(name, batches):
    digest = sha256()
    samples = 0
    first_s = None
    before = process_read_bytes()
    start = perf_counter()
    for arrays in batches:
        if first_s is None:
            first_s = perf_counter() - start
        n = len(arrays[0])
        if not n or any(len(a) != n for a in arrays):
            raise ValueError("Inconsistent batch dimensions")
        digest.update(n.to_bytes(8, "little"))
        for array in arrays:
            digest.update(np.ascontiguousarray(array))
        samples += n
    elapsed = perf_counter() - start
    after = process_read_bytes()
    if not samples:
        raise ValueError("Loader returned zero images")
    print(f"{name:26s} {samples:6d} {first_s:8.3f} {elapsed:8.3f} "
          f"{samples / elapsed:9.0f} {read_mib(before, after):>10}", flush=True)
    return samples, digest.digest()


def torch_run(training, path, seed, window, name, capture=None, *,
              warm=False, fraction=1.0, max_mib=None):
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
    # Only the confirmed training file is needed. The validation loader is never iterated.
    settings = SimpleNamespace(dataset=1, image_size=64, data_fraction=fraction, batch_size=BATCH_SIZE,
                               train_path=path, validation_path=path, num_workers=0,
                               hdd_window_batches=window)
    with ExitStack() as opened:
        train, validation = training.get_dataloaders(settings)
        for loader in (train, validation):
            base = getattr(loader.dataset, "dataset", loader.dataset)
            opened.callback(base.close)
        if warm:
            before = process_read_bytes()
            if training.warm_training_images(train.dataset, max_mib):
                kind = "Subset" if fraction < 1 else "Full"
                print(f"{kind} scan storage reads: {read_mib(before, process_read_bytes())} MiB.",
                      flush=True)
            else:
                name = "torch streaming new seed"

        def arrays():
            for images, labels in islice(train, BATCHES):
                if capture is not None and not capture:
                    capture.append((images[:16].clone(), labels[:16].clone()))
                yield images.numpy(), labels.numpy()

        return measure(name, arrays())


def check_torch(path, nrows, resnet):
    import torch
    from .pytorch import hdf5_training as training

    print(f"PyTorch {torch.__version__}. One reader, batch size {BATCH_SIZE}.", flush=True)
    # Give each setting a first visit on a different seeded trace. Replay each
    # trace through the other setting to check order and record cached timings.
    digests = {}
    capture = [] if resnet else None
    for trace, seed, window, visit in [
        ("A", 1871, 1, "first"), ("B", 2837, 8, "first"),
        ("A", 1871, 8, "replay"), ("B", 2837, 1, "replay"),
    ]:
        name = f"torch {trace} {visit} window={window}"
        count, digest = torch_run(training, path, seed, window, name,
                                  capture if visit == "replay" else None)
        if count != min(nrows, BATCHES * BATCH_SIZE):
            raise ValueError(f"{name}: incorrect sample count {count}")
        if visit == "first":
            digests[trace] = digest
        elif digest != digests[trace]:
            raise ValueError(f"{name}: images, labels or batch boundaries differed from first visit")
    print("PASS PyTorch: identical images, labels and batch order on both shuffled traces.", flush=True)
    if resnet:
        if find_spec("torchvision") is None:
            raise SystemExit("--resnet requires torchvision in this Python environment.")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = training._default_model().to(device)
        previous = model.conv1.weight.detach().clone()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)
        loss = training.train_one_epoch(model, capture, optimizer, SimpleNamespace(device=device), 0)
        if not np.isfinite(loss) or torch.equal(previous, model.conv1.weight.detach()):
            raise ValueError("ResNet18 training step failed the loss or weight-update check")
        print(f"PASS ResNet18: {len(capture[0][1])} images, one Adam step on {device}, loss={loss:.6f}.",
              flush=True)


def check_keras(path, seed=9901):
    from .DataMakerPlus import HDF5DataGenerator
    import tensorflow as tf

    print(f"Keras loader via TensorFlow {tf.__version__}.", flush=True)
    loader = HDF5DataGenerator(str(path), image_key="image", y_key="specz_redshift",
                               numerical_keys=MAGNITUDES, labels_encoding=False,
                               batch_size=BATCH_SIZE, shuffle=False, scaler=True)
    try:
        batches = np.random.default_rng(seed).choice(len(loader), size=min(BATCHES, len(loader)),
                                                     replace=False)

        def arrays():
            for batch in batches:
                (images, magnitudes), labels = loader[int(batch)]
                yield images, magnitudes, labels

        observed = measure("keras shuffled batches", arrays())
    finally:
        loader.close()

    # Independent reference runs after the timed path, using the raw HDF5 columns.
    with h5py.File(path, "r") as file:
        def reference():
            for batch in batches:
                rows = slice(int(batch) * BATCH_SIZE, (int(batch) + 1) * BATCH_SIZE)
                images = file["image"][rows].astype("float32", copy=False)
                images /= 255.0
                magnitudes = np.stack([file[key][rows] for key in MAGNITUDES], axis=-1)
                yield images, magnitudes, file["specz_redshift"][rows]

        expected = measure("keras reference replay", reference())
    if observed != expected:
        raise ValueError("Keras output differed from direct HDF5 reads")
    print("PASS Keras: normalized pixels, all five magnitudes and labels match HDF5.", flush=True)


def _local_keras_check(path, seed):
    # TensorBoard probes its optional S3 backend during TensorFlow import.
    # This child only reads a local HDF5 file and can use its local-filesystem fallback.
    sys.modules["botocore"] = None
    sys.modules["boto3"] = None
    check_keras(path, seed)


def run_keras_check(path, seed=9901):
    worker = get_context("spawn").Process(target=_local_keras_check, args=(path, seed))
    worker.start()
    worker.join()
    if worker.exitcode:
        print(f"FAIL Keras: check exited with status {worker.exitcode}. See the error above.",
              file=sys.stderr, flush=True)
    return worker.exitcode == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE, help="GalaxiesML training HDF5")
    parser.add_argument("--warm-cache", action="store_true",
                        help="warm the image dataset if it fits, then time another sample")
    parser.add_argument("--hdd-cache-budget-mib", type=int,
                        help="additional cap on the image working set for --warm-cache")
    parser.add_argument("--warm-fraction", type=float, default=1.0,
                        help="fraction of training rows for the final PyTorch warm-up and replay")
    parser.add_argument("--resnet", action="store_true",
                        help="also check one PyTorch ResNet18 optimizer step on a real batch subset")
    args = parser.parse_args()
    if args.hdd_cache_budget_mib is not None and args.hdd_cache_budget_mib < 0:
        parser.error("--hdd-cache-budget-mib must be nonnegative")
    if not 0 < args.warm_fraction <= 1 or (args.warm_fraction < 1 and not args.warm_cache):
        parser.error("--warm-fraction must be in (0, 1] and requires --warm-cache for subsets")
    path = args.file.expanduser().resolve()
    if not path.is_file():
        parser.error(f"Training file missing: {path}. Supply --file /path/to/training.hdf5.")
    with h5py.File(path, "r") as file:
        images = file["image"]
        nrows = len(images)
        if not nrows or "specz_redshift" not in file or len(file["specz_redshift"]) != nrows:
            parser.error("Expected nonempty, aligned image and specz_redshift datasets")
        print(f"{path}\nimage={images.shape} dtype={images.dtype} chunks={images.chunks} "
              f"compression={images.compression}", flush=True)
        missing = [key for key in MAGNITUDES if key not in file]

    torch_ready = find_spec("torch") is not None and find_spec("tqdm") is not None
    if args.warm_fraction < 1 and (not torch_ready or int(nrows * args.warm_fraction) < 1):
        parser.error("A subset warm-up requires PyTorch and at least one selected row")
    keras_ready = find_spec("tensorflow") is not None and not missing
    if not torch_ready:
        print("SKIP PyTorch: requires torch and tqdm in this Python environment.", flush=True)
    if not keras_ready:
        reason = f"missing HDF5 columns: {', '.join(missing)}" if missing else "tensorflow unavailable"
        print(f"SKIP Keras: {reason}.", flush=True)
    if (args.resnet and not torch_ready) or not (torch_ready or keras_ready):
        parser.exit(2, f"Use the Python environment used for training. Current Python: {sys.executable}\n")

    print("Times include batch consumption and hashing. First visit may hit an existing cache.\n"
          "test                       images  first_s   loop_s  images/s   read_MiB", flush=True)
    if torch_ready:
        check_torch(path, nrows, args.resnet)
    keras_passed = True
    if keras_ready:
        keras_passed = run_keras_check(path)
    if args.warm_cache and torch_ready:
        from .pytorch import hdf5_training
        torch_run(hdf5_training, path, 5897, 1, "torch post-scan new seed", warm=True,
                  fraction=args.warm_fraction, max_mib=args.hdd_cache_budget_mib)
    elif args.warm_cache:
        from .hdf5_cache import warm_image_cache

        before = process_read_bytes()
        if warm_image_cache(path, max_mib=args.hdd_cache_budget_mib):
            print(f"Full scan storage reads: {read_mib(before, process_read_bytes())} MiB.", flush=True)
            if keras_passed:
                keras_passed = run_keras_check(path, seed=5897)
    if not keras_passed:
        parser.exit(1, "Benchmark incomplete: Keras failed. Other reported results are available above.\n")


if __name__ == "__main__":
    main()
