"""Compare the original and current 64x64 Keras CNN training path on matched batches."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import runpy
import subprocess
import sys
import tempfile
from time import perf_counter

import h5py
import numpy as np
from .training_input_bench import cache_state, read_bytes


def build_model(tf):
    """Fixed 64x64 CNN from train_cnn_v3, shared by both benchmark workers."""
    layers = tf.keras.layers
    image = layers.Input(shape=(5, 64, 64))
    magnitudes = layers.Input(shape=(5,))
    x = image
    for filters in (32, 64):
        x = layers.Conv2D(
            filters, (3, 3), activation="tanh", padding="same", data_format="channels_first"
        )(x)
        x = layers.MaxPooling2D((2, 2), data_format="channels_first")(x)
    x = layers.Flatten()(x)
    for width in (512, 128, 32):
        x = layers.Dense(width, activation="tanh")(x)
    y = layers.Dense(200, activation="relu")(magnitudes)
    y = layers.Dense(200, activation="relu")(y)
    prediction = layers.Dense(1)(layers.Concatenate()([x, y]))
    model = tf.keras.Model([image, magnitudes], prediction)

    def calculate_loss(z_photo, z_spec):
        return 1 - 1.0 / (1.0 + tf.square((z_photo - z_spec) / 0.15))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss=calculate_loss,
        metrics=[tf.keras.metrics.RootMeanSquaredError()],
    )
    return model


def worker(args):
    # This local HDF5 benchmark only needs TensorBoard's local filesystem backend.
    sys.modules["botocore"] = None
    sys.modules["boto3"] = None
    import tensorflow as tf

    if args.worker == "original":
        HDF5DataGenerator = runpy.run_path(str(args.baseline_loader))["HDF5DataGenerator"]
    else:
        from .DataMakerPlus import HDF5DataGenerator

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        sys.exit("Run in the TensorFlow GPU training environment for this channels-first CNN.")
    tf.config.set_logical_device_configuration(
        gpus[0], [tf.config.LogicalDeviceConfiguration(memory_limit=6144)]
    )
    random.seed(7723)
    np.random.seed(7723)
    tf.random.set_seed(7723)
    tf.config.experimental.enable_op_determinism()
    print(
        f"{args.worker} | TensorFlow {tf.__version__} | "
        f"{tf.config.experimental.get_device_details(gpus[0]).get('device_name', 'GPU')}",
        flush=True,
    )
    with h5py.File(args.file, "r") as f:
        d = f["image"]
        if d.shape[1:] != (5, 64, 64) or d.dtype.str != "<f4" or d.id.get_offset() is None:
            sys.exit("Expected contiguous float32 five-band 64x64 images.")
        batches = len(d) // args.batch_size
    if batches < 9:
        sys.exit("The file must contain nine complete batches.")
    order = np.random.default_rng(9901).choice(batches, 9, replace=False)
    rows = (order[:, None] * args.batch_size + np.arange(args.batch_size)).ravel()
    gen = HDF5DataGenerator(
        str(args.file),
        image_key="image",
        y_key="specz_redshift",
        numerical_keys=[f"{b}_cmodel_mag" for b in "grizy"],
        mode="train",
        batch_size=args.batch_size,
        labels_encoding=False,
        shuffle=False,
        scaler=True,
    )

    class View(tf.keras.utils.Sequence):
        def __init__(self, ids):
            self.ids = ids

        def __len__(self):
            return len(self.ids)

        def __getitem__(self, i):
            return gen[int(self.ids[i])]

    train, val = View(order[:8]), View(order[8:])
    model = build_model(tf)

    def weights():
        digest = hashlib.sha256()
        for w in model.weights:
            digest.update(np.ascontiguousarray(w.numpy()))
        return digest.hexdigest()

    initial = weights()
    logs = []
    for epoch in range(2):
        resident, pages = cache_state(args.file, rows, evict=(epoch == 0 and args.evict_subset))
        start_bytes = read_bytes()
        start = perf_counter()
        result = model.fit(
            train,
            validation_data=val,
            epochs=1,
            verbose=0,
            shuffle=False,
            workers=1,
            use_multiprocessing=False,
            max_queue_size=2,
        )
        elapsed = perf_counter() - start
        physical = read_bytes() - start_bytes
        metrics = {k: float(v[-1]) for k, v in result.history.items()}
        count = int(model.optimizer.iterations.numpy())
        if count != 8 * (epoch + 1) or not np.all(np.isfinite(list(metrics.values()))):
            raise RuntimeError(f"Unexpected update count or non-finite metric: {count}, {metrics}")
        print(
            f"{args.worker:8s} epoch={epoch + 1} train+val={elapsed:.3f}s "
            f"storage={physical / 2**20:.1f}MiB resident={resident}/{pages} "
            f"loss={metrics['loss']:.8g} val_loss={metrics['val_loss']:.8g}",
            flush=True,
        )
        logs.append(dict(metrics=metrics, weights=weights(), updates=count))
    inputs = hashlib.sha256()
    for i in order:
        (images, mags), labels = gen[int(i)]
        for array in (images, mags, labels):
            inputs.update(np.ascontiguousarray(array))
    if logs[-1]["weights"] == initial:
        raise RuntimeError("Model weights were never updated")
    if hasattr(gen, "close"):
        gen.close()
    args.result.write_text(json.dumps(dict(initial=initial, logs=logs, inputs=inputs.hexdigest())))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--file", type=Path, required=True)
    p.add_argument("--baseline-loader", type=Path, required=True, help="original DataMakerPlus.py")
    p.add_argument(
        "--evict-subset",
        action="store_true",
        help="evict just the selected image pages before epoch one",
    )
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--worker", choices=["original", "current"], help=argparse.SUPPRESS)
    p.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if sys.platform != "linux" or not 1 <= args.batch_size <= 256:
        p.error("Requires Linux and batch size between 1 and 256.")
    args.file = args.file.resolve(strict=True)
    args.baseline_loader = args.baseline_loader.resolve(strict=True)
    if args.worker:
        worker(args)
        return
    os.environ.update(
        TF_DETERMINISTIC_OPS="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        TF_NUM_INTRAOP_THREADS="4",
        TF_NUM_INTEROP_THREADS="1",
        TF_CPP_MIN_LOG_LEVEL="2",
        TF_USE_LEGACY_KERAS="1",
    )
    results = []
    with tempfile.TemporaryDirectory() as temp:
        for name in ("original", "current"):
            result = Path(temp) / f"{name}.json"
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    __spec__.name,
                    *sys.argv[1:],
                    "--worker",
                    name,
                    "--result",
                    str(result),
                ],
                check=True,
            )
            results.append(json.loads(result.read_text()))
    if results[0] != results[1]:
        raise SystemExit(
            "Outputs differed. Compare the printed losses before interpreting timings."
        )
    print(
        "PASS matched normalized images, five magnitudes, labels, initial weights, "
        "training/validation metrics and model weights after 8 and 16 Adam updates."
    )


if __name__ == "__main__":
    main()
