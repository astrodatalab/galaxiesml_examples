import multiprocessing as mp
import os
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import pytest

pytest.importorskip("tensorflow")

from redshift_estimation import DataMakerPlus
from redshift_estimation.DataMakerPlus import HDF5DataGenerator


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "galaxies.h5"
    rows = np.arange(7)
    with h5py.File(path, "w") as f:
        f["images"] = np.arange(28, dtype=np.float32).reshape(7, 2, 2)
        f["labels"] = (rows % 3).astype(np.uint8)
        f["g"] = (rows + 10).astype(np.float32)
        f["r"] = (rows + 40).astype(np.int16)
        f["vector"] = np.stack([rows, -rows], axis=1)
        f["classes"] = [b"A", b"B", b"C"]
    return path


def observe_reads(monkeypatch):
    reads = []
    read = h5py.Dataset.__getitem__

    def record(dataset, selection, *args, **kwargs):
        result = read(dataset, selection, *args, **kwargs)
        reads.append((dataset.name, selection, result, dataset))
        return result

    monkeypatch.setattr(h5py.Dataset, "__getitem__", record)
    return reads


def test_reuses_file_and_datasets_and_slices_contiguous_rows(source, monkeypatch):
    opens = []
    open_file = h5py.File.__init__

    def record_open(file, *args, **kwargs):
        open_file(file, *args, **kwargs)
        if isinstance(args[0], (str, os.PathLike)):
            opens.append(file)

    monkeypatch.setattr(h5py.File, "__init__", record_open)
    reads = observe_reads(monkeypatch)
    loader = HDF5DataGenerator(source, numerical_keys=["g", "r"], classes_key="classes",
                               batch_size=3, labels_encoding=False)
    (images, features), labels = loader[0]
    np.testing.assert_array_equal(images[:, 0, 0], np.array([0, 4, 8], np.float32) / 255)
    np.testing.assert_array_equal(features, [[10, 40], [11, 41], [12, 42]])
    np.testing.assert_array_equal(labels, [0, 1, 2])
    labels[:] = 42
    num_opens = len(opens)

    assert len(loader) == 3 and loader.num_items == 7
    np.testing.assert_array_equal(loader.classes, [b"A", b"B", b"C"])
    np.testing.assert_array_equal(loader[0][1], [0, 1, 2])
    np.testing.assert_array_equal(loader[2][1], [0])
    loader._indices[:] = [5, 2, 0, 1, 3, 4, 6]
    (images, features), labels = loader[0]
    np.testing.assert_array_equal(images[:, 0, 0], np.array([0, 8, 20], np.float32) / 255)
    np.testing.assert_array_equal(features, [[10, 40], [12, 42], [15, 45]])
    np.testing.assert_array_equal(labels, [0, 2, 2])

    assert len(opens) == num_opens
    image_reads = [entry for entry in reads if entry[0] == "/images"]
    assert [entry[1] for entry in image_reads[:3]] == [slice(0, 3), slice(0, 3), slice(6, 7)]
    np.testing.assert_array_equal(image_reads[3][1], [0, 2, 5])
    assert all(entry[3] is image_reads[0][3] for entry in image_reads)
    for key in ["/labels", "/g", "/r"]:
        assert sum(entry[0] == key for entry in reads) == 1
    loader.close()
    assert all(not file.id.valid for file in opens)


def test_cache_budget_streams_remaining_columns(source, monkeypatch):
    monkeypatch.setattr(DataMakerPlus, "_AUX_CACHE_BYTES", 35)
    reads = observe_reads(monkeypatch)
    loader = HDF5DataGenerator(source, numerical_keys=["g", "r"], batch_size=2,
                               labels_encoding=False, scaler=False)
    loader[0]
    (images, columns), labels = loader[1]
    np.testing.assert_array_equal(images[:, 0, 0], [8, 12])
    np.testing.assert_array_equal(labels, [2, 0])
    np.testing.assert_array_equal(columns, [[12, 42], [13, 43]])
    assert [entry[1] for entry in reads if entry[0] == "/r"] == [slice(0, 2), slice(2, 4)]
    assert sum(entry[0] == "/g" for entry in reads) == 1
    loader.close()


def test_contiguous_batch_with_missing_label_rows_raises(source):
    with h5py.File(source, "r+") as f:
        f["short_labels"] = [0, 1, 2, 0]
    loader = HDF5DataGenerator(source, y_key="short_labels", batch_size=3,
                               labels_encoding=False)
    np.testing.assert_array_equal(loader[0][1], [0, 1, 2])
    try:
        with pytest.raises(IndexError):
            loader[1]
    finally:
        loader.close()


@pytest.mark.parametrize("encoding", ["hot", "smooth"])
def test_epoch_shuffle_preserves_sorted_batches_and_class_encoding(source, encoding):
    state = np.random.get_state()
    loader = HDF5DataGenerator(source, batch_size=4, num_classes=3, labels_encoding=encoding)
    try:
        np.random.seed(23)
        loader.on_epoch_end()
        expected_rows = np.sort(np.random.RandomState(23).permutation(7)[:4])
        images, encoded = loader[0]
        np.testing.assert_array_equal(images[:, 0, 0], expected_rows.astype(np.float32) * 4 / 255)
        expected = np.eye(3)[expected_rows % 3]
        if encoding == "smooth":
            expected = expected * 0.9 + 0.1 / 3
        np.testing.assert_allclose(encoded, expected)
    finally:
        np.random.set_state(state)
        loader.close()


def test_scaling_reuses_private_float32_image_buffer(source, monkeypatch):
    reads = observe_reads(monkeypatch)
    loader = HDF5DataGenerator(source, mode="test", y_key="missing")
    images = loader[0]
    raw_buffer = next(entry[2] for entry in reads if entry[0] == "/images")
    assert images is raw_buffer
    original = np.array([255.0], dtype=np.float32)
    np.testing.assert_array_equal(loader.apply_normalization(original), [1.0])
    np.testing.assert_array_equal(original, [255.0])
    loader.close()


@pytest.mark.parametrize("override", ["subclass", "base_method"])
def test_custom_normalizer_receives_only_the_image_batch(source, monkeypatch, override):
    class CustomLoader(HDF5DataGenerator):
        def apply_normalization(self, images):
            return images + 10

    loader_class = CustomLoader
    if override == "base_method":
        monkeypatch.setattr(HDF5DataGenerator, "apply_normalization", CustomLoader.apply_normalization)
        loader_class = HDF5DataGenerator
    loader = loader_class(source, mode="test", batch_size=3)
    try:
        np.testing.assert_array_equal(loader[0][:, 0, 0], [10, 14, 18])
    finally:
        loader.close()


def test_callable_augmenter_receives_training_images_in_batch_order_before_scaling(source):
    seen = []

    def augment(*, image):
        seen.append(image[0, 0])
        return {"image": image + len(seen)}

    loader = HDF5DataGenerator(source, batch_size=3, labels_encoding=False, augmenter=augment)
    loader._indices[:] = [5, 2, 0, 1, 3, 4, 6]
    try:
        images, labels = loader[0]
        np.testing.assert_array_equal(images[:, 0, 0], np.array([1, 10, 23], np.float32) / 255)
        np.testing.assert_array_equal(labels, [0, 2, 2])
        loader.mode = "test"
        np.testing.assert_array_equal(loader[0][:, 0, 0], np.array([0, 8, 20], np.float32) / 255)
        assert seen == [0, 8, 20]
    finally:
        loader.close()


def test_test_mode_vector_features_and_unscaled_integer_images(source):
    with h5py.File(source, "r+") as f:
        f["integers"] = np.arange(7, dtype=np.uint16)
    loader = HDF5DataGenerator(source, image_key="integers", numerical_keys=["vector"],
                               y_key="missing", batch_size=3, mode="test", scaler=False)
    ((images, numerical),) = loader[1]
    np.testing.assert_array_equal(images, [3, 4, 5])
    assert images.dtype == np.uint16
    np.testing.assert_array_equal(numerical[:, :, 0], [[3, -3], [4, -4], [5, -5]])
    loader.on_epoch_end()
    loader.scaler = True
    ((scaled, _),) = loader[1]
    np.testing.assert_array_equal(scaled, images.astype(np.float32) / 255)
    loader.close()


def read_labels_in_worker(loader, sender):
    try:
        sender.send(loader[1][1].tolist())
        loader.close()
    finally:
        sender.close()


@pytest.mark.parametrize("method", [m for m in ("spawn", "fork") if m in mp.get_all_start_methods()])
def test_worker_reads_after_parent_warmup_and_close(source, method):
    loader = HDF5DataGenerator(source, batch_size=3, labels_encoding=False)
    loader[0]
    ctx = mp.get_context(method)
    receiver, sender = ctx.Pipe(duplex=False)
    worker = ctx.Process(target=read_labels_in_worker, args=(loader, sender))
    worker.start()
    sender.close()
    try:
        assert receiver.poll(60)
        assert receiver.recv() == [0, 1, 2]
        worker.join(60)
        assert worker.exitcode == 0
    finally:
        if worker.is_alive():
            worker.terminate()
            worker.join()
        receiver.close()
        loader.close()
    with ThreadPoolExecutor(max_workers=4) as threads:
        batches = list(threads.map(loader.__getitem__, [0, 1, 2, 0]))
    assert [batch[1].tolist() for batch in batches] == [[0, 1, 2], [0, 1, 2], [0], [0, 1, 2]]
    loader.close()
    loader.close()
