import gc
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
if find_spec("torch") is None:
    raise unittest.SkipTest("PyTorch is required for image loader tests")

import torch
from torch.utils.data import DataLoader, Subset, get_worker_info

from redshift_estimation.pytorch.data_manage import HDF5ImageGenerator


def check_worker_file(_worker_id):
    dataset = get_worker_info().dataset.dataset
    path = Path(dataset.src)

    def count_handles():
        handles = h5py.h5f.get_obj_ids(h5py.h5f.OBJ_ALL, h5py.h5f.OBJ_FILE)
        return sum(Path(os.fsdecode(h5py.h5f.get_name(handle))) == path for handle in handles)

    if count_handles() != 0:
        raise AssertionError("Worker inherited an open HDF5 file")
    dataset[0]
    if count_handles() != 1:
        raise AssertionError("Worker did not retain its own HDF5 file")


class ImageLoaderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "images.h5"
        with h5py.File(self.path, "w") as file:
            rows = np.arange(20, dtype=np.float32)
            file["images"] = np.broadcast_to(rows[:, None, None], (20, 2, 3))
            file["labels"] = rows.astype(np.float64)

    def dataset(self, **options):
        defaults = dict(shuffle=False, labels_encoding=False, scaler=False)
        dataset = HDF5ImageGenerator(self.path, **(defaults | options))
        if hasattr(dataset, "close"):
            self.addCleanup(dataset.close)
        return dataset

    def test_default_reader_can_run_without_sklearn(self):
        program = """
import sys
sys.modules['sklearn'] = None
from redshift_estimation.pytorch.data_manage import HDF5ImageGenerator
reader = HDF5ImageGenerator(sys.argv[1], shuffle=False, labels_encoding=False)
assert reader[2][1].item() == 2
reader.close()
"""
        result = subprocess.run([sys.executable, "-c", program, str(self.path)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_single_reads_reuse_one_file_and_image_handle_until_closed(self):
        dataset = self.dataset()
        get_count = h5py.h5f.get_obj_count
        files = get_count(h5py.h5f.OBJ_ALL, h5py.h5f.OBJ_FILE)
        reads = []
        original = h5py.Dataset.__getitem__

        def record(source, key):
            reads.append((source.name, source, key))
            return original(source, key)

        with patch.object(h5py.Dataset, "__getitem__", record):
            for index in [5, 3]:
                _, label = dataset[index]
                self.assertEqual(label.item(), index)

        self.assertEqual(get_count(h5py.h5f.OBJ_ALL, h5py.h5f.OBJ_FILE), files + 1)
        self.assertEqual([name for name, _, _ in reads], ["/images", "/images"])
        self.assertIs(reads[0][1], reads[1][1])
        dataset.close()
        self.assertEqual(get_count(h5py.h5f.OBJ_ALL, h5py.h5f.OBJ_FILE), files)
        self.assertEqual(dataset[7][1].item(), 7)

    def test_batch_reads_contiguous_runs_without_reading_sparse_gaps(self):
        dataset = self.dataset()
        reads = []
        original = h5py.Dataset.__getitem__

        def record(source, key):
            if source.name == "/images":
                reads.append(np.arange(20)[key].reshape(-1).tolist())
            return original(source, key)

        with patch.object(h5py.Dataset, "__getitem__", record):
            batch = dataset.__getitems__([19, 3, 2, 1])
            self.assertEqual(dataset.__getitems__([]), [])
        self.assertCountEqual(reads, [[1, 2, 3], [19]])
        self.assertEqual([y.item() for _, y in batch], [19, 3, 2, 1])

    def test_dataloader_respects_subclass_single_sample_override(self):
        calls = []

        class OffsetLabels(HDF5ImageGenerator):
            __hash__ = None

            def __getitem__(self, index):
                calls.append(index)
                image, label = super().__getitem__(index)
                return image, label + 100

        dataset = OffsetLabels(self.path, shuffle=False, labels_encoding=False, scaler=False)
        self.addCleanup(dataset.close)
        loader = DataLoader(Subset(dataset, [7, 2, 7]), batch_size=3)
        _, labels = next(iter(loader))
        self.assertEqual(calls, [7, 2, 7])
        self.assertEqual(labels.tolist(), [107., 102., 107.])

    def test_active_reads_finish_before_close_or_fork(self):
        dataset = self.dataset()

        def fork_process():
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*multi-threaded.*fork.*",
                                        category=DeprecationWarning)
                pid = os.fork()
            if pid == 0:
                os._exit(0)
            self.assertEqual(os.waitpid(pid, 0)[1], 0)

        actions = [dataset.close]
        if "fork" in mp.get_all_start_methods():
            actions.append(fork_process)
        for action in actions:
            for fetch in [lambda: dataset[1][1].item(), lambda: dataset.__getitems__([1, 2])[0][1].item()]:
                with self.subTest(action=action.__name__), ThreadPoolExecutor(2) as pool:
                    reading = threading.Event()
                    resume = threading.Event()
                    closing = threading.Event()
                    finished = threading.Event()
                    original = h5py.Dataset.__getitem__

                    def pause_read(source, key):
                        reading.set()
                        self.assertTrue(resume.wait(10))
                        return original(source, key)

                    def run_action():
                        closing.set()
                        action()
                        finished.set()

                    with patch.object(h5py.Dataset, "__getitem__", pause_read):
                        read = pool.submit(fetch)
                        try:
                            self.assertTrue(reading.wait(10))
                            close = pool.submit(run_action)
                            self.assertTrue(closing.wait(10))
                            self.assertFalse(finished.wait(0.1), "Closed a file during its HDF5 read")
                        finally:
                            resume.set()
                        self.assertEqual(read.result(timeout=10), 1)
                        close.result(timeout=10)
                    self.assertEqual(dataset[0][1].item(), 0)

    def test_batch_applies_augmenter_in_requested_order_even_with_duplicates(self):
        seen = []
        rng = np.random.default_rng(7)
        deltas = np.random.default_rng(7).integers(20, 100, size=4)

        def augment(image):
            seen.append(int(image[0, 0]))
            image += rng.integers(20, 100)
            return {"image": image}

        dataset = self.dataset(augmenter=augment)
        dataset._indices = np.array([8, 5, 3, 1])
        batch = dataset.__getitems__([2, 0, -1, 2])
        self.assertEqual(seen, [3, 8, 1, 3])
        for (image, label), row, delta in zip(batch, seen, deltas):
            self.assertEqual(tuple(image.shape), (1, 2, 3))
            self.assertEqual(image.dtype, torch.float32)
            self.assertEqual(label.dtype, torch.float32)
            self.assertEqual(label.shape, torch.Size([]))
            self.assertTrue(torch.all(image == row + delta))
            self.assertEqual(label.item(), row)
        batch[0][0].zero_()
        self.assertTrue(torch.all(batch[-1][0] == seen[-1] + deltas[-1]))

    def test_modes_normalization_label_encodings_and_scaling(self):
        with h5py.File(self.path, "a") as file:
            file["images"][2] = [[2, 3, 4], [6, 5, 4]]
            file["bands"] = np.zeros((20, 5, 2, 3), np.int16)
            file["column"] = file["labels"][:].reshape(-1, 1)

        def unexpected_augmentation(image):
            self.fail("Augmented a validation or test image")

        for mode, encoding in [("validation", "hot"), ("test", "smooth")]:
            with self.subTest(mode=mode):
                dataset = self.dataset(mode=mode, labels_encoding=encoding, num_classes=20,
                                       y_key="column", scaler="std", augmenter=unexpected_augmentation)
                (image, label), (constant, _) = dataset.__getitems__([2, 1])
                torch.testing.assert_close(image, torch.tensor([[[-1., -.5, 0.], [1., .5, 0.]]]))
                self.assertTrue(torch.all(constant == -1))
                expected = torch.full((20,), 0.05 if encoding == "smooth" else 0.)
                expected[2] = .95 if encoding == "smooth" else 1.
                torch.testing.assert_close(label, expected)
                dataset.close()

        for scaling in ["minmax", "std"]:
            with self.subTest(scaling=scaling):
                dataset = self.dataset(X_key="bands", y_key="column", y_scaler=scaling, y_range=(-2, 2))
                (bands, scaled), = dataset.__getitems__([0])
                self.assertEqual(bands.shape, torch.Size([5, 2, 3]))
                self.assertEqual(bands.dtype, torch.float32)
                expected = -2. if scaling == "minmax" else -9.5 / np.sqrt(33.25)
                self.assertAlmostEqual(scaled.item(), expected, places=6)
                self.assertAlmostEqual(dataset.inverse_transform_labels(scaled.item()), 0., places=5)
                dataset.close()

    def test_cached_array_labels_are_independent_for_each_fetch(self):
        with h5py.File(self.path, "a") as file:
            file["vectors"] = np.tile(np.array([[[1., 2.]]], np.float32), (20, 1, 1))
        dataset = self.dataset(y_key="vectors")
        dataset[3][1].zero_()
        first, second = dataset.__getitems__([3, 3])
        torch.testing.assert_close(first[1], torch.tensor([1., 2.]))
        first[1].zero_()
        torch.testing.assert_close(second[1], torch.tensor([1., 2.]))
        torch.testing.assert_close(dataset[3][1], torch.tensor([1., 2.]))

    def test_float32_redshift_scaling_for_single_and_batched_reads(self):
        with h5py.File(self.path, "a") as file:
            file["redshift"] = np.arange(20, dtype=np.float32)
        for method in ("minmax", "std"):
            with self.subTest(method=method):
                dataset = self.dataset(y_key="redshift", y_scaler=method)
                label = dataset[4][1].item()
                self.assertAlmostEqual(dataset.inverse_transform_labels(label), 4., places=5)
                self.assertEqual(dataset.__getitems__([4])[0][1].item(), label)
                dataset.close()

    def test_large_and_variable_length_labels_are_read_on_demand(self):
        with h5py.File(self.path, "a") as file:
            labels = file.create_dataset("large", (20_000_000,), dtype="i4", chunks=(128,))
            labels[:20] = np.arange(20)
            file.create_dataset("text", data=[str(i) for i in range(20)], dtype=h5py.string_dtype())
        for name in ["large", "text"]:
            with self.subTest(name=name):
                reads = []
                original = h5py.Dataset.__getitem__

                def record(source, key):
                    if source.name == "/" + name:
                        reads.append(key)
                    return original(source, key)

                with patch.object(h5py.Dataset, "__getitem__", record):
                    dataset = self.dataset(y_key=name, labels_encoding="hot", num_classes=20)
                    self.assertEqual(reads, [])
                    batch = dataset.__getitems__([4, 2, 4])
                self.assertTrue(reads)
                self.assertEqual([int(y.argmax()) for _, y in batch], [4, 2, 4])
                dataset.close()

    def test_dataloader_after_parent_read_uses_shuffled_subset_order_in_workers(self):
        np.random.seed(31)
        dataset = self.dataset(shuffle=True)
        self.assertEqual(dataset[0][1].item(), dataset._indices[0])
        subset = Subset(dataset, [1, 3, 0, 3, 11, 10, 2])
        reference = Subset(dataset._indices.tolist(), subset.indices)
        for context in mp.get_all_start_methods():
            with self.subTest(context=context):
                loader = DataLoader(subset, batch_size=3, shuffle=True, num_workers=2,
                                    multiprocessing_context=context, persistent_workers=True,
                                    worker_init_fn=check_worker_file,
                                    generator=torch.Generator().manual_seed(341))
                expected_loader = DataLoader(reference, batch_size=3, shuffle=True)
                # Seed the samplers independently of the DataLoader's worker seeds.
                loader.sampler.generator = torch.Generator().manual_seed(92)
                expected_loader.sampler.generator = torch.Generator().manual_seed(92)
                try:
                    for _ in range(2):
                        actual = list(loader)
                        expected = torch.cat(list(expected_loader)).float()
                        torch.testing.assert_close(torch.cat([y for _, y in actual]), expected)
                        torch.testing.assert_close(torch.cat([x[:, 0, 0, 0] for x, _ in actual]), expected)
                finally:
                    del loader, expected_loader
                    gc.collect()
                self.assertEqual(dataset[0][1].item(), dataset._indices[0])


if __name__ == "__main__":
    unittest.main()
