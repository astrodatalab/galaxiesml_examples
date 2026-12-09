import unittest
import weakref
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("PyTorch is required for HDD lookahead tests")

import torch
from torch.utils.data import DataLoader, Subset

from redshift_estimation.pytorch import hdf5_training as training
from redshift_estimation.pytorch.data_manage import HDF5ImageGenerator
from redshift_estimation.pytorch.hdf5_training import get_dataloaders
from redshift_estimation.pytorch.hdd_window import HDDWindowDataLoader


class HDDWindowTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "images.h5"
        rows = np.arange(30, dtype=np.float32)
        with h5py.File(self.path, "w") as file:
            file["image"] = rows[:, None, None, None]
            file["specz_redshift"] = rows

    def loaders(self, **options):
        args = dict(dataset=1, image_size=1, train_path=self.path, validation_path=self.path,
                    batch_size=3, data_fraction=.8, num_workers=0)
        loaders = get_dataloaders(SimpleNamespace(**(args | options)))
        for loader in loaders:
            dataset = loader.dataset.dataset if isinstance(loader.dataset, Subset) else loader.dataset
            self.addCleanup(dataset.close)
        return loaders

    def test_first_batch_then_bounded_sorted_reads(self):
        np.random.seed(19)
        torch.manual_seed(19)
        train, val = self.loaders(hdd_window_batches=4, data_fraction=.75)
        rows_read = []
        get_row = h5py.Dataset.__getitem__

        def record(source, key):
            if source.name == "/image":
                rows_read.extend(np.arange(len(source))[key].reshape(-1).tolist())
            return get_row(source, key)

        with patch.object(h5py.Dataset, "__getitem__", record):
            iterator = iter(train)
            self.assertEqual(rows_read, [])
            # 22 subset samples form seven full batches and a one-sample tail.
            for sizes in ([3], [3, 3, 3], [3, 3, 3, 1]):
                rows_read.clear()
                expected_rows = []
                for position, size in enumerate(sizes):
                    images, labels = next(iterator)
                    self.assertEqual(len(labels), size)
                    torch.testing.assert_close(images[:, 0, 0, 0], labels)
                    if torch.cuda.is_available():
                        self.assertTrue(images.is_pinned() and labels.is_pinned())
                    expected_rows.extend(labels.tolist())
                    if position == 0:
                        self.assertEqual(len(rows_read), sum(sizes))
                self.assertEqual(rows_read, sorted(expected_rows))
            with self.assertRaises(StopIteration):
                next(iterator)
            rows_read.clear()
            next(iter(val))
            self.assertEqual(len(rows_read), 3)

    def test_shuffled_subset_matches_normal_batches_and_rng_each_epoch(self):
        def run(window):
            torch.manual_seed(31)
            np.random.seed(31)
            train, val = self.loaders(hdd_window_batches=window, data_fraction=.75)
            result = []
            for _ in range(2):
                iterator = iter(train)
                self.assertEqual(len(train), 8)
                self.assertEqual(len(iterator), 8)
                # Iterator creation consumes PyTorch's worker seed before the first fetch.
                start = torch.rand(1).item()
                batches = [(labels.tolist(), torch.rand(1).item()) for _, labels in iterator]
                result.append((start, batches, [y.tolist() for _, y in val]))
            self.assertNotEqual(result[0][1][0][0], result[1][1][0][0])
            return result

        self.assertEqual(run(4), run(1))

    def test_one_partial_batch_can_finish_before_first_window(self):
        train, _ = self.loaders(hdd_window_batches=8, data_fraction=.08)
        batches = list(train)
        self.assertEqual(len(batches), 1)
        images, labels = batches[0]
        self.assertEqual(len(labels), 2)
        torch.testing.assert_close(images[:, 0, 0, 0], labels)

    def test_window_uses_actual_row_bytes_and_preserves_subset_batches(self):
        # uint8 is staged as float32 (0.25 MiB/row), float64 takes 0.5 MiB/row on read.
        indices = [11, 4, 2, 7, 3, 8, 1, 10, 9, 0, 5]
        for dtype, batch_size, expected_fetches in [
            ("u1", 2, [2, 2, 4, 0, 3, 0]),
            ("f8", 2, [2, 2, 2, 2, 2, 1]),
            ("f8", 3, [3, 3, 3, 2]),  # One batch exceeds the 1 MiB cap.
        ]:
            with self.subTest(dtype=dtype, batch_size=batch_size):
                path = self.path.with_name(f"{dtype}-{batch_size}.h5")
                with h5py.File(path, "w") as file:
                    images = file.create_dataset("images", (12, 1, 128, 512), dtype=dtype)
                    images[:, 0, 0, 0] = np.arange(12)
                    file["labels"] = np.arange(12)
                dataset = HDF5ImageGenerator(path, shuffle=False, scaler=False, labels_encoding=False)
                self.addCleanup(dataset.close)
                loader = HDDWindowDataLoader(Subset(dataset, indices), batch_size=batch_size,
                                             hdd_window_batches=8, hdd_window_mib=1)
                rows_read = []
                get_row = h5py.Dataset.__getitem__

                def record(source, key):
                    if source.name == "/images":
                        rows_read.extend(np.arange(len(source))[key].reshape(-1).tolist())
                    return get_row(source, key)

                with patch.object(h5py.Dataset, "__getitem__", record):
                    iterator = iter(loader)
                    delivered = 0
                    self.assertEqual(rows_read, [])
                    for expected_fetch in expected_fetches:
                        rows_read.clear()
                        images, labels = next(iterator)
                        self.assertEqual(rows_read, sorted(indices[delivered:delivered + expected_fetch]))
                        self.assertEqual(labels.tolist(), indices[delivered:delivered + batch_size])
                        torch.testing.assert_close(images[:, 0, 0, 0], labels)
                        delivered += len(labels)
                    self.assertEqual(delivered, len(indices))
                    with self.assertRaises(StopIteration):
                        next(iterator)

    def test_cache_warm_maps_logical_subset_through_generator_permutation(self):
        dataset = HDF5ImageGenerator(self.path, X_key="image", y_key="specz_redshift",
                                     shuffle=True, scaler=False, labels_encoding=False)
        self.addCleanup(dataset.close)
        positions = [8, 1, 8, 3]
        reads = []
        read_direct = h5py.Dataset.read_direct

        def record(source, dest, *args, **kwargs):
            read_direct(source, dest, *args, **kwargs)
            if source.name == "/image":
                reads.extend(dest.reshape(-1).tolist())

        with patch.object(h5py.Dataset, "read_direct", record):
            self.assertFalse(dataset.warm_cache(indices=positions, max_mib=0))
            self.assertEqual(reads, [])
            dataset.warm_cache(indices=[])
            self.assertEqual(reads, [])
            self.assertTrue(dataset.warm_cache(indices=positions, max_mib=2))
            self.assertEqual(reads, sorted(set(dataset._indices[positions])))

    def test_custom_augmentation_and_training_share_rng_in_batch_order(self):
        def augment(image):
            return {"image": image + torch.rand(()).item()}

        dataset = HDF5ImageGenerator(self.path, X_key="image", y_key="specz_redshift",
                                     shuffle=False, scaler=False, labels_encoding=False, augmenter=augment)
        self.addCleanup(dataset.close)

        def run(loader):
            torch.manual_seed(15)
            return [(images.flatten().tolist(), labels.tolist(), torch.rand(()).item())
                    for images, labels in loader]

        ordinary = DataLoader(dataset, batch_size=3, shuffle=True)
        windowed = HDDWindowDataLoader(dataset, batch_size=3, shuffle=True, hdd_window_batches=4)
        self.assertEqual(run(windowed), run(ordinary))

    def test_variable_length_images_fetch_one_batch_at_a_time(self):
        with h5py.File(self.path, "a") as file:
            images = file.create_dataset("spectra", (30,), dtype=h5py.vlen_dtype(np.dtype("u1")))
            for i in range(30):
                images[i] = np.array([i, i], dtype="u1")
        dataset = HDF5ImageGenerator(self.path, X_key="spectra", y_key="specz_redshift",
                                     shuffle=False, scaler=False, labels_encoding=False)
        self.addCleanup(dataset.close)
        loader = HDDWindowDataLoader(dataset, batch_size=2, hdd_window_batches=8)
        with patch.object(dataset, "__getitems__", wraps=dataset.__getitems__) as fetch:
            iterator = iter(loader)
            for row in range(0, len(dataset), 2):
                images, labels = next(iterator)
                self.assertEqual(list(fetch.call_args.args[0]), [row, row + 1])
                torch.testing.assert_close(images[:, 0], labels)

    def test_consumed_samples_released_before_fetching_next_window(self):
        train, _ = self.loaders(hdd_window_batches=4)
        references = []
        fetch = HDF5ImageGenerator.__getitems__

        def record(dataset, indices):
            self.assertFalse(any(ref() is not None for ref in references))
            samples = fetch(dataset, indices)
            references[:] = [weakref.ref(image) for image, _ in samples]
            return samples

        with patch.object(HDF5ImageGenerator, "__getitems__", record):
            iterator = iter(train)
            next(iterator)
            next(iterator)
            self.assertEqual(sum(ref() is not None for ref in references), 6)
            list(iterator)
            self.assertFalse(any(ref() is not None for ref in references))

    def test_opt_in_uses_one_reader_when_workers_unspecified(self):
        args = SimpleNamespace(dataset=1, image_size=1, train_path=self.path,
                               validation_path=self.path, batch_size=3, data_fraction=1.0,
                               hdd_window_batches=4)
        train, val = get_dataloaders(args)
        self.addCleanup(train.dataset.close)
        self.addCleanup(val.dataset.close)
        self.assertEqual(train.num_workers, 0)

    def test_trainer_closes_hdf5_files_on_success_and_failure(self):
        args = SimpleNamespace(device="cpu", lr=.01, scheduler=False, epochs=1,
                               save_frequency=5, early_stopping=False)

        def fail_validation(model, inputs):
            if not model.training:
                raise RuntimeError("validation failed")

        for fail in (False, True):
            with self.subTest(fail=fail):
                model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(1, 1))
                if fail:
                    model.register_forward_pre_hook(fail_validation)
                loaders = self.loaders(hdd_window_batches=4, data_fraction=.75 if fail else 1.0)
                # Keep real loaders alive, as a compiled model can retain the training frames.
                with patch.object(training, "get_dataloaders", return_value=loaders):
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, "validation failed"):
                            training._train_model_core(args, model, log_to_mlflow=False)
                    else:
                        training._train_model_core(args, model, log_to_mlflow=False)
                # h5py denies write access while either reader still holds this file open.
                with h5py.File(self.path, "r+"):
                    pass

    def test_invalid_window_options(self):
        for value in (0, -1, True, 2.5):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "hdd_window_batches"):
                self.loaders(hdd_window_batches=value)
        with self.assertRaisesRegex(ValueError, "num_workers"):
            self.loaders(hdd_window_batches=4, num_workers=2)

    def test_invalid_window_mib(self):
        dataset = HDF5ImageGenerator(self.path, X_key="image", y_key="specz_redshift")
        self.addCleanup(dataset.close)
        for value in (0, -1, False, True, 2.5, "2"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "hdd_window_mib"):
                HDDWindowDataLoader(dataset, batch_size=2, hdd_window_batches=8, hdd_window_mib=value)


if __name__ == "__main__":
    unittest.main()
