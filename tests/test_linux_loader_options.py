import multiprocessing as mp
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
if find_spec("torch") is None:
    raise unittest.SkipTest("PyTorch is required for loader option tests")

import torch

from redshift_estimation.pytorch.hdf5_training import get_dataloaders


class LoaderOptionTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "images.h5"
        rows = np.arange(11, dtype=np.float32)
        with h5py.File(path, "w") as file:
            file["image"] = rows[:, None, None, None]
            file["specz_redshift"] = rows
        self.options = dict(dataset=1, image_size=1, train_path=path, validation_path=path,
                            batch_size=3, data_fraction=1.0)

    def loaders(self, **options):
        loaders = get_dataloaders(SimpleNamespace(**self.options, **options))
        for loader in loaders:
            self.addCleanup(loader.dataset.close)
        return loaders

    def test_optional_worker_arguments_preserve_defaults(self):
        for loader in self.loaders():
            self.assertEqual(loader.num_workers, 4)
            self.assertIsNone(loader.multiprocessing_context)
            self.assertTrue(loader.pin_memory)
        for loader in self.loaders(num_workers=0, prefetch_factor=None, multiprocessing_context=None):
            self.assertIsNone(loader.prefetch_factor)
            self.assertIsNone(loader.multiprocessing_context)

    def test_warm_hdd_cache_scans_only_training_images_once_at_setup(self):
        scanned = []
        original_read = h5py.Dataset.read_direct

        def record(dataset, *args, **kwargs):
            scanned.append((Path(dataset.file.filename), dataset.name))
            return original_read(dataset, *args, **kwargs)

        path = self.options["train_path"]
        self.options["validation_path"] = path.with_name("validation.h5")
        with h5py.File(self.options["validation_path"], "w") as validation:
            validation["image"] = np.zeros((2, 1, 1, 1), dtype=np.float32)
            validation["specz_redshift"] = [0.1, 0.2]
        with patch.object(h5py.Dataset, "read_direct", record):
            self.loaders(num_workers=0)
            self.assertEqual(scanned, [])
            train, validation = self.loaders(num_workers=0, warm_hdd_cache=True)
            for _ in range(2):
                list(train)
                list(validation)
        self.assertEqual(scanned, [(path, "/image")])

    def test_worker_options_preserve_training_and_validation_order_across_epochs(self):
        method = "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"

        def epochs(loaders):
            return [[labels.tolist() for _, labels in loader]
                    for _ in range(2) for loader in loaders]

        np.random.seed(17)
        torch.manual_seed(17)
        expected = epochs(self.loaders(num_workers=0))
        np.random.seed(17)
        torch.manual_seed(17)
        loaders = self.loaders(num_workers=2, prefetch_factor=3, multiprocessing_context=method)
        for loader in loaders:
            self.assertEqual(loader.prefetch_factor, 3)
            self.assertEqual(loader.multiprocessing_context.get_start_method(), method)
        self.assertEqual(epochs(loaders), expected)

    def test_fractional_warmup_reads_the_shuffled_training_files_rows(self):
        options = dict(self.options, num_workers=0, data_fraction=.55,
                       warm_hdd_cache=True, hdd_cache_budget_mib=1)
        values = []
        read = h5py.Dataset.read_direct

        def record(source, buffer, *args):
            read(source, buffer, *args)
            if source.name == "/image":
                values.extend(buffer.ravel().tolist())

        def run(warm):
            np.random.seed(77)
            torch.manual_seed(24)
            train, val = get_dataloaders(SimpleNamespace(**(options | {"warm_hdd_cache": warm})))
            self.addCleanup(train.dataset.dataset.close)
            self.addCleanup(val.dataset.dataset.close)
            return [labels.tolist() for _, labels in train]

        with patch.object(h5py.Dataset, "read_direct", record):
            output = run(True)
        self.assertEqual(values, sorted(label for batch in output for label in batch))
        self.assertEqual(len(values), 6)
        self.assertEqual(output, run(False))

    def test_worker_options_require_workers(self):
        for options in ({"prefetch_factor": 1}, {"multiprocessing_context": "spawn"}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "num_workers"):
                self.loaders(num_workers=0, **options)

    def test_prefetch_factor_requires_positive_integer(self):
        for value in (0, -1, 1.5, True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "prefetch_factor"):
                self.loaders(num_workers=1, prefetch_factor=value)

    def test_context_must_be_supported_by_platform(self):
        with self.assertRaisesRegex(ValueError, "multiprocessing_context"):
            self.loaders(num_workers=1, multiprocessing_context="unsupported")


if __name__ == "__main__":
    unittest.main()
