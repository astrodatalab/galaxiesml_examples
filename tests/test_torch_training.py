from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import h5py
import numpy as np
if find_spec("torch") is None:
    raise unittest.SkipTest("PyTorch is required for image training tests")

import torch
from torch.utils.data import DataLoader

from redshift_estimation.pytorch import hdf5_training as training
from redshift_estimation.pytorch.utils import calculate_loss


class ImageTrainingTests(unittest.TestCase):
    def test_local_files_preserve_seeded_train_and_validation_order(self):
        rows = np.arange(12, dtype=np.float32)
        with TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("train.h5", "validation.h5")]
            for path in paths:
                with h5py.File(path, "w") as dataset:
                    dataset["image"] = rows.reshape(-1, 1, 1, 1)
                    dataset["specz_redshift"] = rows
            args = SimpleNamespace(
                dataset=1, image_size=1, train_path=paths[0], validation_path=paths[1],
                batch_size=4, data_fraction=0.75, num_workers=0,
            )
            seed = 17
            np.random.seed(seed)
            torch.manual_seed(seed)
            train, val = training.get_dataloaders(args)
            observed = []
            for _ in range(2):
                observed.append([y.tolist() for _, y in train])
                observed.append([y.tolist() for _, y in val])
            del train, val

        train_subset = np.random.default_rng(42).choice(len(rows), 9, replace=False)
        val_subset = np.random.default_rng(43).choice(len(rows), 9, replace=False)
        train_rows = np.random.RandomState(seed).permutation(rows)[train_subset]
        torch.manual_seed(seed)
        train = DataLoader(train_rows, batch_size=4, shuffle=True)
        val = DataLoader(rows[val_subset], batch_size=4, shuffle=False)
        expected = []
        for _ in range(2):
            expected.append([batch.tolist() for batch in train])
            expected.append([batch.tolist() for batch in val])
        self.assertEqual(observed, expected)

    def test_epoch_losses_and_weights_match_original_batch_updates(self):
        args = SimpleNamespace(device="cpu")
        images = torch.tensor([[0.2], [1.1], [3.0], [-0.7], [1.3]])
        labels = torch.tensor([-0.2, 0.7, 4.8, 0.0, 0.5])
        loader = DataLoader(list(zip(images, labels)), batch_size=2)
        model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(0.5)
        reference = deepcopy(model)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)

        train_sum = 0.0
        for x, y in loader:
            reference_optimizer.zero_grad()
            loss = calculate_loss(y.clamp(0, 4), reference(x).squeeze(1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
            reference_optimizer.step()
            train_sum += loss.item()

        self.assertEqual(training.train_one_epoch(model, loader, optimizer, args, 0),
                         train_sum / len(loader))
        self.assertTrue(torch.equal(model.weight, reference.weight))
        with torch.no_grad():
            val_sum = 0.0
            for x, y in loader:
                val_sum += calculate_loss(y, reference(x).squeeze(1)).item()
        self.assertEqual(training.validate(model, loader, args, 0), val_sum / len(loader))

    def test_default_model_predicts_one_redshift_from_five_bands(self):
        model = training._default_model().eval()
        with torch.no_grad():
            predictions = model(torch.zeros(2, 5, 32, 32))
        self.assertEqual(tuple(predictions.shape), (2, 1))

    def test_default_model_initializes_reproducibly(self):
        first = training._default_model()
        torch.manual_seed(137)
        second = training._default_model()
        for (name, weight), (_, other_weight) in zip(first.named_parameters(), second.named_parameters()):
            self.assertTrue(torch.equal(weight, other_weight), name)

    def test_plateau_scheduler_reduces_learning_rate(self):
        model = torch.nn.Linear(1, 1)
        args = SimpleNamespace(scheduler=True, lr=0.01)
        optimizer, scheduler = training.setup_optimizer_and_scheduler(model, args)
        for _ in range(7):
            scheduler.step(1.0)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 0.001)


if __name__ == "__main__":
    unittest.main()
