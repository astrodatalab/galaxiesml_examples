import math
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import h5py
import numpy as np
if find_spec("torch") is None:
    raise unittest.SkipTest("PyTorch is required for training option tests")

import torch

from redshift_estimation.pytorch import hdf5_training as training


class CudaTrainingOptionTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "images.h5"
        with h5py.File(path, "w") as file:
            file["image"] = np.ones((4, 5, 4, 4), dtype=np.float32)
            file["specz_redshift"] = np.arange(4, dtype=np.float32)
        self.args = SimpleNamespace(device="cpu", dataset=1, image_size=4, train_path=path,
                                    validation_path=path, batch_size=2, data_fraction=1.0,
                                    num_workers=0, lr=0.01, scheduler=False, epochs=1,
                                    save_frequency=10, early_stopping=False)
        self.model = torch.nn.Sequential(torch.nn.Conv2d(5, 1, 3), torch.nn.AdaptiveAvgPool2d(1),
                                         torch.nn.Flatten(1))
        self.flags = ("compile_model", "channels_last", "fused_adam", "cudnn_benchmark")
        self.addCleanup(setattr, torch.backends.cudnn, "benchmark", torch.backends.cudnn.benchmark)
        self.addCleanup(setattr, torch.backends.cudnn, "deterministic", torch.backends.cudnn.deterministic)

    def test_cuda_settings_require_a_cuda_device(self):
        for name in self.flags:
            with self.subTest(option=name):
                args = SimpleNamespace(**vars(self.args), **{name: True})
                with self.assertRaisesRegex(ValueError, name):
                    training._train_model_core(args, self.model, log_to_mlflow=False)

    def test_autotuning_restores_previous_setting_on_success_and_failure(self):
        self.args.device = "cuda"
        self.args.epochs = 0
        self.args.cudnn_benchmark = True
        # Exercise setup and teardown with CPU model parameters and no forward pass.
        with patch.object(self.model, "to", return_value=self.model):
            for initial in (False, True):
                for fail in (False, True):
                    with self.subTest(initial=initial, fail=fail):
                        torch.backends.cudnn.benchmark = initial

                        def loaders(args):
                            self.assertTrue(torch.backends.cudnn.benchmark)
                            self.assertTrue(torch.backends.cudnn.deterministic)
                            if fail:
                                raise RuntimeError("load failed")
                            return (), ()

                        with patch.object(training, "get_dataloaders", loaders):
                            if fail:
                                with self.assertRaisesRegex(RuntimeError, "load failed"):
                                    training._train_model_core(self.args, self.model, log_to_mlflow=False)
                            else:
                                training._train_model_core(self.args, self.model, log_to_mlflow=False)
                        self.assertEqual(torch.backends.cudnn.benchmark, initial)

    def test_fused_adam_keeps_original_hyperparameters_and_scheduler(self):
        self.args.device = torch.device("cuda")
        self.args.fused_adam = True
        self.args.scheduler = True
        optimizer, scheduler = training.setup_optimizer_and_scheduler(self.model, self.args)
        group, = optimizer.param_groups
        self.assertTrue(group["fused"])
        self.assertEqual(group["lr"], 0.01)
        self.assertEqual(group["weight_decay"], 1e-4)
        self.assertIs(scheduler.optimizer, optimizer)

    def test_default_run_logs_cuda_settings_and_preserves_model_identity(self):
        mlflow = ModuleType("mlflow")
        mlflow.pytorch = ModuleType("mlflow.pytorch")
        mlflow.pytorch.log_model = Mock()
        mlflow.log_params = Mock()
        mlflow.log_metric = Mock()
        with patch.dict(sys.modules, {"mlflow": mlflow, "mlflow.pytorch": mlflow.pytorch}):
            loss = training._train_model_core(self.args, self.model)
        self.assertTrue(math.isfinite(loss))
        self.assertEqual(mlflow.log_params.call_args.args[0], dict.fromkeys(self.flags, False))
        self.assertIs(mlflow.pytorch.log_model.call_args.args[0], self.model)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_run_uses_channels_last_in_both_phases_and_keeps_state_dict_keys(self):
        self.args.device = torch.device("cuda")
        for name in self.flags:
            setattr(self.args, name, True)
        observed = []
        self.model.register_forward_pre_hook(
            lambda model, inputs: observed.append((model.training,
                                                    inputs[0].is_contiguous(memory_format=torch.channels_last)))
        )
        original_keys = list(self.model.state_dict())
        # Exercise Module.compile without incurring Inductor code generation in the unit suite.
        compile_eager = self.model.compile
        with patch.object(self.model, "compile", side_effect=lambda: compile_eager(backend="eager")) as compile_call:
            loss = training._train_model_core(self.args, self.model, log_to_mlflow=False)
        self.assertTrue(math.isfinite(loss))
        compile_call.assert_called_once_with()
        self.assertEqual(list(self.model.state_dict()), original_keys)
        self.assertTrue(self.model[0].weight.is_contiguous(memory_format=torch.channels_last))
        self.assertEqual(observed, [(True, True), (True, True), (False, True), (False, True)])
