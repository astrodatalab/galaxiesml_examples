import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from importlib.util import find_spec

import h5py
import numpy as np


class KerasBenchmarkIsolationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.file = self.directory / "train.h5"
        with h5py.File(self.file, "w") as data:
            data["image"] = np.ones((4, 5, 8, 8), dtype=np.float32)
            data["specz_redshift"] = np.arange(4, dtype=np.float32)
            for band in "grizy":
                data[f"{band}_cmodel_mag"] = np.arange(4, dtype=np.float32)

    def run_benchmark(self, *flags):
        repo = Path(__file__).resolve().parents[1]
        paths = [str(self.directory), str(repo), os.environ.get("PYTHONPATH", "")]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, paths)))
        return subprocess.run(
            [sys.executable, "-m", "redshift_estimation.benchmark_hdd",
             "--file", str(self.file), "--warm-cache", *flags],
            cwd=self.directory, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace", timeout=120,
        )

    def test_keras_runtime_failure_still_runs_requested_scan(self):
        (self.directory / "tensorflow.py").write_text("raise OSError('unavailable runtime')")
        result = self.run_benchmark()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unavailable runtime", result.stdout)
        self.assertIn("FAIL Keras", result.stdout)
        self.assertIn("Full scan storage reads", result.stdout)
        self.assertNotIn("PASS Keras", result.stdout)

    @unittest.skipUnless(find_spec("torch"), "requires a loader")
    def test_budget_skip_does_not_report_a_postscan_result(self):
        result = self.run_benchmark("--hdd-cache-budget-mib", "0")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("Skipping image warm-up", result.stdout)
        self.assertNotIn("Full scan storage reads", result.stdout)
        self.assertNotIn("post-scan new seed", result.stdout)

    @unittest.skipUnless(find_spec("torch"), "requires PyTorch")
    def test_fraction_scan_replays_the_selected_subset(self):
        result = self.run_benchmark("--warm-fraction", "0.5")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("2 rows", result.stdout)
        self.assertIn("Subset scan storage reads", result.stdout)
        self.assertRegex(result.stdout, r"torch post-scan new seed\s+2\s")

    @unittest.skipUnless(find_spec("tensorflow"), "requires TensorFlow")
    def test_local_keras_loader_works_with_broken_optional_s3_dependencies(self):
        for module in ("boto3", "botocore"):
            (self.directory / f"{module}.py").write_text(
                "raise AttributeError(\"module 'lib' has no attribute 'X509_V_FLAG_NOTIFY_POLICY'\")"
            )
        result = self.run_benchmark()
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("PASS Keras", result.stdout)
        self.assertIn("Full scan storage reads", result.stdout)
