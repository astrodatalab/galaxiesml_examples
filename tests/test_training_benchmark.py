import unittest

from redshift_estimation.training_input_bench import prefetched, check_limits


class TrainingBenchmarkTest(unittest.TestCase):
    def test_index_comparison_withholds_cold_speedup_when_one_round_has_resident_pages(self):
        from redshift_estimation.index_eval import comparison

        def record(seconds, resident):
            return {"cold": {"total_s": seconds, "resident": resident, "pages": 10}}
        rounds = [
            {"source-original": record(10, 0), "packed-indexed": record(4, 0)},
            {"source-original": record(12, 0), "packed-indexed": record(6, 0)},
        ]
        self.assertEqual(comparison(rounds, "source-original", "packed-indexed", "cold"), (11, 5))
        rounds[1]["packed-indexed"]["cold"]["resident"] = 1
        self.assertIsNone(comparison(rounds, "source-original", "packed-indexed", "cold"))

    def test_127_benchmark_selects_pages_using_full_rows(self):
        import h5py
        import mmap
        import numpy as np
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from redshift_estimation.training_input_bench import check_source, image_spans

        with TemporaryDirectory() as folder:
            path = Path(folder) / "image.h5"
            with h5py.File(path, "w") as f:
                image = f.create_dataset("image", data=np.zeros((3, 5, 127, 127), dtype="<f4"))
                f["specz_redshift"] = [1., 2., 3.]
                offset = image.id.get_offset() + 2 * 322580
                page = mmap.PAGESIZE
                self.assertEqual(image_spans(image, [2]), [
                    (offset // page * page, (offset + 322580 + page - 1) // page * page)])
            check_source(path)

    def test_zipapp_selects_mkl_layer_before_import_and_passes_it_to_children(self):
        import os
        from pathlib import Path
        import subprocess
        import sys
        import tempfile
        import zipfile
        from tools.build_hdd_training_probe import LAUNCHER

        stub = (
            "import os, subprocess, sys\n"
            "print(os.environ.get('MKL_THREADING_LAYER'), flush=True)\n"
            "def main():\n"
            "    subprocess.run([sys.executable, '-c', "
            "\"import os; print(os.environ.get('MKL_THREADING_LAYER'))\"], check=True)\n"
        )
        with tempfile.TemporaryDirectory() as folder:
            app = Path(folder) / "probe.pyz"
            with zipfile.ZipFile(app, "w") as bundle:
                bundle.writestr("__main__.py", LAUNCHER)
                bundle.writestr("redshift_estimation/__init__.py", "")
                bundle.writestr("redshift_estimation/training_input_bench.py", stub)
            for initial, expected in [(None, "GNU"), ("INTEL", "GNU"), ("SEQUENTIAL", "SEQUENTIAL")]:
                with self.subTest(initial=initial):
                    env = os.environ.copy()
                    env.pop("MKL_THREADING_LAYER", None)
                    if initial:
                        env["MKL_THREADING_LAYER"] = initial
                    result = subprocess.check_output([sys.executable, str(app)], env=env, text=True)
                    self.assertEqual(result.splitlines(), [expected, expected])

    def test_read_ahead_stops_after_one_pending_and_propagates_failure(self):
        from threading import Event
        second = Event()
        consumed = []

        def data():
            consumed.append(1)
            yield 1
            consumed.append(2)
            second.set()
            yield 2
            raise ValueError("reader failed")

        stream = prefetched(iter(data()))
        self.assertEqual(next(stream), 1)
        self.assertTrue(second.wait(2))
        self.assertEqual(consumed, [1, 2])
        self.assertEqual(next(stream), 2)
        with self.assertRaisesRegex(ValueError, "reader failed"):
            next(stream)

    def test_queue_rejects_an_over_budget_batch(self):
        with self.assertRaisesRegex(ValueError, "loader"):
            check_limits(204573, 81920, 256, 16)
        check_limits(204573, 81920, 256, 384)
