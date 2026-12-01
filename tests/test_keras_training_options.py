import inspect
from pathlib import Path
import runpy
import sys

import h5py
import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")
pytest.importorskip("tensorflow_probability")
pytest.importorskip("astropy")
from tensorboard.plugins.hparams import api as hp


SCRIPT = Path(__file__).resolve().parents[1] / "redshift_estimation" / "train_cnn_v3.py"


@pytest.mark.parametrize(("size", "flags", "workers", "queue_size", "morphology_splits", "suffix"), [
    (64, [], 1, 10, {"training", "validation", "testing"}, "_with_morphology"),
    (127, ["--image_size", "127", "--workers", "2", "--max-queue-size", "3",
           "--warm-hdd-cache"], 2, 3, {"training"}, ""),
    (64, ["--warm-hdd-cache", "--hdd-cache-budget-mib", "0"], 1, 10, set(), ""),
])
def test_training_cli_selects_split_files_and_configures_fit(
    tmp_path, monkeypatch, size, flags, workers, queue_size, morphology_splits, suffix
):
    for split, label in [("training", 1), ("validation", 2), ("testing", 3)]:
        for file_suffix in (["", "_with_morphology"] if split in morphology_splits else [""]):
            file_path = tmp_path / f"5x{size}x{size}_{split}{file_suffix}.hdf5"
            with h5py.File(file_path, "w") as f:
                f.create_dataset("image", shape=(1, 5, size, size), dtype="u1")
                f["specz_redshift"] = [label]
                for band in "grizy":
                    f[f"{band}_cmodel_mag"] = [0.0]

    signature = inspect.signature(tf.keras.Model.fit)
    observed = {}
    image_reads = []
    read_direct = h5py.Dataset.read_direct

    def record_read(dataset, *args, **kwargs):
        if dataset.name == "/image":
            image_reads.append(Path(dataset.file.filename))
        return read_direct(dataset, *args, **kwargs)

    def capture_fit(*args, **kwargs):
        binding = signature.bind(*args, **kwargs)
        binding.apply_defaults()
        observed.update(binding.arguments)
        observed["reads_before_fit"] = image_reads.copy()

    monkeypatch.setattr(h5py.Dataset, "read_direct", record_read)
    monkeypatch.setattr(tf.keras.Model, "fit", capture_fit)
    monkeypatch.setattr(tf.config, "list_physical_devices", lambda device_type: [])
    callback = hp.KerasCallback
    monkeypatch.setattr(hp, "KerasCallback", lambda _, params: callback(str(tmp_path), params))
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--data-dir", str(tmp_path), *flags])
    with tf.device("/CPU:0"):
        state = runpy.run_path(str(SCRIPT), run_name="__main__")

    for split, loader in [("training", observed["x"]), ("validation", observed["validation_data"]),
                          ("testing", state["test_gen"])]:
        assert Path(loader.src) == tmp_path / f"5x{size}x{size}_{split}{suffix}.hdf5"
    training_file = tmp_path / f"5x{size}x{size}_training{suffix}.hdf5"
    assert observed["reads_before_fit"] == image_reads == (
        [training_file] if "--warm-hdd-cache" in flags and "--hdd-cache-budget-mib" not in flags else []
    )
    assert observed["workers"] == workers
    assert observed["max_queue_size"] == queue_size
    assert observed["use_multiprocessing"] is False
    assert observed["shuffle"] is True
    for key, label in [("x", 1), ("validation_data", 2)]:
        loader = observed[key]
        try:
            (images, _), labels = loader[0]
            assert images.shape == (1, 5, size, size)
            np.testing.assert_array_equal(labels, [label])
            assert loader.shuffle is False
        finally:
            loader.close()


def test_incomplete_families_report_missing_splits(tmp_path, monkeypatch):
    for name in ("training_with_morphology", "validation", "testing"):
        (tmp_path / f"5x64x64_{name}.hdf5").touch()
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--data-dir", str(tmp_path)])
    with pytest.raises(FileNotFoundError) as error:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    for missing in ("validation_with_morphology", "testing_with_morphology", "training"):
        assert f"5x64x64_{missing}.hdf5" in str(error.value)


@pytest.mark.parametrize("flags", [["--workers", "-1"], ["--max-queue-size", "0"],
                                   ["--hdd-cache-budget-mib", "-1"]])
def test_invalid_loader_options_fail_during_argument_parsing(monkeypatch, capsys, flags):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), *flags])
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert error.value.code == 2
    assert f"{flags[0]} must be" in capsys.readouterr().err
