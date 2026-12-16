import pickle
from types import SimpleNamespace

import h5py
import numpy as np
import pytest


@pytest.fixture
def catalog(tmp_path):
    path = tmp_path / "catalog.h5"
    with h5py.File(path, "w") as file:
        file["object_id"] = np.array([2**60 + 2, 2**60, 2**60 + 1], dtype=np.int64)
        file["image"] = np.arange(3, dtype=np.float32).reshape(3, 1, 1, 1)
        file["specz_redshift"] = [0.2, 0.3, 0.4]
        file["mag"] = [12., 10., 11.]
        file["spectra/flux"] = [[20., -2.], [0., -3.], [10., -1.]]
    return path


@pytest.fixture
def spectra(tmp_path):
    path = tmp_path / "spectra.h5"
    with h5py.File(path, "w") as file:
        file["id"] = np.array([2**60, 2**60 + 1, 2**60 + 3, 2**60 + 2], dtype=np.uint64)
        file["flux"] = [[0., -3.], [10., -1.], [30., -4.], [20., -2.]]
    return path


def test_inspect_fields_reports_nested_shapes_without_loading_values(catalog, monkeypatch):
    from redshift_estimation.hdf5_fields import inspect_fields

    def unexpected_read(*args):
        pytest.fail("inspection read an array")

    monkeypatch.setattr(h5py.Dataset, "__getitem__", unexpected_read)
    fields = inspect_fields(catalog)
    assert fields["spectra/flux"] == ((3, 2), "float64")
    assert fields["object_id"] == ((3,), "int64")


@pytest.fixture(params=["torch", "keras"])
def generator(request):
    if request.param == "torch":
        pytest.importorskip("torch")
        from redshift_estimation.pytorch.data_manage import HDF5ImageGenerator
        return HDF5ImageGenerator
    pytest.importorskip("tensorflow")
    from redshift_estimation.DataMakerPlus import HDF5DataGenerator
    return HDF5DataGenerator


def read_batch(loader):
    if hasattr(loader, "__getitems__"):
        from torch.utils.data import DataLoader
        return next(iter(DataLoader(loader, batch_size=3)))
    return loader[0]


@pytest.mark.parametrize("external", [False, True])
def test_spectrum_input_preserves_flux_and_alternate_labels(generator, catalog, spectra, external):
    from redshift_estimation.hdf5_fields import JoinedField

    field = JoinedField(spectra, "flux", id_key="id") if external else "spectra/flux"
    loader = generator.from_fields(catalog, input_key=field, target_key="mag")
    try:
        values, labels = read_batch(loader)
        np.testing.assert_array_equal(values, [[20., -2.], [0., -3.], [10., -1.]])
        np.testing.assert_array_equal(labels, [12., 10., 11.])
        recovered = pickle.loads(pickle.dumps(loader))
        try:
            np.testing.assert_array_equal(read_batch(recovered)[0], values)
        finally:
            recovered.close()
    finally:
        loader.close()


def test_joined_targets_follow_each_image_after_shuffle(generator, catalog, spectra):
    from redshift_estimation.hdf5_fields import JoinedField

    loader = generator.from_fields(catalog, target_key=JoinedField(spectra, "flux", id_key="id"))
    try:
        loader._indices[:] = [1, 2, 0]
        images, targets = read_batch(loader)
        expected = np.array([[20., -2.], [0., -3.], [10., -1.]])
        np.testing.assert_array_equal(targets, expected[np.asarray(images).reshape(-1).astype(int)])
        if hasattr(loader, "__getitems__"):
            values = [y.tolist() for _, y in loader.__getitems__([2, 1, 2])]
            assert values == [[20., -2.], [10., -1.], [20., -2.]]
    finally:
        loader.close()


@pytest.mark.parametrize("problem", ["duplicate", "missing", "length"])
def test_join_rejects_ambiguous_or_missing_rows(generator, catalog, spectra, problem):
    from redshift_estimation.hdf5_fields import JoinedField

    with h5py.File(spectra, "r+") as file:
        if problem == "duplicate":
            file["id"][2] = file["id"][1]
        elif problem == "missing":
            file["id"][3] = 2**60 + 4
        else:
            del file["flux"]
            file["flux"] = np.zeros((3, 5))
    with pytest.raises(ValueError, match=problem):
        generator.from_fields(catalog, input_key=JoinedField(spectra, "flux", id_key="id"))


def test_from_fields_rejects_misaligned_targets(generator, catalog):
    with h5py.File(catalog, "a") as file:
        file["short"] = [5., 6.]
    with pytest.raises(ValueError, match="short"):
        generator.from_fields(catalog, target_key="short")


def test_non_numeric_spectra_fail_before_training(generator, catalog):
    with h5py.File(catalog, "a") as file:
        file["specz_name"] = ["Galaxy A", "Galaxy B", "Galaxy C"]
    with pytest.raises(ValueError, match="specz_name"):
        generator.from_fields(catalog, input_key="specz_name")


def test_string_ids_and_multichannel_flux_preserve_values_and_shape(generator, catalog, spectra):
    from redshift_estimation.hdf5_fields import JoinedField

    with h5py.File(catalog, "a") as file:
        file["name"] = ["B", "C", "A"]
    with h5py.File(spectra, "a") as file:
        file["name"] = [b"A", b"B", b"C"]
        file["bands"] = np.arange(12).reshape(3, 2, 2)
    field = JoinedField(spectra, "bands", id_key="name", source_id_key="name")
    loader = generator.from_fields(catalog, input_key=field)
    try:
        values, _ = read_batch(loader)
        np.testing.assert_array_equal(values, [[[4, 5], [6, 7]], [[8, 9], [10, 11]], [[0, 1], [2, 3]]])
    finally:
        loader.close()


def test_torch_custom_loss_receives_full_unclipped_targets_in_both_passes(catalog):
    torch = pytest.importorskip("torch")
    from redshift_estimation.pytorch import hdf5_training as training

    args = SimpleNamespace(train_path=catalog, validation_path=catalog, input_key="spectra/flux",
                           target_key="mag", batch_size=3, num_workers=0, device="cpu")
    train, validation = training.get_dataloaders(args)
    model = torch.nn.Linear(2, 1)
    torch.nn.init.zeros_(model.weight)
    torch.nn.init.zeros_(model.bias)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.)
    try:
        with pytest.raises(ValueError, match="loss_fn"):
            training.train_one_epoch(model, train, optimizer, args, 0)
        args.loss_fn = torch.nn.L1Loss()
        assert training.train_one_epoch(model, train, optimizer, args, 0) == 11.
        assert training.validate(model, validation, args, 0) == 11.
    finally:
        train.dataset.close()
        validation.dataset.close()


def test_torch_constructor_matches_external_targets_by_id(catalog, spectra):
    pytest.importorskip("torch")
    from redshift_estimation.hdf5_fields import JoinedField
    from redshift_estimation.pytorch.data_manage import HDF5ImageGenerator

    loader = HDF5ImageGenerator(catalog, X_key="image", y_key=JoinedField(spectra, "flux", id_key="id"),
                                 scaler=False, labels_encoding=False, shuffle=False)
    try:
        assert loader[0][1].tolist() == [20., -2.]
    finally:
        loader.close()


def test_torch_vector_target_single_batched_and_cached(catalog):
    pytest.importorskip("torch")
    from redshift_estimation.pytorch.data_manage import HDF5ImageGenerator

    dataset = HDF5ImageGenerator(catalog, X_key="image", y_key="spectra/flux",
                                 shuffle=False, scaler=False, labels_encoding=False)
    try:
        assert dataset[0][1].tolist() == [20., -2.]
        dataset[0][1].zero_()
        assert [y.tolist() for _, y in dataset.__getitems__([2, 0])] == [[10., -1.], [20., -2.]]
    finally:
        dataset.close()


def test_direct_packed_loader_rejects_spectral_inputs(catalog, tmp_path):
    pytest.importorskip("torch")
    from redshift_estimation.pytorch.data_manage import HDF5ImageGenerator
    from redshift_estimation.pytorch.packed_loader import PackedCUDADataLoader

    dataset = HDF5ImageGenerator.from_fields(catalog, input_key="spectra/flux")
    with pytest.raises(ValueError, match="image"):
        PackedCUDADataLoader(dataset, tmp_path / "image-pack.h5", None, batch_size=3, shuffle=False)


def test_torch_factory_honors_custom_keys_with_packable_images(catalog, tmp_path):
    pytest.importorskip("torch")
    from redshift_estimation.pytorch.hdf5_training import get_dataloaders

    with h5py.File(catalog, "a") as file:
        del file["image"]
        file["image"] = np.zeros((3, 5, 64, 64), dtype=np.float32)
    args = SimpleNamespace(train_path=catalog, validation_path=catalog, dataset=1,
                           image_size=64, batch_size=2, num_workers=0, data_fraction=1,
                           input_key="spectra/flux", target_key="mag", device="cuda",
                           packed_cache_dir=tmp_path / "packs")
    train, validation = get_dataloaders(args)
    try:
        assert [(x.tolist(), y.tolist()) for x, y in validation] == [
            ([[20., -2.], [0., -3.]], [12., 10.]), ([[10., -1.]], [11.])]
        assert sorted((float(x[0]), float(y)) for xs, ys in train for x, y in zip(xs, ys)) == [
            (0., 10.), (10., 11.), (20., 12.)]
        assert not args.packed_cache_dir.exists()
    finally:
        train.dataset.close()
        validation.dataset.close()
