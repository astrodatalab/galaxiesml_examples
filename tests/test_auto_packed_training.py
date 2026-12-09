from importlib.util import find_spec
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from redshift_estimation.pytorch import hdf5_training as training


def make_args(tmp_path, size=64):
    path = tmp_path / "image.h5"
    with h5py.File(path, "w") as f:
        rng = np.random.default_rng(71)
        f["image"] = rng.standard_normal((16, 5, size, size), dtype=np.float32)
        f["specz_redshift"] = np.linspace(0.05, 1.5, 16, dtype=np.float32)
    return SimpleNamespace(dataset=1, image_size=size, batch_size=3, data_fraction=0.5,
                           train_path=path, validation_path=path, num_workers=0,
                           device="cuda", packed_cache_dir=tmp_path / "cache")


def test_input_mode_rejects_typo(tmp_path):
    args = make_args(tmp_path)
    args.hdf5_input = "raww"
    with pytest.raises(ValueError, match="hdf5_input"):
        training.get_dataloaders(args)


@pytest.mark.parametrize("mode,size,device", [("raw", 64, "cuda"), ("auto", 64, "cpu"),
                                              ("auto", 63, "cuda")])
def test_raw_and_unsupported_paths_do_not_create_packs(tmp_path, mode, size, device):
    args = make_args(tmp_path, size)
    args.hdf5_input = mode
    args.device = device
    train, val = training.get_dataloaders(args)
    assert type(train) is type(val) is torch.utils.data.DataLoader
    assert not args.packed_cache_dir.exists()


requires_cuda_packing = pytest.mark.skipif(
    sys.platform != "linux" or not torch.cuda.is_available() or find_spec("hdf5plugin") is None,
    reason="requires Linux CUDA and the HDF5 bitshuffle filter",
)


@requires_cuda_packing
@pytest.mark.parametrize("size", [64, 127])
@pytest.mark.parametrize("overlap", [True, False], ids=["default-overlap", "overlap-disabled"])
def test_training_packs_reuses_and_matches_raw_updates(tmp_path, size, overlap):
    from redshift_estimation.pytorch.packed_loader import PackedCUDADataLoader

    args = make_args(tmp_path, size)
    if not overlap:
        args.packed_decode_overlap = False
    def run():
        training.set_seed(194)
        model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                                    torch.nn.Linear(5, 1)).to(args.device)
        train, val = training.get_dataloaders(args)
        if isinstance(train, PackedCUDADataLoader):
            assert train.decode_stream is val.decode_stream
            assert (train.decode_stream is not None) == overlap
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        history = []
        for epoch in range(2):
            history.append((training.train_one_epoch(model, train, optimizer, args, epoch),
                            training.validate(model, val, args, epoch)))
        return (type(train), type(val)), history, model.state_dict()

    packed_types, packed_losses, packed_weights = run()
    assert packed_types == (PackedCUDADataLoader, PackedCUDADataLoader)
    files = {p: p.stat().st_mtime_ns for p in args.packed_cache_dir.rglob("*") if p.is_file()}
    assert any(h5py.is_hdf5(str(p)) for p in files)
    assert run()[1] == packed_losses
    assert all(p.stat().st_mtime_ns == mtime for p, mtime in files.items() if h5py.is_hdf5(str(p)))
    args.hdf5_input = "raw"
    args.num_workers = 2
    raw_types, raw_losses, raw_weights = run()
    assert raw_types == (torch.utils.data.DataLoader, torch.utils.data.DataLoader)
    assert raw_losses == packed_losses
    for name in raw_weights:
        assert torch.equal(packed_weights[name], raw_weights[name])


@requires_cuda_packing
def test_direct_packed_loader_defaults_to_overlap_and_accepts_serial_decode(tmp_path):
    from redshift_estimation.pytorch.packed_loader import PackedCUDADataLoader

    _, val = training.get_dataloaders(make_args(tmp_path))
    def check_loader(**options):
        loader = PackedCUDADataLoader(val.dataset, val.packed_path, val.decoder,
                                      shuffle=False, batch_size=3, **options)
        epoch = iter(loader)
        try:
            images, labels = next(epoch)
            return loader.decode_stream, images.cpu(), labels
        finally:
            epoch.close()

    stream, images, labels = check_loader()
    serial, reference, expected_labels = check_loader(decode_stream=None)
    assert stream.device == val.decoder.device and serial is None
    assert torch.equal(images, reference) and torch.equal(labels, expected_labels)


@requires_cuda_packing
def test_overlapping_decode_propagates_errors_before_yielding_the_batch(tmp_path):
    args = make_args(tmp_path)
    _, val = training.get_dataloaders(args)
    decoder = val.decoder
    streams = []

    def fail_second_batch(batch):
        streams.append(torch.cuda.current_stream(decoder.device))
        if len(streams) == 2:
            raise ValueError("invalid packed batch")
        return decoder(batch)

    val.decoder = fail_second_batch
    epoch = iter(val)
    with torch.cuda.stream(torch.cuda.Stream(device=decoder.device)):
        images, labels = next(epoch)
        assert images.is_cuda and labels.is_pinned()
        with pytest.raises(ValueError, match="invalid packed batch"):
            next(epoch)
    assert streams == [val.decode_stream] * 2
    with h5py.File(val.packed_path, "r+") as pack:
        assert len(pack["image"]) == len(val.dataset)


@requires_cuda_packing
def test_offline_full_pack_serves_both_fractional_splits(tmp_path):
    from redshift_estimation.pack_hdf5 import prepare_packed
    args = make_args(tmp_path)
    full_pack = prepare_packed(args.train_path, cache_dir=args.packed_cache_dir)
    before = full_pack.stat().st_mtime_ns
    train, val = training.get_dataloaders(args)
    assert train.packed_path == val.packed_path == full_pack
    assert list(args.packed_cache_dir.glob("*.h5")) == [full_pack]
    assert full_pack.stat().st_mtime_ns == before


@requires_cuda_packing
def test_unwritable_cache_streams_from_source(tmp_path):
    args = make_args(tmp_path)
    args.packed_cache_dir.write_text("occupied")
    with pytest.warns(RuntimeWarning, match="reading source HDF5"):
        train, val = training.get_dataloaders(args)
    assert type(train) is type(val) is torch.utils.data.DataLoader
    assert next(iter(train))[0].shape == (3, 5, 64, 64)
    assert args.packed_cache_dir.read_text() == "occupied"
