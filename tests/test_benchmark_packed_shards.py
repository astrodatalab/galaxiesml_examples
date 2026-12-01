import hashlib

import h5py
import numpy as np
import pytest


def test_disk_order_windows_and_shard_edges_keep_exact_batch_bytes(tmp_path):
    from tools import benchmark_packed_shards as bench

    plugin = pytest.importorskip("hdf5plugin")
    source = tmp_path / "pack.h5"
    shape = (5, 127, 127)
    with h5py.File(source, "w") as file:
        file.attrs["all_rows"] = True
        images = file.create_dataset("image", (10, *shape), "<f4", chunks=(1, *shape),
                                     **plugin.Bitshuffle(nelems=2048, cname="lz4"))
        for i in reversed(range(10)):
            images[i] = np.random.default_rng(i).standard_normal(shape, dtype="f4")
            images.flush()
    with h5py.File(source) as file:
        images = file["image"]
        layouts = bench.prepare(images, tmp_path, 10, 3)
        order = np.array([2, 9, 3, 3, 0, 8, 6])
        expected = []
        for start in range(0, len(order), 2):
            packets = [images.id.read_direct_chunk((int(i), 0, 0, 0))[1]
                       for i in order[start:start + 2]]
            expected.append(hashlib.sha256(b"".join(packets)).digest())
        for layout in layouts:
            for window in (1, 4):
                result = bench.measure(layout, order, batch_size=2, window=window,
                                       budget=2 * 1024**2, direct=False)
                assert result["digests"] == expected
                assert result["window_bytes"] <= 2 * 1024**2
                assert result["reads"] >= 1
            with pytest.raises(ValueError, match="budget"):
                bench.measure(layout, order, batch_size=2, window=4, budget=100, direct=False)
