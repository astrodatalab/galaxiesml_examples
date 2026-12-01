import h5py
import numpy as np
import pytest

from redshift_estimation import hdf5_cache


@pytest.mark.parametrize(("buffer_bytes", "chunks"), [(24, None), (8, (2, 2, 3))])
def test_cache_scan_reads_selected_pixels_in_order_with_bounded_memory(
    tmp_path, monkeypatch, buffer_bytes, chunks
):
    path = tmp_path / "images.h5"
    pixels = np.arange(42, dtype=np.int16).reshape(7, 2, 3)
    with h5py.File(path, "w") as file:
        file.create_dataset("infrared", data=pixels, chunks=chunks)
        file["image"] = [-1]

    addresses = []
    values = []
    read_direct = h5py.Dataset.read_direct

    def record_read(dataset, destination, source_sel=None, dest_sel=None):
        assert dataset.name == "/infrared"
        assert dataset.file.mode == "r"
        assert destination.nbytes <= buffer_bytes
        read_direct(dataset, destination, source_sel, dest_sel)
        addresses.append(destination.ctypes.data)
        block = destination if dest_sel is None else destination[dest_sel]
        values.extend(block.ravel().tolist())

    monkeypatch.setattr(hdf5_cache, "_BUFFER_BYTES", buffer_bytes)
    monkeypatch.setattr(h5py.Dataset, "read_direct", record_read)
    hdf5_cache.warm_image_cache(path, "infrared")

    assert len(set(addresses)) == 1
    assert values == list(range(42))


def test_cache_scan_accepts_empty_image_dataset(tmp_path, capsys):
    path = tmp_path / "empty.h5"
    with h5py.File(path, "w") as file:
        file.create_dataset("image", shape=(0, 5, 64, 64), dtype="f4")
    hdf5_cache.warm_image_cache(path)
    assert "0.0 MiB" in capsys.readouterr().out


@pytest.mark.parametrize("shape", [None, ()])
def test_cache_scan_requires_a_sample_dimension(tmp_path, shape):
    path = tmp_path / "metadata.h5"
    with h5py.File(path, "w") as file:
        file.create_dataset("metadata", shape=shape, dtype="f4")
    with pytest.raises(ValueError, match="sample dimension"):
        hdf5_cache.warm_image_cache(path, "metadata")


def test_subset_scan_reads_only_unique_requested_file_rows(tmp_path, monkeypatch):
    path = tmp_path / "subset.h5"
    with h5py.File(path, "w") as file:
        file["image"] = np.arange(60, dtype="i2").reshape(10, 2, 3)
    observed = []
    read = h5py.Dataset.read_direct

    def record(dataset, dest, *args):
        read(dataset, dest, *args)
        assert dest.nbytes <= 8
        observed.extend(dest.ravel())

    monkeypatch.setattr(hdf5_cache, "_BUFFER_BYTES", 8)
    monkeypatch.setattr(h5py.Dataset, "read_direct", record)
    assert hdf5_cache.warm_image_cache(path, rows=[8, 2, 3, 2], max_mib=1)
    assert observed == [*range(12, 24), *range(48, 54)]


@pytest.mark.parametrize("chunk_rows,expected", [(None, True), (256, False)])
def test_budget_covers_touched_rows_or_chunks(tmp_path, monkeypatch, chunk_rows, expected):
    path = tmp_path / "oversized.h5"
    chunks = (chunk_rows, 4096) if chunk_rows else None
    with h5py.File(path, "w") as file:
        file.create_dataset("image", shape=(1024, 4096), dtype="u1", chunks=chunks)
    calls = []
    monkeypatch.setattr(h5py.Dataset, "read_direct", lambda *args: calls.append(1))
    assert not hdf5_cache.warm_image_cache(path, max_mib=1)
    assert calls == []
    assert hdf5_cache.warm_image_cache(path, rows=[0, 800], max_mib=1) is expected
    assert len(calls) == (2 if expected else 0)


def test_empty_and_invalid_subset(tmp_path):
    path = tmp_path / "bounds.h5"
    with h5py.File(path, "w") as file:
        file["image"] = [4, 3, 2]
    assert hdf5_cache.warm_image_cache(path, rows=[], max_mib=1)
    for rows in ([-1], [3], [1.2], [[1]], [True]):
        with pytest.raises(ValueError, match="rows"):
            hdf5_cache.warm_image_cache(path, rows=rows)


def test_budget_counts_disjoint_pages_for_tiny_rows(tmp_path):
    path = tmp_path / "tinyrows.h5"
    with h5py.File(path, "w") as file:
        file["image"] = np.zeros(512 * 4096, dtype="u1")
    assert not hdf5_cache.warm_image_cache(path, rows=np.arange(512) * 4096, max_mib=1)


@pytest.mark.parametrize("compression", [None, "gzip"])
def test_budget_includes_separate_pages_for_small_chunks(tmp_path, compression):
    page = hdf5_cache.PAGESIZE
    path = tmp_path / "aligned.h5"
    with h5py.File(path, "w", alignment_threshold=1, alignment_interval=page) as file:
        image = file.create_dataset("image", data=np.zeros(512, dtype="u1"),
                                    chunks=(1,), compression=compression)
        pages = {image.id.get_chunk_info_by_coord((row,)).byte_offset // page
                 for row in range(len(image))}
        assert len(pages) == 512
    assert not hdf5_cache.warm_image_cache(path, max_mib=1)


def test_contiguous_full_scan_counts_unaligned_edge_pages(tmp_path):
    path = tmp_path / "contiguous.h5"
    page = hdf5_cache.PAGESIZE
    with h5py.File(path, "w", userblock_size=512) as file:
        image = file.create_dataset("image", data=np.zeros(page, dtype="u1"))
        offset = image.id.get_offset()
        expected = ((offset + page - 1) // page - offset // page + 1) * page
        assert expected > image.nbytes
        assert hdf5_cache._working_set_bytes(image, None) == expected


def test_unknown_source_footprint_streams_without_scanning(tmp_path, monkeypatch):
    path = tmp_path / "linked-storage.h5"
    with h5py.File(path, "w") as file:
        source = file.create_dataset("source", (8, 1024**2), dtype="u1", chunks=(1, 1024**2))
        layout = h5py.VirtualLayout(shape=(8,), dtype="u1")
        layout[:] = h5py.VirtualSource(source)[:, 0]
        file.create_virtual_dataset("virtual", layout)
        file.create_dataset("external", shape=(8,), dtype="u1",
                            external=[(str(tmp_path / "raw.bin"), 0, 8)])
    monkeypatch.setattr(h5py.Dataset, "read_direct", lambda *args: pytest.fail("unexpected read"))
    for key in ("virtual", "external"):
        assert not hdf5_cache.warm_image_cache(path, key, max_mib=1)


@pytest.mark.parametrize("error", [MemoryError(), OSError(12, "out of memory")])
def test_scan_can_yield_to_training_if_memory_runs_out(tmp_path, monkeypatch, error):
    path = tmp_path / "pressure.h5"
    with h5py.File(path, "w") as file:
        file["image"] = [0]

    def exhausted(*args):
        raise error

    monkeypatch.setattr(h5py.Dataset, "read_direct", exhausted)
    assert not hdf5_cache.warm_image_cache(path, max_mib=1)
