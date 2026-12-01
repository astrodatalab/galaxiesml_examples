import errno
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys

import h5py
import numpy as np
import pytest


@pytest.fixture
def packer():
    from redshift_estimation import pack_hdf5
    return pack_hdf5


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "training.h5"
    rng = np.random.default_rng(178)
    with h5py.File(path, "w") as file:
        file["image"] = rng.standard_normal((7, 5, 64, 64), dtype=np.float32)
        file["specz_redshift"] = np.arange(7, dtype="f4")
    return path


def test_full_pack_is_lossless_and_reusable_as_a_subset(source, tmp_path, packer):
    pytest.importorskip("hdf5plugin")
    original = hashlib.sha256(source.read_bytes()).digest()
    cache = tmp_path / "cache"
    path = packer.prepare_packed(source, cache_dir=cache)
    before = path.stat().st_mtime_ns
    assert path.parent == cache
    with h5py.File(path, "r") as packed, h5py.File(source, "r") as raw:
        assert set(packed) == {"image"}
        assert packed.attrs["all_rows"]
        image = packed["image"]
        assert image.chunks == (1, 5, 64, 64)
        assert image.dtype.str == "<f4"
        mask, chunk = image.id.read_direct_chunk((0, 0, 0, 0))
        assert mask == 0
        assert struct.unpack_from(">QI", chunk) == (81920, 8192)
        np.testing.assert_array_equal(image[:].view("u4"), raw["image"][:].view("u4"))
    assert packer.prepare_packed(source, rows=[3, 1], cache_dir=cache) == path
    assert path.stat().st_mtime_ns == before
    assert hashlib.sha256(source.read_bytes()).digest() == original


def test_only_new_packs_report_work_and_existing_pack_needs_no_codec(source, packer, capsys, monkeypatch):
    pytest.importorskip("hdf5plugin")
    path = packer.prepare_packed(source, rows=[1, 5])
    output = capsys.readouterr().out
    assert str(source) in output and "2 rows" in output
    assert "MiB" in output and "seconds" in output
    monkeypatch.setitem(sys.modules, "hdf5plugin", None)
    assert packer.prepare_packed(source, rows=[1, 5]) == path
    assert capsys.readouterr().out == ""


def test_new_and_legacy_packs_get_an_index_without_rewriting_pixels(source, packer, monkeypatch):
    pytest.importorskip("hdf5plugin")
    pack = packer.prepare_packed(source)
    index = Path(str(pack) + ".idx")
    assert index.is_file()
    expected = index.read_bytes()
    index.unlink()
    before = (pack.stat().st_mtime_ns, hashlib.sha256(pack.read_bytes()).digest())
    monkeypatch.setitem(sys.modules, "hdf5plugin", None)
    assert packer.prepare_packed(source) == pack
    assert index.read_bytes() == expected
    assert (pack.stat().st_mtime_ns, hashlib.sha256(pack.read_bytes()).digest()) == before


def test_equal_size_index_corruption_and_foreign_index_are_rejected_and_rebuilt(source, packer):
    pytest.importorskip("hdf5plugin")
    from redshift_estimation.packed_index import mapped_packet_index

    full = packer.prepare_packed(source)
    other = source.with_name("other.h5")
    other.write_bytes(source.read_bytes())
    other_pack = packer.prepare_packed(other)
    index = Path(str(full) + ".idx")
    expected = index.read_bytes()
    corrupt = bytearray(expected)
    corrupt[-12:] = corrupt[-24:-12]
    for bad in (bytes(corrupt), Path(str(other_pack) + ".idx").read_bytes()):
        index.write_bytes(bad)
        with full.open("rb") as stream:
            assert mapped_packet_index(full, stream, 7) is None
        assert packer.prepare_packed(source) == full
        assert index.read_bytes() == expected


def test_interrupted_index_build_keeps_existing_pack_usable_and_can_retry(source, packer, monkeypatch):
    pytest.importorskip("hdf5plugin")
    from redshift_estimation import packed_index

    pack = packer.prepare_packed(source)
    index = Path(str(pack) + ".idx")
    index.unlink()
    def fail(file, *args):
        file.write(b"incomplete")
        raise OSError("index write failed")

    with monkeypatch.context() as scoped:
        scoped.setattr(packed_index, "_write_index", fail)
        with pytest.warns(RuntimeWarning, match="Using HDF5 chunk lookup"):
            assert packer.prepare_packed(source) == pack
    assert not index.exists()
    assert not list(pack.parent.glob("*.partial"))
    assert packer.prepare_packed(source) == pack
    assert index.exists()


def test_no_image_scan_if_even_chunk_headers_cannot_fit(source, packer, monkeypatch):
    import shutil

    usage = shutil.disk_usage(source.parent)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: usage._replace(free=16))
    monkeypatch.setattr(h5py.Dataset, "read_direct", lambda *a, **kw: pytest.fail("read image"))
    with pytest.raises(OSError) as failure:
        packer.prepare_packed(source)
    assert failure.value.errno == errno.ENOSPC


def test_changed_source_during_cache_lookup_is_rejected(source, packer, monkeypatch):
    pytest.importorskip("hdf5plugin")
    packer.prepare_packed(source)
    lookup = packer._cache_hit

    def changed_after_lookup(*args):
        hit = lookup(*args)
        stat = source.stat()
        os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        return hit

    monkeypatch.setattr(packer, "_cache_hit", changed_after_lookup)
    with pytest.raises(RuntimeError, match="changed"):
        packer.prepare_packed(source)


def test_partial_pack_maps_rows_reuses_order_and_invalidates_on_source_change(source, packer):
    pytest.importorskip("hdf5plugin")
    path = packer.prepare_packed(source, rows=[5, 2, 1, 5])
    assert packer.prepare_packed(source, rows=[1, 2, 5]) == path
    assert packer.prepare_packed(source, rows=[1, 3, 5]) != path
    with h5py.File(path, "r") as packed, h5py.File(source, "r") as raw:
        assert not packed.attrs["all_rows"]
        assert packed["source_rows"].dtype.str == "<i8"
        np.testing.assert_array_equal(packed["source_rows"][:], [1, 2, 5])
        np.testing.assert_array_equal(packed["image"][:], raw["image"][[1, 2, 5]])
    with h5py.File(source, "r+") as raw:
        raw["image"][2] = 989
    updated = packer.prepare_packed(source, rows=[1, 2, 5])
    assert updated != path
    with h5py.File(updated, "r") as packed:
        np.testing.assert_array_equal(packed["image"][1], 989)


@pytest.mark.parametrize("rows", [None, [6, 1, 2, 4, 2]])
def test_reads_only_selected_runs_in_bounded_blocks(source, rows, packer, monkeypatch):
    pytest.importorskip("hdf5plugin")
    reads = []
    read_direct = h5py.Dataset.read_direct

    def record_read(dataset, dest, source_sel=None, dest_sel=None):
        assert dest.nbytes <= 2 * 81920
        selection = source_sel[0] if isinstance(source_sel, tuple) else source_sel
        reads.append(list(range(*selection.indices(7))))
        return read_direct(dataset, dest, source_sel, dest_sel)

    monkeypatch.setattr(packer, "_STAGING_BYTES", 2 * 81920)
    monkeypatch.setattr(h5py.Dataset, "read_direct", record_read)
    packer.prepare_packed(source, rows=rows)
    assert reads == ([[0, 1], [2, 3], [4, 5], [6]] if rows is None else [[1, 2], [4], [6]])


def test_rejects_external_storage_and_unsupported_layouts(tmp_path, source, packer):
    assert packer.supports_packing(source)
    for kind in ("shape", "endian", "link", "external", "virtual", "missing"):
        path = tmp_path / f"{kind}.h5"
        with h5py.File(path, "w") as file:
            if kind == "shape":
                file.create_dataset("image", (2, 5, 63, 63), dtype="<f4")
            elif kind == "endian":
                file.create_dataset("image", (2, 5, 64, 64), dtype=">f4")
            elif kind == "link":
                file["image"] = h5py.ExternalLink(str(source), "/image")
            elif kind == "external":
                file.create_dataset("image", (1, 5, 64, 64), dtype="<f4",
                                    external=[("pixels.bin", 0, 81920)])
            elif kind == "virtual":
                layout = h5py.VirtualLayout((7, 5, 64, 64), dtype="<f4")
                layout[:] = h5py.VirtualSource(str(source), "/image", shape=layout.shape)
                file.create_virtual_dataset("image", layout)
        assert not packer.supports_packing(path)
        with pytest.raises(ValueError, match="image"):
            packer.prepare_packed(path)


def test_large_images_use_bounded_staging_and_reuse_the_full_pack(tmp_path, packer, monkeypatch):
    pytest.importorskip("hdf5plugin")
    path = tmp_path / "large.h5"
    with h5py.File(path, "w") as file:
        file.create_dataset("image", (40, 5, 127, 127), dtype="<f4")
        file["image"][39] = 39
    read_direct = h5py.Dataset.read_direct
    def checked_read(dataset, dest, *args, **kwargs):
        assert dest.nbytes <= 10 * 1024**2
        return read_direct(dataset, dest, *args, **kwargs)
    monkeypatch.setattr(h5py.Dataset, "read_direct", checked_read)
    ready = packer.prepare_packed(path)
    assert packer.prepare_packed(path, rows=[39, 0]) == ready
    with h5py.File(ready, "r") as packed:
        assert packed["image"].chunks == (1, 5, 127, 127)
        np.testing.assert_array_equal(packed["image"][39], 39)


def test_empty_selection_and_index_validation(source, packer):
    pytest.importorskip("hdf5plugin")
    path = packer.prepare_packed(source, rows=[])
    with h5py.File(path, "r") as packed:
        assert packed["image"].shape == (0, 5, 64, 64)
        assert len(packed["source_rows"]) == 0
    for bad in ([-1], [7], [1.0], [[1]], [True]):
        with pytest.raises(ValueError, match="rows"):
            packer.prepare_packed(source, rows=bad)


def test_existing_unrelated_file_survives_cache_collision(source, packer):
    pytest.importorskip("hdf5plugin")
    path = packer.prepare_packed(source)
    path.write_bytes(b"unrelated contents")
    with pytest.raises(FileExistsError, match="cache"):
        packer.prepare_packed(source)
    assert path.read_bytes() == b"unrelated contents"


def test_failing_read_leaves_no_partial_pack_and_can_retry(source, tmp_path, packer, monkeypatch):
    pytest.importorskip("hdf5plugin")
    cache = tmp_path / "scratch"

    def interrupted(*args, **kwargs):
        raise OSError("read interrupted")

    with monkeypatch.context() as scoped:
        scoped.setattr(h5py.Dataset, "read_direct", interrupted)
        with pytest.raises(OSError, match="read interrupted"):
            packer.prepare_packed(source, cache_dir=cache)
    assert not list(cache.glob("*.h5"))
    assert not list(cache.glob("*.partial"))
    path = packer.prepare_packed(source, cache_dir=cache)
    with h5py.File(path, "r") as result:
        assert result["image"].shape == (7, 5, 64, 64)


def test_cli_accepts_multiple_sources_and_concurrent_preparation(source, tmp_path):
    pytest.importorskip("hdf5plugin")
    second = tmp_path / "validation.h5"
    second.write_bytes(source.read_bytes())
    cache = tmp_path / "cache"
    command = [sys.executable, "-m", "redshift_estimation.pack_hdf5", str(source), str(second),
               "--cache-dir", str(cache)]
    workers = [subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, cwd=Path(__file__).resolve().parents[1],
                                env={**os.environ, "OMP_NUM_THREADS": "1"}) for _ in range(2)]
    for worker in workers:
        _, stderr = worker.communicate(timeout=60)
        assert worker.returncode == 0, stderr
    paths = sorted(cache.glob("*.h5"))
    assert len(paths) == 2
    for path in paths:
        with h5py.File(path, "r") as packed, h5py.File(source, "r") as raw:
            np.testing.assert_array_equal(packed["image"][:], raw["image"][:])


def test_missing_codec_explains_how_to_prepare(source, packer, monkeypatch):
    monkeypatch.setitem(sys.modules, "hdf5plugin", None)
    with pytest.raises(ImportError, match="pip install hdf5plugin"):
        packer.prepare_packed(source)


@pytest.mark.parametrize("available", [False, True], ids=["absent-filter", "decode-only-filter"])
def test_unusable_bitshuffle_encoder_leaves_existing_packs_readable(source, packer, monkeypatch, available):
    pytest.importorskip("hdf5plugin")
    ready = packer.prepare_packed(source)
    filter_avail = h5py.h5z.filter_avail
    filter_info = h5py.h5z.get_filter_info
    monkeypatch.setattr(h5py.h5z, "filter_avail",
                        lambda number: available if number == 32008 else filter_avail(number))
    monkeypatch.setattr(h5py.h5z, "get_filter_info",
                        lambda number: (h5py.h5z.FILTER_CONFIG_DECODE_ENABLED if number == 32008
                                        else filter_info(number)))
    assert packer.prepare_packed(source) == ready
    cache = source.parent / "empty-cache"
    with pytest.raises(ImportError, match="Bitshuffle encoder"):
        packer.prepare_packed(source, cache_dir=cache)
    assert not list(cache.glob("*.h5"))
    assert not list(cache.glob("*.partial"))


def test_existing_exact_subset_preferred_when_full_cache_is_also_present(source, packer):
    pytest.importorskip("hdf5plugin")
    subset = packer.prepare_packed(source, rows=[2, 6])
    full = packer.prepare_packed(source)
    assert packer.prepare_packed(source, rows=[6, 2]) == subset
    assert packer.prepare_packed(source, rows=[1, 4]) == full


def test_falling_free_space_stops_before_next_image_block(source, packer, monkeypatch, tmp_path):
    import shutil

    pytest.importorskip("hdf5plugin")
    cache = tmp_path / "small-volume"
    usage = shutil.disk_usage(tmp_path)

    def constrained_space(path):
        # The first two random images fit. A competing writer then uses the disk.
        used = sum(p.stat().st_size for p in cache.glob("*.partial"))
        return usage._replace(free=usage.free if used < 80000 else 0)

    monkeypatch.setattr(shutil, "disk_usage", constrained_space)
    monkeypatch.setattr(packer, "_STAGING_BYTES", 2 * 81920)
    with pytest.raises(OSError) as failure:
        packer.prepare_packed(source, cache_dir=cache)
    assert failure.value.errno == errno.ENOSPC
    assert not list(cache.glob("*.partial"))
    assert not list(cache.glob("*.h5"))


@pytest.mark.skipif(sys.platform != "linux", reason="Linux per-file size limit")
def test_file_size_limit_allows_compressible_images_and_cleanly_rejects_excess(source, tmp_path):
    pytest.importorskip("hdf5plugin")
    compressible = tmp_path / "zeros.h5"
    with h5py.File(compressible, "w") as file:
        file.create_dataset("image", shape=(256, 5, 64, 64), dtype="<f4")
    code = """
import errno, resource, sys
from redshift_estimation.pack_hdf5 import prepare_packed
import hdf5plugin
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
resource.setrlimit(resource.RLIMIT_FSIZE, (256 * 1024, 256 * 1024))
assert prepare_packed(sys.argv[1], cache_dir=sys.argv[3]).is_file()
try:
    prepare_packed(sys.argv[2], cache_dir=sys.argv[3])
except OSError as error:
    assert error.errno == errno.EFBIG, error
else:
    raise AssertionError("uncompressed random pixels exceeded the file-size limit")
"""
    cache = tmp_path / "limited"
    run = subprocess.run([sys.executable, "-c", code, str(compressible), str(source), str(cache)],
                         cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
                         timeout=60, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    assert run.returncode == 0, (run.stdout, run.stderr)
    assert len(list(cache.glob("*.h5"))) == 1
    assert not list(cache.glob("*.partial"))
