import errno
import io
import mmap
import os
import sys

import h5py
import numpy as np
import pytest

from redshift_estimation import hdf5_linux


linux_only = pytest.mark.skipif(sys.platform != "linux", reason="Linux mmap API")


@linux_only
def test_warms_only_selected_pages_in_bounded_readonly_maps(tmp_path, monkeypatch):
    page = mmap.ALLOCATIONGRANULARITY
    pixels = np.arange(17 * (page // 2 + 3), dtype=">i2").reshape(17, -1)
    target = tmp_path / "pixels.h5"
    with h5py.File(target, "w", userblock_size=512) as file:
        file["images"] = pixels
    with h5py.File(tmp_path / "links.h5", "w") as file:
        file["linked"] = h5py.ExternalLink(target.name, "/images")

    maps = []
    populated = bytearray()

    class RecordingMap(mmap.mmap):
        def __new__(cls, fd, length, *, access, offset):
            assert access == mmap.ACCESS_READ
            assert os.path.samestat(os.fstat(fd), target.stat())
            maps.append((offset, length))
            return super().__new__(cls, fd, length, access=access, offset=offset)

        def madvise(self, advice):
            assert advice == getattr(mmap, "MADV_POPULATE_READ", 22)
            try:
                super().madvise(advice)
            except OSError as exc:
                if exc.errno in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
                    pytest.skip("Kernel or filesystem lacks MADV_POPULATE_READ")
                raise
            populated.extend(self[:])

    monkeypatch.setattr(mmap, "mmap", RecordingMap)
    monkeypatch.setattr(hdf5_linux, "_MAP_BYTES", 2 * page)
    with h5py.File(tmp_path / "links.h5", "r") as file:
        images = file["linked"]
        assert hdf5_linux.warm_contiguous_pages(images, 3, 14)

    selected = pixels[3:14].tobytes()
    disk = target.read_bytes()
    first_byte = disk.index(pixels.tobytes()) + pixels[:3].nbytes
    start_page = first_byte - first_byte % page
    assert populated == disk[start_page:first_byte] + selected
    assert maps[0][0] == start_page
    assert max(length for _, length in maps) <= 2 * page
    assert all(offset % page == 0 for offset, _ in maps)


def test_unsupported_layouts_and_unallocated_images_fall_back(tmp_path):
    path = tmp_path / "layouts.h5"
    with h5py.File(path, "w") as file:
        file.create_dataset("chunked", data=[1], compression="gzip")
        file.create_dataset("unallocated", shape=(1,), dtype="u1", fillvalue=7)
        file.create_dataset("strings", data=["abc"], dtype=h5py.string_dtype())
        file.create_dataset("external", shape=(1,), dtype="u1",
                            external=[(str(tmp_path / "raw.bin"), 0, 1)])[0] = 9
        layout = h5py.VirtualLayout(shape=(1,), dtype="u1")
        layout[:] = h5py.VirtualSource(file["chunked"])[:]
        file.create_virtual_dataset("virtual", layout)
        plist = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        plist.set_layout(h5py.h5d.COMPACT)
        h5py.h5d.create(file.id, b"compact", h5py.h5t.STD_U8LE,
                        h5py.h5s.create_simple((1,)), dcpl=plist)
    with h5py.File(path, "r") as file:
        for images in file.values():
            assert hdf5_linux.warm_contiguous_pages(images, 0, 1) is False, images.name


def test_file_object_driver_falls_back():
    memory = io.BytesIO()
    with h5py.File(memory, "w") as file:
        file["image"] = [3]
    with h5py.File(memory, "r") as file:
        assert hdf5_linux.warm_contiguous_pages(file["image"], 0, 1) is False


def test_non_linux_falls_back(tmp_path, monkeypatch):
    with h5py.File(tmp_path / "images.h5", "w") as file:
        file["image"] = [7]
    monkeypatch.setattr(sys, "platform", "win32")
    with h5py.File(tmp_path / "images.h5", "r") as file:
        assert hdf5_linux.warm_contiguous_pages(file["image"], 0, 1) is False


@linux_only
@pytest.mark.parametrize("error", [errno.EINVAL, errno.EIO])
def test_old_kernel_falls_back_and_io_errors_propagate(tmp_path, monkeypatch, error):
    path = tmp_path / "images.h5"
    with h5py.File(path, "w") as file:
        file["image"] = [42]

    class FailingAdvice(mmap.mmap):
        def madvise(self, advice):
            raise OSError(error, os.strerror(error))

    monkeypatch.setattr(mmap, "mmap", FailingAdvice)
    with h5py.File(path, "r") as file:
        if error == errno.EINVAL:
            assert hdf5_linux.warm_contiguous_pages(file["image"], 0, 1) is False
        else:
            with pytest.raises(OSError) as caught:
                hdf5_linux.warm_contiguous_pages(file["image"], 0, 1)
            assert caught.value.errno == errno.EIO
