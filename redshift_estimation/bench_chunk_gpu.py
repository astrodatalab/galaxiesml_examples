"""Decode one-row GalaxiesML HDF5 bitshuffle+LZ4 chunks on CUDA."""
import ctypes as C
from ctypes.util import find_library
from functools import lru_cache
from importlib.resources import files
from math import prod
from pathlib import Path
import sys
from threading import Lock

import numpy as np
import torch
from .bitshuffle_layout import BLOCK_ELEMENTS, IMAGE_SHAPES, chunk_header, chunk_size_bounds


_module_lock = Lock()


def _load_nvrtc():
    major = torch.version.cuda.split(".")[0]
    # PyPI wheels keep their runtime libraries outside ldconfig's search path.
    dirs = [Path(torch.__file__).parent / "lib", Path(sys.prefix) / "lib"]
    for root in sys.path:
        dirs.extend(Path(root) / "nvidia" / name / "lib" for name in ("cuda_nvrtc", f"cu{major}"))
    candidates = [path for folder in dirs for path in folder.glob(f"libnvrtc.so.{major}*")]
    for name in [*candidates, f"libnvrtc.so.{major}", find_library("nvrtc"), "libnvrtc.so"]:
        if name:
            try:
                return C.CDLL(str(name))
            except OSError:
                continue
    raise RuntimeError(f"Could not load NVRTC for PyTorch CUDA {torch.version.cuda}")


@lru_cache(maxsize=1)
def _decoder_ptx():
    package = files(__package__)
    ptx = package.joinpath("bench_bitshuffle.ptx")
    if ptx.is_file():  # The standalone benchmark archive already includes PTX.
        return ptx.read_bytes()
    from .chunk_ptx import compile_ptx
    return compile_ptx(_load_nvrtc(), package.joinpath("bench_bitshuffle.cu").read_bytes())


def _call(function, *args):
    status = function(*args)
    if status:
        raise RuntimeError(f"{function.__name__} returned CUDA driver error {status}")


@lru_cache(maxsize=None)
def _load_module(device):
    # The process holds one module per PyTorch primary context, shared by all loaders.
    torch.empty(1, device=device)  # Ensure the primary context exists, also on CUDA 11.
    driver = C.CDLL("libcuda.so.1")
    module = C.c_void_p()
    _call(driver.cuModuleLoadData, C.byref(module), C.c_char_p(_decoder_ptx()))
    return driver, module


class ChunkDecoder:
    """Preflight the CUDA decoder on a device and return (GPU images, input labels)."""

    def __init__(self, device="cuda", image_shape=(5, 64, 64)):
        self.image_shape = tuple(image_shape)
        if self.image_shape not in IMAGE_SHAPES:
            raise ValueError(f"Unsupported packed image shape {self.image_shape}")
        row_elements = prod(self.image_shape)
        shuffled = row_elements - row_elements % 8
        self.blocks = (shuffled + BLOCK_ELEMENTS - 1) // BLOCK_ELEMENTS
        device = torch.device(device)
        if (device.type != "cuda" or not sys.platform.startswith("linux")
                or not torch.version.cuda or not torch.cuda.is_available()):
            raise RuntimeError("The CUDA chunk decoder requires Linux and CUDA-enabled PyTorch")
        index = torch.cuda.current_device() if device.index is None else device.index
        self.device = torch.device("cuda", index)
        if self.device.index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA device {self.device} is unavailable")
        try:
            with torch.cuda.device(self.device), _module_lock:
                self.driver, self.module = _load_module(self.device)
                self.function = C.c_void_p()
                kernel = b"decode_images_127" if self.image_shape == (5, 127, 127) else b"decode_images"
                _call(self.driver.cuModuleGetFunction, C.byref(self.function), self.module, kernel)
        except OSError as exc:
            raise RuntimeError(f"Unable to load the CUDA chunk decoder: {exc}") from exc

    def __call__(self, batch):
        payload, bounds, labels = batch
        count = len(labels)
        if (payload.device.type != "cpu" or payload.dtype != torch.uint8 or payload.ndim != 1
                or not payload.is_contiguous()):
            raise ValueError("Expected a contiguous CPU byte tensor for compressed chunk data")
        if (bounds.device.type != "cpu" or bounds.dtype != torch.int32
                or bounds.shape != (count + 1,) or not bounds.is_contiguous()):
            raise ValueError("Expected one contiguous int32 CPU bounds array for the chunks")
        ends = bounds.numpy()
        if ends[0] != 0 or ends[-1] != len(payload) or np.any(ends[1:] <= ends[:-1]):
            raise ValueError("Invalid compressed chunk bounds")
        if count > 65535:
            raise ValueError("Too many compressed chunks for one CUDA batch")
        with torch.cuda.device(self.device):
            pixels = torch.empty((count, *self.image_shape), dtype=torch.float32, device=self.device)
            if count:
                stream = torch.cuda.current_stream(self.device)
                data = payload.to(self.device, non_blocking=True)
                offsets = bounds.to(self.device, non_blocking=True)
                invalid = torch.zeros((), dtype=torch.int32, device=self.device)
                ptrs = [C.c_void_p(t.data_ptr()) for t in (data, offsets, pixels, invalid)]
                params = (C.c_void_p * len(ptrs))(*(C.addressof(p) for p in ptrs))
                _call(self.driver.cuLaunchKernel, self.function, self.blocks, count, 1, 128, 1, 1, 0,
                      C.c_void_p(stream.cuda_stream), params, None)
                # Check a single word on this stream before exposing any pixels.
                bad_row = invalid.item()
                if bad_row:
                    raise ValueError(f"Malformed bitshuffle+LZ4 chunk at batch row {bad_row - 1}")
        return pixels, labels


def raw_batches(file, order, batch_size):
    ds = file["image"]
    header = chunk_header(ds.shape[1:])
    minimum, maximum = chunk_size_bounds(ds.shape[1:])
    all_labels = file["specz_redshift"][:]
    for start in range(0, len(order), batch_size):
        rows = order[start:start + batch_size]
        chunks = [None] * len(rows)
        for i in np.argsort(rows):
            mask, chunk = ds.id.read_direct_chunk((int(rows[i]), 0, 0, 0))
            if mask or not minimum <= len(chunk) <= maximum or not chunk.startswith(header):
                raise ValueError("Unexpected bitshuffle chunk format in the private test copy")
            chunks[i] = chunk
        bounds = torch.empty(len(rows) + 1, dtype=torch.int32, pin_memory=True)
        boundaries = bounds.numpy()
        boundaries[0] = 0
        np.cumsum([len(c) for c in chunks], out=boundaries[1:])
        packed = torch.empty(int(boundaries[-1]), dtype=torch.uint8, pin_memory=True)
        dest = packed.numpy()
        for i, chunk in enumerate(chunks):
            dest[boundaries[i]:boundaries[i + 1]] = np.frombuffer(chunk, dtype=np.uint8)
        labels = torch.from_numpy(np.asarray(all_labels[rows], dtype=np.float32).reshape(-1))
        yield packed, bounds, labels
