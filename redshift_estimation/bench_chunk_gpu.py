"""Raw HDF5 chunks to GPU tensors for the fixed 64x64 training benchmark."""
import ctypes as C
import pkgutil
import struct

import numpy as np
import torch


class ChunkDecoder:
    def __init__(self):
        torch.cuda.current_stream()
        self.driver = C.CDLL("libcuda.so.1")
        code = pkgutil.get_data("redshift_estimation", "bench_bitshuffle.ptx")
        module = C.c_void_p()
        self._call("cuModuleLoadData", C.byref(module), C.c_char_p(code))
        self.function = C.c_void_p()
        self._call("cuModuleGetFunction", C.byref(self.function), module, b"decode_images")
        self.module = module

    def _call(self, name, *args):
        status = getattr(self.driver, name)(*args)
        if status:
            raise RuntimeError(f"{name} returned CUDA driver error {status}")

    def __call__(self, batch):
        payload, bounds, labels = batch
        stream = torch.cuda.current_stream()
        data = payload.cuda(non_blocking=True)
        offsets = bounds.cuda(non_blocking=True)
        pixels = torch.empty((len(labels), 5, 64, 64), dtype=torch.float32, device="cuda")
        ptrs = [C.c_void_p(t.data_ptr()) for t in (data, offsets, pixels)]
        params = (C.c_void_p * 3)(*(C.addressof(p) for p in ptrs))
        self._call("cuLaunchKernel", self.function, 10, len(labels), 1, 128, 1, 1, 0,
                   C.c_void_p(stream.cuda_stream), params, None)
        return pixels, labels


def raw_batches(file, order, batch_size):
    ds = file["image"]
    all_labels = file["specz_redshift"][:]
    for start in range(0, len(order), batch_size):
        rows = order[start:start + batch_size]
        chunks = [None] * len(rows)
        for i in np.argsort(rows):
            mask, chunk = ds.id.read_direct_chunk((int(rows[i]), 0, 0, 0))
            if mask or not 16 <= len(chunk) <= 2 * 81920 or struct.unpack_from(">QI", chunk) != (81920, 8192):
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
