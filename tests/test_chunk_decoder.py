import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("PyTorch is required for the chunk decoder tests")

import torch

from redshift_estimation.bench_chunk_gpu import ChunkDecoder, raw_batches


class DecoderAvailabilityTests(unittest.TestCase):
    def test_cpu_target_fails_preflight(self):
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            ChunkDecoder(torch.device("cpu"))


@unittest.skipUnless(sys.platform.startswith("linux") and torch.cuda.is_available()
                     and find_spec("hdf5plugin"), "requires Linux CUDA and hdf5plugin")
class ChunkDecoderTests(unittest.TestCase):
    def setUp(self):
        import hdf5plugin

        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = h5py.File(Path(folder.name) / "packed.h5", "w")
        self.addCleanup(self.file.close)
        # Compare raw bits, including signed zero and a noncanonical NaN payload.
        bits = np.random.default_rng(12).integers(2**32, size=(2, 5, 64, 64), dtype=np.uint32)
        bits[0, 0, 0, :3] = [0, 0x80000000, 0x7fc00025]
        bits[1, :, :32] = 0
        self.expected = bits[[1, 0]].view(np.int32)
        self.file.create_dataset("image", data=bits.view(np.float32), chunks=(1, 5, 64, 64),
                                 **hdf5plugin.Bitshuffle(nelems=2048, cname="lz4"))
        self.file["specz_redshift"] = np.array([1.25, -8], dtype=np.float32)
        self.file.flush()
        self.batch = next(raw_batches(self.file, np.array([1, 0]), 2))

    def test_repository_decoder_preserves_exact_bits_on_requested_device_and_stream(self):
        device = torch.device("cuda", torch.cuda.device_count() - 1)
        decoder = ChunkDecoder(device)
        with torch.cuda.stream(torch.cuda.Stream(device)):
            pixels, labels = decoder(self.batch)
            self.assertEqual(pixels.device, device)
            self.assertEqual(pixels.dtype, torch.float32)
            np.testing.assert_array_equal(pixels.view(torch.int32).cpu().numpy(), self.expected)
            self.assertEqual(labels.tolist(), [-8, 1.25])

    def test_invalid_lz4_and_extra_trailing_data_raise_before_returning_pixels(self):
        packed, offsets, labels = self.batch
        first_chunk_end = int(offsets[1])
        # The second row's first match has zero distance.
        corrupt = packed.clone()
        corrupt[first_chunk_end + 16:first_chunk_end + 19] = 0
        decoder = ChunkDecoder()
        with self.assertRaisesRegex(ValueError, "chunk"):
            decoder((corrupt, offsets, labels))
        trailing = torch.cat((packed, torch.tensor([0], dtype=torch.uint8)))
        with self.assertRaisesRegex(ValueError, "chunk"):
            decoder((trailing, offsets + torch.tensor([0, 0, 1], dtype=torch.int32), labels))
        # Malformed input does not poison later training on this CUDA device.
        self.assertTrue(torch.equal(decoder(self.batch)[0].view(torch.int32).cpu(),
                                    torch.from_numpy(self.expected)))

    def test_bad_bounds_are_rejected_before_any_device_pointer_access(self):
        packed, offsets, labels = self.batch
        decoder = ChunkDecoder()
        for values in ([0, -1, len(packed)], [0, 16, len(packed) + 1], [0]):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "bounds"):
                decoder((packed, torch.tensor(values, dtype=offsets.dtype), labels))

    def test_127_partial_block_and_unshuffled_tail_are_bit_exact(self):
        import hdf5plugin

        shape = (5, 127, 127)
        bits = np.random.default_rng(9).integers(2**32, size=(2, *shape), dtype=np.uint32)
        bits[1].reshape(-1)[-5:] = [0, 0x80000000, 0x7fc00025, 0x12345678, 0xffffffff]
        del self.file["image"]
        self.file.create_dataset("image", data=bits.view(np.float32), chunks=(1, *shape),
                                 **hdf5plugin.Bitshuffle(nelems=2048, cname="lz4"))
        batch = next(raw_batches(self.file, np.array([1, 0]), 2))
        decoder = ChunkDecoder(image_shape=shape)
        pixels, labels = decoder(batch)
        np.testing.assert_array_equal(pixels.view(torch.int32).cpu().numpy(), bits[[1, 0]].view("i4"))
        self.assertEqual(labels.tolist(), [-8, 1.25])
        data, bounds, labels = batch
        bounds[-1] -= 1
        with self.assertRaisesRegex(ValueError, "chunk"):
            decoder((data[:-1], bounds, labels))
