import os
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import h5py
import numpy as np

try:
    import hdf5plugin
    import torch
except ImportError as error:
    raise unittest.SkipTest("Packed loader tests require PyTorch and hdf5plugin") from error

from torch.utils.data import DataLoader, RandomSampler, Subset

from redshift_estimation.pytorch.data_manage import HDF5ImageGenerator


class PackedLoaderTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "source.h5"
        self.packed = self.path.with_name("packed.h5")
        self.values = np.arange(12, dtype=np.float32)
        with h5py.File(self.path, "w") as source:
            source["image"] = np.broadcast_to(self.values[:, None, None, None], (12, 5, 64, 64))
            source["z_truth"] = (self.values.astype("f8") + 0.375)[:, None]
        self.dataset = HDF5ImageGenerator(self.path, X_key="image", y_key="z_truth",
                                          shuffle=False, scaler=False, labels_encoding=False)
        self.dataset._indices = np.array([10, 2, 8, 6, 4, 1, 0, 11, 3, 5, 9, 7])
        self.addCleanup(self.dataset.close)

    def pack(self, rows=None):
        # Keep the raw packets as an oracle independent of the loader's offset arithmetic.
        all_rows = rows is None
        rows = list(range(12)) if all_rows else rows
        with h5py.File(self.packed, "w") as packed:
            packed.attrs["all_rows"] = all_rows
            if not all_rows:
                packed["source_rows"] = np.asarray(rows, dtype="<i8")
            images = packed.create_dataset("image", (len(rows), 5, 64, 64), dtype="<f4",
                                           chunks=(1, 5, 64, 64),
                                           **hdf5plugin.Bitshuffle(nelems=2048, cname="lz4"))
            self.pixel_by_packet = {}
            for index in reversed(range(len(rows))):
                images[index] = self.values[rows[index]]
                images.flush()
                _, packet = images.id.read_direct_chunk((index, 0, 0, 0))
                self.pixel_by_packet[packet] = self.values[rows[index]]

    def decode(self, batch):
        self.assertIs(threading.current_thread(), threading.main_thread())
        data, bounds, labels = batch
        self.assertEqual(data.dtype, torch.uint8)
        self.assertEqual(bounds.dtype, torch.int32)
        self.assertEqual(labels.dtype, torch.float32)
        self.assertEqual(labels.ndim, 1)
        self.assertEqual(labels.device.type, "cpu")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            self.assertTrue(data.is_pinned() and bounds.is_pinned())
        positions = bounds.tolist()
        self.assertEqual(positions[0], 0)
        self.assertEqual(positions[-1], len(data))
        payload = memoryview(data.numpy())
        pixels = [self.pixel_by_packet[bytes(payload[start:stop])]
                  for start, stop in zip(positions, positions[1:])]
        return torch.tensor(pixels, device=device), labels

    def loader(self, dataset, shuffle=False, batch_size=3):
        from redshift_estimation.pytorch.packed_loader import PackedCUDADataLoader

        return PackedCUDADataLoader(dataset, self.packed, self.decode,
                                    shuffle=shuffle, batch_size=batch_size)

    def test_shuffled_epochs_match_sampler_and_rng_through_partial_batches(self):
        self.pack()
        selected = Subset(self.dataset, [1, 3, 1, 2, 6, 5, 4])
        packed = self.loader(selected, shuffle=True)
        self.assertIs(packed.dataset, selected)
        self.assertIsInstance(packed.batch_sampler.sampler, RandomSampler)
        reference = DataLoader(selected, batch_size=3, shuffle=True)

        def trace(loader):
            torch.manual_seed(31)
            result = []
            for _ in range(2):
                iterator = iter(loader)
                result.append((len(loader), len(iterator), torch.rand(()).item()))
                for images, labels in iterator:
                    values = images if images.ndim == 1 else images[:, 0, 0, 0]
                    result.append((values.tolist(), labels.tolist(), torch.rand(()).item()))
            return result

        self.assertEqual(trace(packed), trace(reference))

    def test_compact_pack_matches_nested_subsets_and_duplicate_physical_rows(self):
        self.pack(rows=[1, 4, 8, 10])
        subset = Subset(Subset(self.dataset, [2, 4, 2, 5, 0]), [2, 0, 4, 1, 3])
        batches = list(self.loader(subset))
        self.assertEqual([pixels.tolist() for pixels, _ in batches], [[8, 8, 10], [4, 1]])
        self.assertEqual([labels.tolist() for _, labels in batches],
                         [[8.375, 8.375, 10.375], [4.375, 1.375]])

    def test_indexed_reader_uses_physical_packet_positions_and_preserves_repeated_rows(self):
        from redshift_estimation.pack_hdf5 import prepare_packed
        from redshift_estimation.pytorch import packed_loader

        self.pack(rows=[1, 4, 8, 10])
        self.packed = prepare_packed(self.path, rows=[1, 4, 8, 10])
        subset = Subset(self.dataset, [2, 2, 4, 0])
        with patch.object(packed_loader, "_hdf5_location", side_effect=AssertionError("per-row HDF5 lookup")):
            batches = list(self.loader(subset))
        self.assertEqual([pixels.tolist() for pixels, _ in batches], [[8, 8, 4], [10]])
        self.assertEqual([labels.tolist() for _, labels in batches], [[8.375, 8.375, 4.375], [10.375]])

    def test_trimmed_generator_permutation_reads_original_physical_labels(self):
        self.pack()
        self.dataset._indices = np.array([8, 10, 8, 3])
        batches = list(self.loader(self.dataset))
        self.assertEqual([pixels.tolist() for pixels, _ in batches], [[8, 10, 8], [3]])
        self.assertEqual([labels.tolist() for _, labels in batches],
                         [[8.375, 10.375, 8.375], [3.375]])

    def test_prefetch_stops_after_next_batch_and_closes_handles_on_early_exit(self):
        self.pack()
        self.dataset._cached_labels = None
        loader = self.loader(self.dataset, batch_size=2)
        labels_read = []
        second_batch = threading.Event()
        read = h5py.Dataset.__getitem__

        def record(dataset, selection):
            values = read(dataset, selection)
            if dataset.name == "/z_truth":
                labels_read.extend(np.asarray(values).reshape(-1).tolist())
                if len(labels_read) >= 4:
                    second_batch.set()
            if dataset.name == "/image":
                raise AssertionError("Images must come from raw packed chunks")
            return values

        with patch.object(h5py.Dataset, "__getitem__", record):
            iterator = iter(loader)
            pixels, labels = next(iterator)
            self.assertEqual(pixels.tolist(), [10, 2])
            self.assertEqual(labels.tolist(), [10.375, 2.375])
            self.assertTrue(second_batch.wait(5))
            iterator.close()
        self.assertCountEqual(labels_read, [10.375, 2.375, 8.375, 6.375])
        with h5py.File(self.path, "r+"), h5py.File(self.packed, "r+"):
            pass

    def test_missing_physical_row_is_reported(self):
        self.pack(rows=[4, 10])
        with self.assertRaisesRegex(ValueError, "row"):
            list(self.loader(Subset(self.dataset, [0, 1])))

    @unittest.skipUnless(hasattr(os, "pread"), "positioned reads require POSIX")
    def test_only_cold_scattered_reads_use_the_pool_and_keep_duplicate_rows(self):
        from concurrent.futures import ThreadPoolExecutor
        from redshift_estimation.pytorch import packed_loader

        self.pack()
        # Odd rows leave gaps between physical chunks even though the pack
        # contains contiguous runs. Include a duplicate in the sampler trace.
        rows = [11, 3, 1, 5, 9, 7, 3]
        with self.packed.open("rb", buffering=0) as stream, h5py.File(stream) as packed:
            images = packed["image"]
            expected = [images.id.read_direct_chunk((row, 0, 0, 0))[1] for row in rows]
            for blocks, expect_parallel in [([0, 0], False), ([0, 1], True)]:
                with self.subTest(cold=expect_parallel), ThreadPoolExecutor(4) as pool:
                    with patch.object(packed_loader, "_input_blocks", side_effect=blocks), \
                         patch.object(os, "pread", wraps=os.pread) as pread:
                        data, bounds = packed_loader._read_packets(images, stream, rows, read_pool=pool)
                    actual = [bytes(data.numpy()[lo:hi]) for lo, hi in zip(bounds[:-1], bounds[1:])]
                    self.assertEqual(actual, expected)
                    self.assertEqual(pread.called, expect_parallel)

    @unittest.skipUnless(hasattr(os, "pread"), "positioned reads require POSIX")
    def test_contiguous_packets_stay_serial_even_across_read_size_boundaries(self):
        from concurrent.futures import ThreadPoolExecutor
        from redshift_estimation.pytorch import packed_loader

        self.pack()
        with self.packed.open("rb", buffering=0) as stream, h5py.File(stream) as packed:
            images = packed["image"]
            rows = list(range(len(images)))
            expected = [images.id.read_direct_chunk((r, 0, 0, 0))[1] for r in rows]
            with ThreadPoolExecutor(4) as pool, patch.object(packed_loader, "_READ_BYTES", 1), \
                 patch.object(packed_loader, "_input_blocks", side_effect=AssertionError("dense read")):
                data, bounds = packed_loader._read_packets(images, stream, rows, read_pool=pool)
            self.assertEqual([bytes(data.numpy()[lo:hi]) for lo, hi in zip(bounds[:-1], bounds[1:])],
                             expected)

    def test_nonscalar_label_rows_are_rejected(self):
        self.pack()
        with h5py.File(self.path, "r+") as source:
            source["vectors"] = np.ones((12, 3), dtype=np.float32)
        dataset = HDF5ImageGenerator(self.path, X_key="image", y_key="vectors", shuffle=False,
                                     scaler=False, labels_encoding=False)
        self.addCleanup(dataset.close)
        with self.assertRaisesRegex(ValueError, "scalar"):
            next(iter(self.loader(dataset)))

    def test_empty_subsets_skip_both_file_reads_and_decoding(self):
        for shuffle in (False, True):
            loader = self.loader(Subset(self.dataset, []), shuffle=shuffle)
            self.assertEqual(len(loader), 0)
            self.assertEqual(list(loader), [])
