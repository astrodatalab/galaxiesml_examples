from itertools import chain, islice, repeat
from numbers import Integral

from torch.utils.data import DataLoader, IterableDataset, Subset


class _HDDWindowBatches(IterableDataset):
    def __init__(self, loader):
        self.loader = loader

    def __iter__(self):
        batches = iter(self.loader.batch_sampler)
        width = min(self.loader.hdd_window_batches, len(self.loader))
        # Deliver the first batch immediately, then finish its window before starting the next.
        for count in chain((1, width - 1), repeat(width)):
            window = list(islice(batches, count))
            if not window:
                return
            indices = list(chain.from_iterable(window))
            # Both the reader and Subset return samples in the requested order.
            samples = self.loader.dataset.__getitems__(indices)
            samples.reverse()
            for batch in window:
                yield [samples.pop() for _ in batch]


class _SizedBatchIterator:
    """Keep the ordinary map-style loader's batch count on the streaming iterator."""

    def __init__(self, batches, count):
        self.batches = iter(batches)
        self.count = count

    def __len__(self):
        return self.count

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.batches)


class HDDWindowDataLoader(DataLoader):
    """Read groups of shuffled training batches with a single HDF5 reader."""

    def __init__(self, dataset, *, hdd_window_batches, hdd_window_mib=160, **kwargs):
        if isinstance(hdd_window_mib, bool) or not isinstance(hdd_window_mib, Integral) or hdd_window_mib < 1:
            raise ValueError("hdd_window_mib must be a positive integer")
        super().__init__(dataset, **kwargs)
        while isinstance(dataset, Subset):
            dataset = dataset.dataset
        row_bytes = getattr(dataset, "image_row_bytes", None)
        # Custom augmentation can change image shape and share RNG state with training.
        if row_bytes is None or self.batch_size is None or getattr(dataset, "augmenter", False):
            self.hdd_window_batches = 1
        else:
            batch_bytes = max(1, row_bytes * self.batch_size)
            fitting_batches = int(hdd_window_mib) * 1024**2 // batch_bytes
            self.hdd_window_batches = min(hdd_window_batches, max(1, fitting_batches))

    def __iter__(self):
        if self.hdd_window_batches == 1:
            return super().__iter__()
        # Each item here is one uncollated training batch. PyTorch stacks and pins just
        # that batch, and draws its usual iterator seed before the sampler is advanced.
        batches = DataLoader(_HDDWindowBatches(self), batch_size=None, num_workers=0,
                             collate_fn=self.collate_fn, pin_memory=self.pin_memory,
                             generator=self.generator)
        return _SizedBatchIterator(batches, len(self))
