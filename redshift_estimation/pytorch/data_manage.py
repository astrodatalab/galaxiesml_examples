import os
import threading
import weakref
from contextlib import ExitStack
from math import prod

import h5py
import torch
from torch.utils.data import Dataset
import numpy as np
from typing import Optional, Tuple, Union

from ..hdf5_fields import JoinedField, open_field, select_fields


_LABEL_CACHE_BYTES = 8 * 1024 * 1024
_open_readers = weakref.WeakValueDictionary()
_reader_lock = threading.RLock()


def _close_before_fork():
    # Wait for any active reads and prevent another thread reopening a file before fork.
    _reader_lock.acquire()
    for reader in list(_open_readers.values()):
        HDF5ImageGenerator.close(reader)


def _after_fork_parent():
    _reader_lock.release()


def _after_fork_child():
    global _reader_lock
    _reader_lock = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_close_before_fork, after_in_parent=_after_fork_parent,
                        after_in_child=_after_fork_child)


def _read_rows(source, rows, order):
    """Read adjacent file rows together, restoring sampler order and duplicate rows."""
    result = [None] * len(rows)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and rows[order[stop]] == rows[order[stop - 1]] + 1:
            stop += 1
        first = rows[order[start]]
        if stop == start + 1:
            result[order[start]] = source[first]
        else:
            block = source[first:first + stop - start]
            for position, row in zip(order[start:stop], block):
                result[position] = row
        start = stop
    return result


class HDF5ImageGenerator(Dataset):
    """Custom HDF5 ImageDataGenerator for PyTorch.

    Generates individual samples of tensor images from HDF5 files with (optional) real-time
    data augmentation.

    Arguments
    ---------
    src : str
        Path of the HDF5 source file.
    X_key : str
        Key of the HDF5 file image tensors dataset.
        Default is "images".
    y_key : str
        Key of the HDF5 file labels dataset.
        Default is "labels".
    classes_key : str
        Key of the HDF5 file dataset containing
        the raw classes.
        Default is None.
    shuffle : bool
        Shuffle images at the end of each epoch.
        Default is True.
    scaler : "std", "norm" or False
        "std" mode means standardization to range [-1, 1]
        with 0 mean and unit variance.
        "norm" mode means normalization to range [0, 1].
        Default is "std".
    y_scaler : "minmax", "std", or False
        Apply scaling to labels. Currently supports "minmax" or "std".
        Default is False.
    y_range : tuple
        Needed when setting y_scaler to "minmax".
        Standardization to the provided range.
        Default is (0, 1).
    num_classes : None or int
        Specifies the total number of classes
        for labels encoding.
        Default is None.
    labels_encoding : "hot", "smooth" or False
        "hot" mode means classic one-hot encoding.
        "smooth" mode means smooth hot encoding.
        Default is "hot".
    smooth_factor : int or float
        Smooth factor used by smooth
        labels encoding.
        Default is 0.1.
    augmenter : albumentations.Compose or False
        An albumentations transformations pipeline
        to apply to each sample.
        Default is False.
    mode : str
        "train", "validation", or "test".
        Default is "train".

    Notes
    -----
    Turn off scaler (scaler=False) if using the
    ToFloat(max_value=255) transformation from
    albumentations.
    """

    @classmethod
    def from_fields(cls, src, *, input_key="image", target_key="specz_redshift", **options):
        """Stream numeric inputs and targets in source order, with no image or class transforms."""
        defaults = dict(shuffle=False, scaler=False, labels_encoding=False)
        return cls(src, X_key=input_key, y_key=target_key, validate_fields=True, **(defaults | options))

    def __init__(
        self,
        src: str,
        X_key: Union[str, JoinedField] = "images",
        y_key: Union[str, JoinedField] = "labels",
        classes_key: Optional[str] = None,
        shuffle: bool = True,
        scaler: Union[str, bool] = "std",
        y_scaler: Union[str, bool] = False,
        y_range: Tuple[float, float] = (0, 1),
        num_classes: Optional[int] = None,
        labels_encoding: Union[str, bool] = "hot",
        smooth_factor: float = 0.1,
        augmenter: Union[bool, object] = False,
        mode: str = "train",
        *,
        validate_fields=False,
    ):
        # Define available modes
        available_modes = ['train', 'validation', 'test']
        if mode not in available_modes:
            raise ValueError(f'mode should be one of {available_modes}. Received: {mode}')
        self.mode = mode

        available_labels_encoding = ['hot', 'smooth', False]
        if labels_encoding not in available_labels_encoding:
            raise ValueError(f'labels_encoding should be one of {available_labels_encoding}. '
                             f'Received: {labels_encoding}')
        self.labels_encoding = labels_encoding

        if (self.labels_encoding == "smooth") and not (0 < smooth_factor <= 1):
            raise ValueError('Smooth labels encoding must use a smooth_factor '
                             'in the range (0, 1].')

        # Validate augmenter
        # Uncomment and adjust if using albumentations
        # if augmenter and not isinstance(augmenter, Compose):
        #     raise ValueError('augmenter argument must be an instance of albumentations '
        #                      'Compose class. Received type: %s' % type(augmenter))
        self.augmenter = augmenter

        self.src = src
        self.validate_fields = validate_fields
        self.X_key = X_key
        self.y_key = y_key
        self.classes_key = classes_key
        self.shuffle = shuffle if self.mode == 'train' else False
        self.scaler = scaler
        self.num_classes = num_classes
        self.smooth_factor = smooth_factor

        # Handle label scaling
        self.y_scaler = y_scaler
        if self.y_scaler == "minmax":
            from sklearn.preprocessing import MinMaxScaler

            self.y_range = y_range
            self.label_scaler = MinMaxScaler(feature_range=y_range)
        elif self.y_scaler == "std":
            from sklearn.preprocessing import StandardScaler

            self.label_scaler = StandardScaler()
        else:
            self.label_scaler = None

        self._file = None
        self._files = None
        self._images = None
        self._labels = None
        self._pid = None
        self._cached_labels = None
        with _reader_lock, h5py.File(self.src, "r") as file, ExitStack() as files:
            self._row_maps = select_fields(file, X_key, y_key, validate=validate_fields)
            images = open_field(file, X_key, files)
            self.dataset_length = len(self._row_maps[X_key]) if X_key in self._row_maps else len(images)
            # Lookahead stages complete images and prepares float32 training tensors.
            self.image_row_bytes = None
            if not images.dtype.hasobject:
                itemsize = max(images.dtype.itemsize, np.dtype(np.float32).itemsize)
                self.image_row_bytes = prod(images.shape[1:]) * itemsize
            labels = open_field(file, y_key, files) if y_key in self._row_maps else file.get(y_key)
            if isinstance(labels, h5py.Dataset) and labels.shape[1:] not in ((), (1,)):
                if self.labels_encoding or self.y_scaler:
                    raise ValueError("Label encoding and scaling require scalar targets")
                if self.image_row_bytes is not None:
                    self.image_row_bytes += prod(labels.shape[1:]) * max(4, labels.dtype.itemsize)
            if (isinstance(labels, h5py.Dataset) and labels.shape and
                    y_key not in self._row_maps and labels.dtype.kind in "biufc"
                    and labels.nbytes <= _LABEL_CACHE_BYTES):
                self._cached_labels = labels[:]

        # Initialize indices
        self._indices = np.arange(self.dataset_length)
        if self.shuffle:
            np.random.shuffle(self._indices)

        # Fit label scaler if needed
        self.fit_label_scaler()

    def __repr__(self):
        """Representation of the class."""
        return f"{self.__class__.__name__}({self.__dict__!r})"

    def __len__(self):
        return len(self._indices)

    def __getstate__(self):
        # Spawned workers receive the indices and label cache, and open their own handles.
        return dict(self.__dict__, _file=None, _files=None, _images=None, _labels=None, _pid=None)

    def warm_cache(self, indices=None, max_mib=None):
        """Warm this generator's physical image rows for the supplied logical indices."""
        from ..hdf5_cache import warm_image_cache

        rows = self._indices[np.asarray(indices)] if indices is not None and len(indices) else indices
        if self.X_key in self._row_maps:
            mapped = self._row_maps[self.X_key]
            if rows is not None:
                mapped = mapped[np.asarray(rows, dtype=np.intp)]
            return warm_image_cache(self.X_key.path, self.X_key.key, rows=mapped, max_mib=max_mib)
        return warm_image_cache(self.src, self.X_key, rows=rows, max_mib=max_mib)

    def close(self):
        """Release this reader's HDF5 handles. A subsequent fetch opens them again."""
        with _reader_lock:
            if self._files is not None:
                self._files.close()
            self._files = self._file = self._images = self._labels = self._pid = None
            _open_readers.pop(id(self), None)

    def _ensure_open(self):
        pid = os.getpid()
        if self._file is not None and self._pid == pid:
            return
        self.close()
        with ExitStack() as files:
            file = files.enter_context(h5py.File(self.src, "r"))
            images = open_field(file, self.X_key, files)
            labels = self._cached_labels
            if labels is None:
                labels = open_field(file, self.y_key, files)
            self._files = files.pop_all()
        self._file, self._images, self._labels, self._pid = file, images, labels, pid
        _open_readers[id(self)] = self

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generates one sample of data.

        Arguments
        ---------
        index : int
            Index of the sample to retrieve.

        Returns
        -------
        tuple of torch.Tensors
            A tuple containing the image and its associated label.
        """
        actual_index = self._indices[index]
        with _reader_lock:
            self._ensure_open()
            image = self._images[self._physical_rows(self.X_key, actual_index)]
            label = self._labels[self._physical_rows(self.y_key, actual_index)]
        if self._cached_labels is not None and isinstance(label, np.ndarray):
            label = label.copy()  # Returned tensors must not alias the label cache.
        return self._prepare_sample(image, label)

    def _physical_rows(self, key, rows):
        mapping = self._row_maps.get(key)
        return rows if mapping is None else mapping[rows]

    def __getitems__(self, indices):
        """Fetch a DataLoader batch, applying each transform in the sampler's order."""
        if type(self).__getitem__ is not HDF5ImageGenerator.__getitem__:
            return [self[index] for index in indices]
        if len(indices) == 0:
            return []
        rows = self._indices[np.asarray(indices)]
        image_rows = self._physical_rows(self.X_key, rows)
        order = np.argsort(image_rows, kind="stable")
        with _reader_lock:
            self._ensure_open()
            images = _read_rows(self._images, image_rows, order)
            if self._cached_labels is None:
                label_rows = self._physical_rows(self.y_key, rows)
                if label_rows is not image_rows:
                    order = np.argsort(label_rows, kind="stable")
                labels = _read_rows(self._labels, label_rows, order)
            else:
                labels = self._cached_labels[rows]
        return [self._prepare_sample(image, label) for image, label in zip(images, labels)]

    def _prepare_sample(self, image, label):
        # Keep (N, 1) scalar columns and legacy (N, 1, K) targets compatible.
        if isinstance(label, np.ndarray) and label.shape[:1] == (1,):
            label = label[0]

        # Apply data augmentation if in 'train' mode and augmenter is provided
        if self.mode == 'train' and self.augmenter:
            augmented = self.augmenter(image=image)
            image = augmented['image']

        # Apply normalization if required
        if self.scaler:
            image = self.apply_normalization(image)

        # Apply labels encoding
        if self.labels_encoding:
            label = self.apply_labels_encoding(label)

        # Apply y scaling
        if self.y_scaler:
            label = self.apply_label_scaling(label)

        # Convert image and label to PyTorch tensors
        image = torch.as_tensor(image, dtype=torch.float32)
        if image.dim() == 2 and (not self.validate_fields or self.X_key in ("image", "images")):
            image = image.unsqueeze(0)

        if isinstance(label, np.ndarray):
            label = torch.from_numpy(label).float()
        else:
            label = torch.tensor(label, dtype=torch.float32)

        return image, label

    def apply_labels_smoothing(self, label: np.ndarray, factor: float) -> np.ndarray:
        """Applies label smoothing to the original labels binary matrix.

        Arguments
        ---------
        label : np.ndarray
            Current label.
        factor : float
            Smooth factor.

        Returns
        -------
        np.ndarray
            A binary class matrix with smoothed labels.
        """
        if label.ndim == 1:
            # Binary labels: 0 or 1
            label = np.clip(label * (1 - factor) + 0.5 * factor, 0, 1)
        else:
            # Multiclass labels
            label = np.clip(label * (1 - factor) + factor / label.shape[0], 0, 1)
        return label

    def apply_labels_encoding(self, label: Union[int, float, np.ndarray]) -> np.ndarray:
        """Converts a label to binary class matrix if encoding is specified.

        Arguments
        ---------
        label : int or float or np.ndarray
            Current label.

        Returns
        -------
        np.ndarray
            Encoded label.
        """
        if self.num_classes is None:
            raise ValueError("num_classes must be specified for labels encoding.")

        if self.labels_encoding in ["hot", "smooth"]:
            # Convert to one-hot encoding
            label_encoded = np.eye(self.num_classes, dtype='uint8')[int(label)]
            label_encoded = label_encoded.astype(np.float32)
            if self.labels_encoding == "smooth":
                label_encoded = self.apply_labels_smoothing(label_encoded, self.smooth_factor)
            return label_encoded
        else:
            # No encoding
            return label

    def apply_normalization(self, image: np.ndarray) -> np.ndarray:
        """Normalize the pixel intensities.

        Normalize the pixel intensities to the range [-1, 1].

        Arguments
        ---------
        image : np.ndarray
            Image tensor to be normalized.

        Returns
        -------
        np.ndarray
            Normalized image tensor.
        """
        # Ensure data is in float format to handle division properly
        image = image.astype("float32")

        # Calculate min and max values
        min_val = np.min(image)
        max_val = np.max(image)

        # Perform min-max normalization to [0, 1]
        if max_val - min_val == 0:
            image_normalized = image - min_val  # Avoid division by zero
        else:
            image_normalized = (image - min_val) / (max_val - min_val)

        # Scale from [0, 1] to [-1, 1]
        image_normalized = image_normalized * 2 - 1

        return image_normalized

    def apply_label_scaling(self, label: Union[int, float, np.ndarray]) -> float:
        """Applies scaling to the label if y_scaler is set.

        Arguments
        ---------
        label : int or float or np.ndarray
            Current label.

        Returns
        -------
        float
            Scaled label.
        """
        if not isinstance(label, (int, float, np.integer, np.floating, np.ndarray)):
            raise ValueError("Unsupported label type for scaling.")
        label_scaled = self.label_scaler.transform(np.asarray(label).reshape(-1, 1))
        return label_scaled.flatten()[0]

    def fit_label_scaler(self):
        """Fits the label scaler if y_scaling is enabled."""
        if self.y_scaler and self.label_scaler is not None:
            labels = self._cached_labels
            if labels is None:
                with _reader_lock, h5py.File(self.src, "r") as file, ExitStack() as files:
                    labels = np.array(open_field(file, self.y_key, files))
                    if self.y_key in self._row_maps:
                        labels = labels[self._row_maps[self.y_key]]
            self.label_scaler.fit(labels.reshape(-1, 1))

    def inverse_transform_labels(self, scaled_label: float) -> float:
        """
        Returns the inverse of the transformed label.

        Arguments
        ---------
        scaled_label: float
            The scaled label to be transformed back based on dataset fit.

        Returns
        -------
        float
            The unscaled label value.
        """
        if self.y_scaler and self.label_scaler is not None:
            scaled_label = np.array([[scaled_label]])
            return self.label_scaler.inverse_transform(scaled_label).flatten()[0]
        return scaled_label
