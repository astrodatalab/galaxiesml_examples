
from __future__ import absolute_import

import os
from contextlib import ExitStack
from threading import Lock
from typing import Optional

import h5py as h5
from tensorflow.keras.utils import Sequence
from tensorflow.keras.utils import to_categorical

import numpy as np

if __package__:
    from .hdf5_fields import open_field, select_fields
else:  # train_cnn_v3.py can also run as a standalone script.
    from hdf5_fields import open_field, select_fields

available_modes = {"train", "test"}
available_labels_encoding = {"hot", "smooth", False}
_AUX_CACHE_BYTES = 64 * 1024 * 1024

class HDF5DataGenerator(Sequence):
    """Just a simple custom Keras HDF5 ImageDataGenerator.
    
    Custom Keras ImageDataGenerator that generates
    batches of tensor images from HDF5 files with (optional) real-time
    data augmentation.
     
    Arguments
    ---------
    src : str
        Path of the hdf5 source file.
    image_key : str
        Key of the h5 file image tensors dataset.
        Default is "images".
    y_key : str
        Key of the h5 file labels dataset.
        Default is "labels".
    numerical_keys: List[str]
    classes_key : str
        Key of the h5 file dataset containing
        the raw classes.
        Default is None.
    batch_size : int
        Size of each batch, must be a power of two.
        (16, 32, 64, 128, 256, ...)
        Default is 32.
    shuffle : bool
        Shuffle images at the end of each epoch.
        Default is True.
    scaler : bool
        When enabled, convert images to float32 and divide by 255.
        Default is True.
    num_classes : None or int
        Specifies the total number of classes
        for labels encoding.
        Default is None.
    labels_encoding : "hot", "smooth" or False
        "hot" mode means classic one hot encoding.
        "smooth" mode means smooth hot encoding.
        Default is "hot".
    smooth_factor : int or float
        smooth factor used by smooth
        labels encoding.
        Default is 0.1.
    augmenter : callable or False
        A transform such as albumentations Compose. Called with image=sample
        for each training image and returns a mapping with an "image" entry.
        Default is False.
    mode : str "train" or "test"
        Model generator type. "train" is used for
        fit_generator() and evaluate_generator.
        "test" is used for predict_generator().
        Default is "train".
        
    Notes
    -----
    Turn off scaler (scaler=False) if using the
    ToFloat(max_value=255) transformation from
    albumentations.
        
    Examples
    --------
    Example of usage:
    ```python
    my_augmenter = Compose([
        HorizontalFlip(p=0.5),
        RandomContrast(limit=0.2, p=0.5),
        RandomGamma(gamma_limit=(80, 120), p=0.5),
        RandomBrightness(limit=0.2, p=0.5),
        Resize(227, 227, cv2.INTER_AREA)
    ])

    # Create the generator.
    train_gen = HDF5ImageGenerator(
        'path/to/my/file.h5',
         augmenter=my_augmenter)
    ```
    """
    @classmethod
    def from_fields(cls, src, *, input_key="image", target_key="specz_redshift", **options):
        """Read numeric inputs and targets without image scaling or class encoding."""
        defaults = dict(shuffle=False, scaler=False, labels_encoding=False)
        return cls(src, image_key=input_key, y_key=target_key, validate_fields=True, **(defaults | options))

    def __init__(
        self,
        src,
        image_key="images",
        y_key="labels",
        numerical_keys=None,
        classes_key=None,
        batch_size=32,
        shuffle=True,
        scaler=True,
        num_classes=None,
        labels_encoding="hot",
        smooth_factor=0.1,
        augmenter=False,
        mode="train",
        *,
        validate_fields=False,
    ):

        if mode not in available_modes:
            raise ValueError('`mode` should be `train` '
                             '(fit_generator() and evaluate_generator()) or '
                             '`test` (predict_generator(). '
                             'Received: %s' % mode)
        self.mode = mode

        if labels_encoding not in available_labels_encoding:
            raise ValueError('`labels_encoding` should be `hot` '
                             '(classic binary matrix) or '
                             '`smooth` (smooth encoding) or '
                             'False (no labels encoding). '
                             'Received: %s' % labels_encoding)
        self.labels_encoding = labels_encoding

        if (self.labels_encoding == "smooth") and not (0 < smooth_factor <= 1):
            raise ValueError('`smooth` labels encoding '
                             'must use a `smooth_factor` '
                             '< 0 smooth_factor <= 1')

        if augmenter and not callable(augmenter):
            raise ValueError("`augmenter` must be callable or False")
        self.augmenter = augmenter

        self.src: str = src
        self.image_key: str = image_key
        self.y_key: str = y_key
        self.numerical_keys = numerical_keys
        self.classes_key: str = classes_key
        self.batch_size: int = batch_size
        self.shuffle: bool = shuffle
        self.scaler: bool = scaler
        self.num_classes: int = num_classes
        self.smooth_factor: float = smooth_factor

        with h5.File(self.src, "r") as file:
            keys = [image_key] + ([] if numerical_keys is None else list(numerical_keys))
            if mode == "train":
                keys.append(y_key)
            self._row_maps = select_fields(file, *keys, validate=validate_fields)
            if image_key in self._row_maps:
                self._num_items = len(self._row_maps[image_key])
            else:
                self._num_items = len(file[image_key])
        self._indices = np.arange(self._num_items)
        self._reset_reader()

    def __repr__(self):
        """Representation of the class."""
        return f"{self.__class__.__name__}({self.__dict__!r})"

    def _reset_reader(self):
        self._file = None
        self._files = ExitStack()
        self._datasets = {}
        self._cache_remaining = _AUX_CACHE_BYTES
        self._lock = Lock()
        self._pid = os.getpid()

    def __getstate__(self):
        state = self.__dict__.copy()
        for key in ("_file", "_files", "_datasets", "_cache_remaining", "_lock", "_pid"):
            del state[key]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._reset_reader()

    def _reader_lock(self):
        # Forked workers must replace both the inherited handles and the lock.
        if self._pid != os.getpid():
            self._reset_reader()
        return self._lock

    def close(self):
        """Release this process's handles and cache. The next batch reopens them."""
        with self._reader_lock():
            self._datasets.clear()
            self._cache_remaining = _AUX_CACHE_BYTES
            self._files.close()
            self._file = None

    def _read_dataset(self, key, selection):
        """Read under the process-local lock, retaining scalar columns that fit."""
        if key not in self._datasets:
            if self._file is None:
                self._file = self._files.enter_context(h5.File(self.src, "r"))
            dataset = open_field(self._file, key, self._files)
            if (key != self.image_key and dataset.ndim in (1, 2)
                    and dataset.shape[1:] in ((), (1,))
                    and dataset.dtype.kind in "biufc"
                    and dataset.nbytes <= self._cache_remaining):
                dataset = dataset[:]
                self._cache_remaining -= dataset.nbytes
            self._datasets[key] = dataset
        dataset = self._datasets[key]
        if key in self._row_maps:
            # h5py needs strictly increasing row numbers in the external file.
            rows, restore = np.unique(self._row_maps[key][selection], return_inverse=True)
            return dataset[rows][restore]
        values = dataset[selection]
        if isinstance(selection, slice):
            # Slicing silently truncates at EOF, unlike indexed reads.
            if selection.stop is not None and len(values) != selection.stop - selection.start:
                raise IndexError(f"Dataset {key!r} has too few rows for the batch")
            # Callers may modify their batch without changing the cached column.
            if isinstance(dataset, np.ndarray):
                return values.copy()
        return values
    
    @property
    def num_items(self) -> int:
        """Grab the total number of examples
         from the dataset.
         
        Returns
        -------
        int
            The total number of examples.
        """
        return self._num_items
    
    @property 
    def classes(self) -> list:
        """Grab "human" classes from the dataset.
        
        Returns
        -------
        list
            A list of the raw classes.
        """
        if self.classes_key is None:
            raise ValueError('Canceled. parameter `classes_key` '
                             'is set to None.')
        
        with self._reader_lock():
            return self._read_dataset(self.classes_key, slice(None))

    def __len__(self):
        """Denotes the number of batches per epoch.
         
        Returns
        -------
        int
            The number of batches per epochs.
        """
        return int(np.ceil(self.num_items / float(self.batch_size)))

    @staticmethod
    def apply_labels_smoothing(batch_y: np.ndarray,
                               factor: float) -> np.ndarray:
        """Applies labels smoothing to the original
         labels binary matrix.
         
        Arguments
        ---------
        batch_y : np.ndarray
            Current batch integer labels.
        factor : float
            Smoothing factor.
        
        Returns
        -------
        np.ndarray
            A binary class matrix.
        """
        batch_y *= 1 - factor
        batch_y += factor / batch_y.shape[1]

        return batch_y

    def apply_labels_encoding(
            self,
            batch_y: np.ndarray,
            smooth_factor: Optional[float] = None) -> np.ndarray:
        """Converts a class vector (integers) to binary class matrix.
         See Keras to_categorical utils function.
         
        Arguments
        ---------
        batch_y : np.ndarray
            Current batch integer labels.
        smooth_factor : (optional) Float
            Smooth factor.
            Defaults to None.
        
        Returns
        -------
        np.ndarray
            A binary class matrix.
        """
        batch_y = to_categorical(batch_y, num_classes=self.num_classes)

        if smooth_factor is not None:
            batch_y = self.apply_labels_smoothing(batch_y,
                                                  factor=smooth_factor)

        return batch_y

    @staticmethod
    def apply_normalization(batch_images: np.ndarray, *, copy: bool = True) -> np.ndarray:
        """Normalize the pixel intensities. 
        
        Normalize the pixel intensities to the range [0, 1].
         
        Arguments
        ---------
        batch_images : np.ndarray
            Batch of image tensors to be normalized.
        copy : bool
            Set to False for a privately owned batch to reuse its float32 buffer.
        
        Returns
        -------
        np.ndarray
            A batch of normalized image tensors.
        """
        batch_images = batch_images.astype("float32", copy=copy)
        batch_images /= 255.0
        return batch_images

    _default_normalization = apply_normalization

    def __getitem__(
            self,
            index: int):
        """Generates a batch of data for the given index.
        
        Arguments
        ---------
        index : int
            The index for the current batch.
            
        Returns
        -------
        tuple of ndarrays or ndarray
            A tuple containing a batch of image tensors,
            or a tuple of image and numerical data tensors,
            and their associated labels (train) or
            a tuple of image tensors, or a tuple of
            image and numerical data tensors (predict).
        """
        start = index * self.batch_size
        indices = np.sort(self._indices[start:start + self.batch_size])
        # The sampler is a permutation, so a sorted batch spanning its own
        # length consists entirely of consecutive rows.
        selection = indices
        if indices.size and indices[-1] - indices[0] + 1 == indices.size:
            selection = slice(indices[0], indices[-1] + 1)

        with self._reader_lock():
            images = self._read_dataset(self.image_key, selection)
            if self.mode == "train":
                labels = self._read_dataset(self.y_key, selection)
            if self.numerical_keys is not None:
                columns = [self._read_dataset(key, selection) for key in self.numerical_keys]

        if self.mode == "train" and callable(self.augmenter):
            images = np.stack([self.augmenter(image=x)["image"] for x in images], axis=0)
        if self.scaler:
            normalize = self.apply_normalization
            if normalize is self._default_normalization:
                images = normalize(images, copy=False)
            else:
                images = normalize(images)

        inputs = images
        if self.numerical_keys is not None:
            inputs = (images, np.stack(columns, axis=-1))
        if self.mode == "test":
            return (inputs,) if self.numerical_keys is not None else inputs
        if self.labels_encoding:
            factor = self.smooth_factor if self.labels_encoding == "smooth" else None
            labels = self.apply_labels_encoding(labels, smooth_factor=factor)
        return inputs, labels

    def __shuffle_indices(self):
        """If the shuffle parameter is set to True,
         dataset will be shuffled (in-place).
         (not available in test 'mode').
        """
        if (self.mode == "train") and self.shuffle:
            np.random.shuffle(self._indices)

    def on_epoch_end(self):
        """Triggered once at the very beginning as well as 
         at the end of each epoch.
        """
        self.__shuffle_indices()
