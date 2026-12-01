import torch
import h5py
import numpy as np
from torch.utils.data import Dataset, DataLoader
from typing import Tuple
import json
from typing import Literal
import torch.nn as nn

DatasetName = Literal["GalaxiesML", "TransferZ", "Combo"]

class PhotometryDataset(Dataset):
    """
    Dataset for loading 5-band magnitude features from HDF5 file.

    Loads: g_cmodel_mag, r_cmodel_mag, i_cmodel_mag, z_cmodel_mag, y_cmodel_mag as input features (no normalization).

    Loads the feature and target columns into memory once for indexed access.

    Args:
        hdf5_path: Path to the HDF5 file
        feature_keys: List of 5 keys for magnitude columns [g, r, i, z, y]
        target_key: Key for the target/redshift column
    """
    def __init__(
        self,
        hdf5_path: str,
        feature_keys: list = ['g_cmodel_mag', 'r_cmodel_mag', 'i_cmodel_mag', 'z_cmodel_mag', 'y_cmodel_mag'],
        target_key: str = 'specz_redshift'
    ):
        self.hdf5_path = hdf5_path
        self.feature_keys = feature_keys
        self.target_key = target_key

        # Load entire dataset into memory for fast access
        # This eliminates the I/O bottleneck of opening/closing file millions of times
        print(f"Loading dataset from {hdf5_path} into memory...")
        with h5py.File(hdf5_path, 'r') as f:
            # Verify all keys exist
            for key in feature_keys:
                if key not in f.keys():
                    raise KeyError(f"Key '{key}' not found in HDF5 file. Available keys: {list(f.keys())}")
            if target_key not in f.keys():
                raise KeyError(f"Target key '{target_key}' not found in HDF5 file. Available keys: {list(f.keys())}")

            # Get dataset length
            self.length = len(f[feature_keys[0]])

            # Verify all features have same length
            for key in feature_keys:
                if len(f[key]) != self.length:
                    raise ValueError(f"Key '{key}' has length {len(f[key])}, expected {self.length}")

            # Load all features into memory as a single tensor (shape: [N, 5])
            # Transpose to get [N, 5] instead of [5, N]
            features_array = np.array([f[key][:] for key in feature_keys], dtype=np.float32).T
            self.features = torch.from_numpy(features_array)

            # Load all targets into memory
            targets_array = np.array(f[target_key][:], dtype=np.float32)
            self.targets = torch.from_numpy(targets_array)

            # Ensure targets are 1D (squeeze any extra dimensions)
            if self.targets.dim() > 1:
                self.targets = self.targets.squeeze()

        print(f"Loaded {self.length} samples into memory.")

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            features: Tensor of shape (5,) with [g, r, i, z, y] magnitudes
            target: Tensor scalar with redshift value
        """
        # Fast access - just return pre-loaded tensors
        return self.features[idx], self.targets[idx]


def calculate_loss(z_spec, z_photo):
    """
    HSC METRIC. Returns a tensor. Loss is accuracy metric defined by HSC, meant
    to capture the effects of bias, scatter, and outlier all in one.
    z_photo: tensor
        Photometric or predicted redshifts.
    z_spec: tensor
        Spectroscopic or actual redshifts.
    """
    dz = (z_photo - z_spec)/(1 + z_spec)  # Difference between predicted and actual redshift scaled by 1 + ground truth redshift
    gamma = 0.15
    denominator = 1.0 + torch.square(dz / gamma)  # Equivalent to K.square
    L = 1 - 1.0 / denominator  # Equivalent to the custom loss formula
    return torch.mean(L)  # Return the mean loss over the batch


def load_train_val_data(
    dataset_name: DatasetName = "GalaxiesML",
    dataset_paths_file: str = "../dataset_paths.json",
    feature_keys: list = ["g_cmodel_mag", "r_cmodel_mag", "i_cmodel_mag", "z_cmodel_mag", "y_cmodel_mag"],
    target_key: str = "specz_redshift",
) -> Tuple[PhotometryDataset, PhotometryDataset]:
    """
    Load training and validation datasets from JSON config file.

    Args:
        dataset_name: Name of dataset ("GalaxiesML", "TransferZ", or "Combo") default: "GalaxiesML"
        dataset_paths_file: Path to JSON file with dataset paths (default: "../dataset_paths.json")
        feature_keys: List of feature keys (default: ["g_cmodel_mag", "r_cmodel_mag", "i_cmodel_mag", "z_cmodel_mag", "y_cmodel_mag"])
        target_key: Key for target/redshift column (default: "specz_redshift")

    Returns:
        Tuple of (train_dataset, val_dataset)
    Raises:
        AssertionError: If dataset_name is not in dataset_paths
        KeyError: If feature_keys or target_key are not in the dataset
    """
    # Load paths from JSON
    with open(dataset_paths_file, 'r') as f:
        dataset_paths = json.load(f)

    assert dataset_name in dataset_paths, f"Invalid dataset: {dataset_name}"

    train_path = dataset_paths[dataset_name]["Train"]
    val_path = dataset_paths[dataset_name]["Validation"]

    # Create datasets
    train_dataset = PhotometryDataset(train_path, feature_keys=feature_keys, target_key=target_key)
    val_dataset = PhotometryDataset(val_path, feature_keys=feature_keys, target_key=target_key)

    return train_dataset, val_dataset


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Train the model for a single epoch using DataLoader."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch_x, batch_y in train_loader:
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)

        optimizer.zero_grad()
        preds = model(batch_x).squeeze(-1)  # Squeeze from (batch_size, 1) to (batch_size,)

        loss = calculate_loss(batch_y, preds)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches if num_batches > 0 else 0.0


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> float:
    """Evaluate the model on the validation set using DataLoader."""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)

            preds = model(batch_x).squeeze(-1)  # Squeeze from (batch_size, 1) to (batch_size,)

            loss = calculate_loss(batch_y, preds)
            total_loss += loss.item()
            num_batches += 1

    return total_loss / num_batches if num_batches > 0 else 0.0
