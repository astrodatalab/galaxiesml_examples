"""Select HDF5 arrays by name or match a separate catalog by object ID."""

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import h5py
import numpy as np


def inspect_fields(path):
    """Return {dataset_path: (shape, dtype)} without reading dataset contents."""
    fields = {}

    def describe(name, obj):
        if isinstance(obj, h5py.Dataset):
            fields[name] = (obj.shape, str(obj.dtype))

    with h5py.File(path, "r") as file:
        file.visititems(describe)
    return fields


@dataclass(frozen=True)
class JoinedField:
    """A field in another HDF5 file, matched to the primary file by ID."""

    path: Union[str, Path]
    key: str
    id_key: str = "object_id"
    source_id_key: str = "object_id"


def _dataset(file, key, *, numeric=True):
    data = file.get(key)
    if not isinstance(data, h5py.Dataset) or not data.shape:
        raise ValueError(f"Expected a dataset with a row axis at {key!r} in {file.filename}")
    if numeric and data.dtype.kind not in "biuf":
        raise ValueError(f"Expected a fixed-size numeric field at {key!r} in {file.filename}")
    return data


def _ids(file, key):
    data = _dataset(file, key, numeric=False)
    if data.shape[1:] not in ((), (1,)) or (
            data.dtype.kind not in "iu" and h5py.check_string_dtype(data.dtype) is None):
        raise ValueError(f"{key!r} must contain one integer or string ID per row")
    return data[:].reshape(-1)


def _match_rows(source, field):
    primary = _ids(source, field.source_id_key)
    if np.unique(primary).size != primary.size:
        raise ValueError(f"Found duplicate IDs in {source.filename} at {field.source_id_key!r}")
    with h5py.File(field.path, "r") as other:
        ids = _ids(other, field.id_key)
        if len(_dataset(other, field.key)) != len(ids):
            raise ValueError(f"Row length mismatch between {field.key!r} and {field.id_key!r}")
    if (primary.dtype.kind in "iu") != (ids.dtype.kind in "iu"):
        raise ValueError("Object IDs must be integers in both files or strings in both files")
    unique, rows = np.unique(ids, return_index=True)
    if len(unique) != len(ids):
        raise ValueError(f"Found duplicate IDs in {field.path} at {field.id_key!r}")
    # NumPy promotes mixed int64 and uint64 to float64, which can merge distinct galaxy IDs.
    if np.result_type(primary, unique).kind == "f":
        unique = unique.astype(object)
    positions = np.searchsorted(unique, primary)
    if np.any(positions == len(unique)) or not np.array_equal(unique[positions], primary):
        raise ValueError(f"{field.path} is missing a match for one or more IDs in {source.filename}")
    return rows[positions]


def select_fields(source, *keys, validate=False):
    """Validate custom fields and map each external field into primary row order."""
    if not validate and not any(isinstance(key, JoinedField) for key in keys):
        return {}
    maps = {}
    lengths = {}
    for key in keys:
        if isinstance(key, JoinedField):
            maps[key] = _match_rows(source, key)
            lengths[key] = len(maps[key])
        else:
            lengths[key] = len(_dataset(source, key))
    if len(set(lengths.values())) > 1:
        raise ValueError(f"Row length mismatch for selected fields: {lengths}")
    return maps


def open_field(source, key, files):
    """Open a selected column for the lifetime of a worker's ExitStack."""
    if isinstance(key, JoinedField):
        return files.enter_context(h5py.File(key.path, "r"))[key.key]
    return source[key]
