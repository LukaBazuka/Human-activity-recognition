"""Load the UCI HAR sensor windows and split them by person."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

DATA_DIR = Path("data/UCI HAR Dataset")

# One channel per file. Every row in a file is one window of 128 readings (2.56 s at 50 Hz).
SIGNALS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]
ACTIVITIES = ["walking", "walking upstairs", "walking downstairs", "sitting", "standing", "laying"]
WINDOW = 128

# People in the official training set who are kept aside for validation.
VALIDATION_PEOPLE = [5, 14, 22, 29]


def load_part(part, data_dir=DATA_DIR):
    """Return windows (N, 9, 128), labels 0-5 and the person behind each window."""
    folder = Path(data_dir) / part
    if not folder.exists():
        raise FileNotFoundError(f"{folder} not found. Run: python download_data.py")
    channels = [
        np.loadtxt(folder / "Inertial Signals" / f"{name}_{part}.txt", dtype=np.float32)
        for name in SIGNALS
    ]
    x = np.stack(channels, axis=1)
    y = np.loadtxt(folder / f"y_{part}.txt", dtype=np.int64) - 1  # files use 1-6
    people = np.loadtxt(folder / f"subject_{part}.txt", dtype=np.int64)
    return x, y, people


def split_by_person(x, y, people, validation_people=VALIDATION_PEOPLE):
    """Put all windows of one person on the same side of the split.

    Neighbouring windows overlap by 50%, so a random split would place almost
    identical data in both parts and make the validation score too good.
    """
    is_val = np.isin(people, validation_people)
    return (x[~is_val], y[~is_val]), (x[is_val], y[is_val])


def channel_stats(x):
    """Mean and standard deviation per channel. Call it on training data only."""
    return x.mean(axis=(0, 2), keepdims=True), x.std(axis=(0, 2), keepdims=True)


def to_dataset(x, y, mean, std):
    return TensorDataset(
        torch.from_numpy((x - mean) / std).float(),
        torch.from_numpy(np.asarray(y, dtype=np.int64)).long(),
    )
