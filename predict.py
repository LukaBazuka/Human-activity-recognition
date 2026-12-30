"""Recognise the activity in a CSV file with sensor readings.

The file needs a header with the 9 channel names and at least 128 rows
(2.56 s at 50 Hz). Longer recordings are cut into windows of 128 rows.
"""
import argparse
import csv
import sys

import numpy as np
import torch

from har.data import ACTIVITIES, SIGNALS, WINDOW
from har.engine import load_model


def read_windows(path):
    """Read a CSV file and return an array (windows, 9, 128)."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        missing = [s for s in SIGNALS if s not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Missing columns: {', '.join(missing)}")
        try:
            rows = [[float(row[s]) for s in SIGNALS] for row in reader]
        except (TypeError, ValueError):
            raise ValueError("Every sensor value must be a number.") from None
    if not np.isfinite(rows).all():
        raise ValueError("Every sensor value must be a finite number.")
    if len(rows) < WINDOW:
        raise ValueError(f"The file has {len(rows)} rows, at least {WINDOW} are needed.")
    count = len(rows) // WINDOW
    data = np.array(rows[: count * WINDOW], dtype=np.float32)
    return data.reshape(count, WINDOW, len(SIGNALS)).transpose(0, 2, 1)


@torch.no_grad()
def predict(model, mean, std, windows):
    """Return (activity, probability) for every window."""
    scores = model(torch.from_numpy((windows - mean) / std).float())
    probabilities, classes = scores.softmax(dim=1).max(dim=1)
    return [(ACTIVITIES[c], p) for c, p in zip(classes.tolist(), probabilities.tolist())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    parser.add_argument("--model", default="models/cnn.pt")
    args = parser.parse_args()
    try:
        windows = read_windows(args.file)
        model, mean, std = load_model(args.model)
    except (ValueError, OSError) as error:
        sys.exit(f"Error: {error}")
    for i, (activity, probability) in enumerate(predict(model, mean, std, windows)):
        start = i * WINDOW / 50
        print(f"{start:6.2f} s  {activity:<20} {probability:.0%}")


if __name__ == "__main__":
    main()
