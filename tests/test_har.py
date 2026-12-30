import csv
import io
import zipfile

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from download_data import extract
from har.data import ACTIVITIES, SIGNALS, WINDOW, channel_stats, load_part, split_by_person, to_dataset
from har.engine import evaluate, fit, load_model, save_model, set_seed
from har.model import ActivityCNN
from predict import predict, read_windows


def write_csv(path, rows, columns=SIGNALS):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows([[0.1] * len(columns)] * rows)
    return path


def test_no_person_is_in_both_parts():
    people = np.repeat(np.arange(1, 31), 4)
    x = np.zeros((120, 9, WINDOW), dtype=np.float32)
    x[:, 0, 0] = people  # mark each window with its person
    (train, _), (val, _) = split_by_person(x, people % 6, people)
    assert set(train[:, 0, 0]).isdisjoint(val[:, 0, 0])
    assert len(train) + len(val) == 120
    assert set(val[:, 0, 0]) == {5, 14, 22, 29}


def test_load_part_reads_files(tmp_path):
    folder = tmp_path / "train" / "Inertial Signals"
    folder.mkdir(parents=True)
    for i, name in enumerate(SIGNALS):
        np.savetxt(folder / f"{name}_train.txt", np.full((3, WINDOW), i))
    np.savetxt(tmp_path / "train" / "y_train.txt", [1, 6, 3], fmt="%d")
    np.savetxt(tmp_path / "train" / "subject_train.txt", [1, 1, 2], fmt="%d")
    x, y, people = load_part("train", tmp_path)
    assert x.shape == (3, 9, WINDOW)
    assert x[0, 4, 0] == 4  # channel order follows SIGNALS
    assert y.tolist() == [0, 5, 2]
    assert people.tolist() == [1, 1, 2]


def test_missing_data_says_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        load_part("train", tmp_path)


def test_scaling():
    x = np.random.default_rng(0).normal(5, 3, (50, 9, WINDOW)).astype(np.float32)
    scaled = to_dataset(x, np.zeros(50, dtype=np.int64), *channel_stats(x)).tensors[0]
    assert scaled.mean().abs() < 1e-3
    assert abs(scaled.std() - 1) < 1e-2


def test_model_output_shape():
    assert ActivityCNN()(torch.zeros(4, 9, WINDOW)).shape == (4, len(ACTIVITIES))


def test_model_can_learn_an_easy_pattern():
    set_seed(0)
    y = np.arange(120) % 6
    x = np.random.default_rng(0).normal(0, 0.1, (120, 9, WINDOW)).astype(np.float32)
    x[np.arange(120), y] += 1  # each class raises a different channel
    data = to_dataset(x, y, *channel_stats(x))
    loader = DataLoader(data, batch_size=20, shuffle=True)
    model = ActivityCNN()
    fit(model, loader, loader, epochs=15, log=lambda _: None)
    assert evaluate(model, loader)[1] > 0.95


def test_saved_model_gives_the_same_result(tmp_path):
    model = ActivityCNN().eval()
    mean, std = np.zeros((1, 9, 1), np.float32), np.ones((1, 9, 1), np.float32)
    save_model(tmp_path / "m.pt", model, mean, std)
    loaded, *_ = load_model(tmp_path / "m.pt")
    x = torch.randn(2, 9, WINDOW)
    assert torch.equal(model(x), loaded(x))


def test_predict_cuts_long_recordings_into_windows(tmp_path):
    windows = read_windows(write_csv(tmp_path / "a.csv", 300))
    assert windows.shape == (2, 9, WINDOW)
    result = predict(ActivityCNN().eval(), np.zeros((1, 9, 1)), np.ones((1, 9, 1)), windows)
    assert len(result) == 2
    assert result[0][0] in ACTIVITIES and 0 < result[0][1] <= 1


@pytest.mark.parametrize("rows, columns, message", [(100, SIGNALS, "100 rows"), (0, SIGNALS, "0 rows"), (128, SIGNALS[:-1], "total_acc_z")])
def test_bad_files_are_refused(tmp_path, rows, columns, message):
    with pytest.raises(ValueError, match=message):
        read_windows(write_csv(tmp_path / "bad.csv", rows, columns))


@pytest.mark.parametrize("value", ["abc", "", "nan"])
def test_values_must_be_numbers(tmp_path, value):
    path = write_csv(tmp_path / "bad.csv", 127)
    with open(path, "a") as f:
        f.write(",".join([value] + ["0"] * 8) + "\n")
    with pytest.raises(ValueError, match="number"):
        read_windows(path)


def test_extract_opens_the_inner_zip(tmp_path):
    inner, outer = io.BytesIO(), io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("UCI HAR Dataset/train/y_train.txt", "1")
        z.writestr("__MACOSX/x", "")
    with zipfile.ZipFile(outer, "w") as z:
        z.writestr("UCI HAR Dataset.zip", inner.getvalue())
    extract(outer.getvalue(), tmp_path)
    assert (tmp_path / "UCI HAR Dataset/train/y_train.txt").read_text() == "1"
    assert not (tmp_path / "__MACOSX").exists()
