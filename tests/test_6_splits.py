"""Stage 6 · Splits: no test window leaks into training"""
import numpy as np
import pytest

from eeg_motor.data import ChannelScaler, balance, encode, split
from eeg_motor.pipeline import prepare


@pytest.fixture(scope="module")
def encoded(dataset):
    X, y_names, groups, _ = dataset
    y, enc = encode(y_names)
    return X, y, groups, enc


def test_run_split_holds_out_whole_runs(encoded):
    _, y, groups, _ = encoded
    tr, va, te = split(y, groups, how="run")
    assert set(groups["run"][te]) == {11, 13}
    assert not set(groups["run"][tr]) & {11, 13}
    assert not set(tr) & set(te) and not set(va) & set(te)


def test_subject_split_holds_out_a_person(encoded):
    _, y, groups, _ = encoded
    tr, _, te = split(y, groups, how="subject")
    assert set(groups["subject"][te]) == {2}
    assert set(groups["subject"][tr]) == {1}


def test_window_split_overlaps_in_time(encoded):
    """The notebook split: neighbours of a test window end up in training."""
    _, y, groups, _ = encoded
    tr, _, te = split(y, groups, how="window")
    same_run = [(groups["run"][i], groups["subject"][i]) for i in te]
    train_runs = {(groups["run"][i], groups["subject"][i]) for i in tr}
    assert all(r in train_runs for r in same_run)


def test_balance_only_changes_training_counts(encoded):
    X, y, _, enc = encoded
    rest = int(enc.transform(["rest"])[0])
    Xb, yb = balance(X, y, rest_class=rest)
    counts = np.bincount(yb)
    assert len(set(counts)) == 1                    # all classes equal
    assert counts[rest] <= np.sum(y == rest)        # rest only downsampled


def test_scaler_uses_training_statistics(dataset):
    X, y, groups, _ = dataset
    data, _ = prepare(X, y, groups, how="run")
    assert abs(data["X_train"].mean()) < 0.05
    assert abs(data["X_train"].std() - 1) < 0.05
    s = ChannelScaler().fit(np.ones((4, 3, 2)) * 5)
    assert np.allclose(s.transform(np.ones((1, 3, 2)) * 5), 0)
