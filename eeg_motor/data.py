"""Train/validation/test splits, class balancing and scaling.

How the data is split decides what the accuracy means:

  window   random split of windows, as in our notebooks. Windows overlap by
           50 %, so a test window shares half its samples with a training
           window. This measures memory more than generalisation.
  run      whole runs are held out (R11 and R13 for testing). No sample of a
           test run is seen in training. This is the honest within-subject number.
  subject  one subject is held out entirely: does the model work on a new person?

Balancing (more motion windows, fewer rest windows) and scaling are fitted
on the training part only, after splitting.
"""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from .config import CLASSES

TEST_RUNS = {11, 13}


def encode(labels, classes=CLASSES):
    enc = LabelEncoder().fit(classes)
    return enc.transform(labels), enc


def split(y, groups=None, how="run", test_size=0.15, val_size=0.15, seed=42):
    """Returns index arrays (train, val, test).

    groups: dict with 'run' and 'subject' arrays (one entry per window),
    needed for how="run" and how="subject".
    """
    idx = np.arange(len(y))
    if how == "window":
        rest, test = train_test_split(idx, test_size=test_size, stratify=y, random_state=seed)
    elif how == "run":
        is_test = np.isin(groups["run"], list(TEST_RUNS))
        rest, test = idx[~is_test], idx[is_test]
    elif how == "subject":
        held_out = np.max(groups["subject"])
        is_test = groups["subject"] == held_out
        rest, test = idx[~is_test], idx[is_test]
    else:
        raise ValueError(f"unknown split '{how}'")
    if len(test) == 0 or len(rest) == 0:
        raise ValueError(f"split '{how}' left an empty part; check subjects/runs")
    # validation only steers early stopping, so a random part of the rest is fine
    strat = y[rest] if min(np.bincount(y[rest])[np.unique(y[rest])]) > 1 else None
    train, val = train_test_split(rest, test_size=val_size, stratify=strat, random_state=seed)
    return train, val, test


def balance(X, y, rest_class, seed=42):
    """Hybrid balancing from our notebooks, applied to training data only.

    Every motion class is oversampled to the size of the largest motion
    class; rest (usually 5-10x more windows) is downsampled to that size.
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    motion = [c for c in classes if c != rest_class]
    target = max(np.sum(y == c) for c in motion) if motion else np.sum(y == rest_class)
    keep = []
    for c in classes:
        members = np.flatnonzero(y == c)
        replace = c != rest_class and len(members) < target
        n = min(target, len(members)) if c == rest_class else target
        keep.append(rng.choice(members, size=n, replace=replace))
    keep = rng.permutation(np.concatenate(keep))
    return X[keep], y[keep]


class ChannelScaler:
    """Standardises each channel/feature with statistics from the training set."""

    def fit(self, X):
        axes = tuple(range(X.ndim - 1))
        self.mean_ = X.mean(axis=axes)
        self.std_ = X.std(axis=axes) + 1e-8
        return self

    def transform(self, X):
        return ((X - self.mean_) / self.std_).astype(np.float32)
