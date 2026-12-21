"""Stage 4 · Segmentation: 2 s windows, 50 % overlap, never across a task change"""
import numpy as np

from eeg_motor.config import CLASSES
from eeg_motor.segmentation import segment


def test_window_shape(windows, loaded):
    X, y = windows
    assert X.shape[1:] == (320, len(loaded[1]))
    assert len(X) == len(y) > 0


def test_windows_never_mix_tasks():
    labels = ["rest"] * 400 + ["real_left_fist"] * 400
    X, y = segment(np.zeros((800, 2)), labels, fs=160)
    # windows start every 160 samples: 0-320 is rest, 160-480 and 320-640 mix
    # both tasks and are dropped, 480-800 is left fist
    assert list(y) == ["rest", "real_left_fist"]


def test_majority_rule_keeps_mixed_windows():
    labels = ["rest"] * 400 + ["real_left_fist"] * 400
    _, y = segment(np.zeros((800, 2)), labels, fs=160, rule="majority")
    assert len(y) == 4


def test_unlabelled_samples_are_skipped():
    labels = [None] * 320 + ["rest"] * 320
    _, y = segment(np.zeros((640, 1)), labels, fs=160)
    assert list(y) == ["rest"]


def test_only_known_classes(dataset):
    _, y, _, _ = dataset
    assert set(y) <= set(CLASSES)
    assert len(set(y)) == 5
