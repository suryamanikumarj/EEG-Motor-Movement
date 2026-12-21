"""Stage 5 · Features: differential entropy shows the mu-rhythm drop (ERD)"""
import numpy as np

from eeg_motor.config import BANDS
from eeg_motor.features import differential_entropy


def test_shape(windows):
    X, _ = windows
    F = differential_entropy(X)
    assert F.shape == (len(X), len(BANDS) * X.shape[2])


def test_matches_formula_for_white_noise():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1, 32000, 1))
    de = differential_entropy(x, fs=160, bands={"all": (1, 79)})[0, 0]
    expected = 0.5 * np.log(2 * np.pi * np.e * (78 / 80))   # variance of the band
    assert abs(de - expected) < 0.1     # the filter edges are not perfectly sharp


def test_alpha_entropy_drops_over_c3_for_right_fist(dataset):
    X, y, _, infos = dataset
    ch = infos[0]["channels"]
    alpha = list(BANDS).index("alpha")
    F = differential_entropy(X)
    c3 = alpha * len(ch) + ch.index("C3")
    right = F[y == "real_right_fist", c3].mean()
    rest = F[y == "rest", c3].mean()
    assert right < rest - 0.3          # less mu power during the movement


def test_feet_change_cz_not_c3(dataset):
    X, y, _, infos = dataset
    ch = infos[0]["channels"]
    alpha = list(BANDS).index("alpha")
    F = differential_entropy(X)
    col = lambda name: alpha * len(ch) + ch.index(name)  # noqa: E731
    feet, rest = y == "real_both_feet", y == "rest"
    drop_cz = F[rest, col("CZ")].mean() - F[feet, col("CZ")].mean()
    drop_c3 = F[rest, col("C3")].mean() - F[feet, col("C3")].mean()
    assert drop_cz > drop_c3 + 0.2
