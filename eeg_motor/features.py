"""Differential entropy (DE) per frequency band and channel.

For a band-limited, roughly Gaussian signal DE = 0.5 * log(2 * pi * e * var).
Each 2 s window becomes one vector of 5 bands x n_channels numbers.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt

from .config import BANDS, FS


def band_signal(windows, fs, low, high):
    sos = butter(4, [low, min(high, 0.45 * fs)], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, windows, axis=1)


def differential_entropy(windows, fs=FS, bands=BANDS):
    """windows (n, samples, channels) -> features (n, n_bands * channels).

    Feature order is band by band (all delta channels, then theta, ...),
    the same 'stacked' layout as in our notebooks.
    """
    windows = np.asarray(windows, dtype=float)
    parts = []
    for low, high in bands.values():
        var = band_signal(windows, fs, low, high).var(axis=1)
        parts.append(0.5 * np.log(2 * np.pi * np.e * (var + 1e-12)))
    return np.concatenate(parts, axis=1).astype(np.float32)
