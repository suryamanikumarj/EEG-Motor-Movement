"""Bandpass and notch filtering.

Both filters run forwards and backwards (filtfilt), so they add no phase
delay: the timing of an event in the filtered signal stays where it was.
"""
import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt

from .config import BANDPASS, BANDPASS_ORDER, FS, NOTCH_FREQ, NOTCH_Q


def bandpass(eeg, fs=FS, low=BANDPASS[0], high=BANDPASS[1], order=BANDPASS_ORDER):
    """Butterworth bandpass along time; eeg is (n_samples, n_channels)."""
    high = min(high, 0.45 * fs)
    sos = butter(order, [low, high], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, eeg, axis=0)


def notch(eeg, fs=FS, freq=NOTCH_FREQ, q=NOTCH_Q):
    """Removes power-line hum at `freq`."""
    b, a = iirnotch(freq, q, fs)
    return filtfilt(b, a, eeg, axis=0)


def filter_eeg(eeg, fs=FS):
    """Bandpass, then notch. Returns float64 of the same shape."""
    return notch(bandpass(np.asarray(eeg, dtype=float), fs), fs)
