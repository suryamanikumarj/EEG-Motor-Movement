"""Stage 2 · Filtering: 0.4-60 Hz bandpass and 50 Hz notch, without phase shift"""
import numpy as np
from scipy.signal import welch

from eeg_motor.filtering import bandpass, filter_eeg, notch


def band_power(x, fs, lo, hi):
    f, p = welch(x, fs=fs, nperseg=1024, axis=0)
    return p[(f >= lo) & (f <= hi)].sum(axis=0)


def test_mains_hum_is_removed(loaded, filtered):
    eeg, _, _, fs = loaded
    before = band_power(eeg, fs, 49, 51).mean()
    after = band_power(filtered, fs, 49, 51).mean()
    assert after < before / 50


def test_slow_drift_is_removed(loaded, filtered):
    eeg, _, _, fs = loaded
    assert band_power(filtered, fs, 0, 0.2).mean() < band_power(eeg, fs, 0, 0.2).mean() / 20


def test_mu_rhythm_survives(loaded, filtered):
    eeg, ch, _, fs = loaded
    c3 = ch.index("C3")
    ratio = band_power(filtered[:, c3], fs, 9, 12) / band_power(eeg[:, c3], fs, 9, 12)
    assert 0.9 < ratio < 1.1


def test_no_phase_shift():
    fs = 160
    t = np.arange(0, 10, 1 / fs)
    sig = np.sin(2 * np.pi * 10 * t)[:, None]
    out = notch(bandpass(sig, fs), fs)
    lag = np.argmax(np.correlate(out[400:1200, 0], sig[400:1200, 0], "full")) - 799
    assert lag == 0


def test_shape_is_kept(loaded):
    eeg = loaded[0]
    assert filter_eeg(eeg).shape == eeg.shape


def test_figure(loaded, filtered, cleaned, figure_dir):
    if figure_dir is None:
        return
    from eeg_motor.plots import stage_figure
    stage_figure(loaded[0], filtered, cleaned[0], loaded[1], path=figure_dir / "stages.png")
