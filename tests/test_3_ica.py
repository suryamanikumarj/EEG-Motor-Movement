"""Stage 3 · ICA: eye blinks removed, motor rhythm kept"""
import numpy as np

from eeg_motor.filtering import filter_eeg
from eeg_motor.ica import remove_artifacts


def test_blink_component_is_found(cleaned):
    _, removed = cleaned
    assert len(removed) >= 1


def test_blinks_get_smaller(filtered, cleaned, loaded):
    ch = loaded[1]
    fp1 = ch.index("FP1")
    before = np.percentile(np.abs(filtered[:, fp1]), 99.9)
    after = np.percentile(np.abs(cleaned[0][:, fp1]), 99.9)
    assert after < 0.6 * before


def test_cleaned_signal_is_closer_to_the_truth(ground_truth):
    noisy, ch, _, clean = ground_truth
    filt = filter_eeg(noisy)
    out, _ = remove_artifacts(filt)
    truth = filter_eeg(clean)
    fp1 = ch.index("FP1")
    err_before = np.mean((filt[:, fp1] - truth[:, fp1]) ** 2)
    err_after = np.mean((out[:, fp1] - truth[:, fp1]) ** 2)
    assert err_after < err_before


def test_motor_channels_are_not_damaged(filtered, cleaned, loaded):
    c3 = loaded[1].index("C3")
    corr = np.corrcoef(filtered[:, c3], cleaned[0][:, c3])[0, 1]
    assert corr > 0.9


def test_manual_component_list(filtered):
    out, removed = remove_artifacts(filtered, exclude=[0])
    assert removed == [0]
    assert out.shape == filtered.shape
