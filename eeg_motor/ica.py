"""Artifact removal with ICA.

ICA splits the channels into independent sources. Sources that look like
eye blinks (very spiky: high kurtosis) or muscle noise (mostly power above
30 Hz) are set to zero and the channels are rebuilt from the rest.
"""
import warnings

import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning

from .config import FS, ICA_HF_LF_RATIO, ICA_KURTOSIS_RANGE


def artifact_components(sources, fs=FS, kurtosis_range=ICA_KURTOSIS_RANGE,
                        hf_lf_ratio=ICA_HF_LF_RATIO):
    """Indices of sources that look like blinks or muscle activity.

    The original rule also flagged kurtosis below 1 (flat, noise-like
    sources). With only a few channels that can remove brain signal too,
    so only the upper limit is used by default; pass kurtosis_range to change it.
    """
    low_k, high_k = kurtosis_range
    bad = []
    for i in range(sources.shape[1]):
        s = sources[:, i]
        f, pxx = welch(s, fs=fs, nperseg=min(512, len(s)))
        hf = pxx[(f > 30) & (f < 80)].sum()
        lf = pxx[(f > 1) & (f < 15)].sum()
        if kurtosis(s) > high_k or hf / (lf + 1e-12) > hf_lf_ratio:
            bad.append(i)
    return bad


def remove_artifacts(eeg, fs=FS, exclude=None, seed=42):
    """Returns (cleaned_eeg, removed_component_indices).

    exclude: list of component indices to drop. If None they are found
    automatically with artifact_components().
    """
    eeg = np.asarray(eeg, dtype=float)
    ica = FastICA(n_components=eeg.shape[1], random_state=seed, max_iter=2000,
                  tol=1e-3, whiten="unit-variance")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        sources = ica.fit_transform(eeg)
    bad = artifact_components(sources, fs) if exclude is None else list(exclude)
    sources[:, bad] = 0
    return ica.inverse_transform(sources), bad
