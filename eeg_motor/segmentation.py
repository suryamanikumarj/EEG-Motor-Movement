"""Cut a labelled recording into fixed windows.

A window is kept only if every sample in it has the same task label, so no
window mixes rest with movement. Our notebooks used a majority vote for
the Emotiv data instead; that option is kept as `rule="majority"`.
"""
from collections import Counter

import numpy as np

from .config import FS, STEP_SEC, WIN_SEC


def segment(eeg, labels, fs=FS, win_sec=WIN_SEC, step_sec=STEP_SEC,
            keep=None, rule="pure"):
    """Returns (windows, window_labels).

    windows: (n_windows, win_samples, n_channels)
    keep:    only keep these labels (e.g. the five real-movement classes)
    rule:    "pure" (all samples share the label) or "majority"
    """
    win, step = int(round(win_sec * fs)), int(round(step_sec * fs))
    eeg = np.asarray(eeg)
    out_x, out_y = [], []
    for start in range(0, len(eeg) - win + 1, step):
        chunk = labels[start:start + win]
        if rule == "pure":
            label = chunk[0]
            if any(lab != label for lab in chunk):
                continue
        else:
            label = Counter(chunk).most_common(1)[0][0]
        if label is None or (keep is not None and label not in keep):
            continue
        out_x.append(eeg[start:start + win])
        out_y.append(label)
    if not out_x:
        return np.empty((0, win, eeg.shape[1]), dtype=np.float32), np.array([], dtype=object)
    return np.stack(out_x).astype(np.float32), np.array(out_y, dtype=object)
