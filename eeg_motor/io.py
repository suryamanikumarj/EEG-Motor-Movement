"""Reading the two kinds of recordings.

PhysioNet runs come as EDF files (S001R03.edf, ...). Our own Emotiv EPOC Flex
recordings were exported as CSV with one label column.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .labels import label_samples


def clean_channel_name(name):
    """PhysioNet pads names with dots: 'Fc5.' -> 'FC5', 'Cz..' -> 'CZ'."""
    return name.strip(". ").upper()


def load_edf(path):
    """Load one PhysioNet run.

    Returns (eeg, channels, labels, fs): eeg is (n_samples, n_channels) in
    microvolts, labels holds one task name (or None) per sample.
    """
    import mne  # imported here so the rest of the package works without MNE

    path = Path(path)
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    fs = float(raw.info["sfreq"])
    eeg = raw.get_data().T * 1e6
    channels = [clean_channel_name(c) for c in raw.ch_names]
    annotations = [(a["onset"], a["duration"], a["description"]) for a in raw.annotations]
    labels = label_samples(len(eeg), fs, annotations, run_id=path.stem)
    return eeg, channels, labels, fs


def find_runs(edf_dir, subjects=None, runs=None):
    """All EDF files under edf_dir, optionally limited to subject and run numbers."""
    files = []
    for f in sorted(Path(edf_dir).rglob("*.edf")):
        stem = f.stem.upper()                      # S001R03
        subject, run = int(stem[1:4]), int(stem[5:7])
        if subjects and subject not in subjects:
            continue
        if runs and run not in runs:
            continue
        files.append(f)
    return files


# --- Emotiv EPOC Flex CSV --------------------------------------------------------
EMOTIV_DROP = {"Timestamp", "OriginalTimestamp", "EEG.Counter", "EEG.Interpolated",
               "EEG.HighBitFlex", "EEG.RawCq", "EEG.Battery", "EEG.BatteryPercent"}

# Spellings that appeared in our label column -> class names
EMOTIV_LABELS = {
    "left_fist": "real_left_fist", "right_fist": "real_right_fist",
    "both_fist": "real_both_fists", "both_fists": "real_both_fists", "fists": "real_both_fists",
    "real_both_fist": "real_both_fists",
    "both_feet": "real_both_feet", "feet": "real_both_feet",
    "relax": "rest", "idle": "rest",
}


def load_emotiv_csv(path, label_col="label"):
    """Load one Emotiv recording: returns (eeg, channels, labels).

    Keeps only the EEG.* channel columns, fixes label spellings and fills
    the occasional empty sample from its neighbours.
    """
    df = pd.read_csv(path)
    channels = [c for c in df.columns
                if c.startswith("EEG.") and c not in EMOTIV_DROP]
    eeg = df[channels].apply(pd.to_numeric, errors="coerce").ffill().bfill()
    labels = (df[label_col].astype(str).str.strip().str.lower()
              .replace(EMOTIV_LABELS).tolist())
    return eeg.to_numpy(dtype=np.float32), [c[4:] for c in channels], labels
