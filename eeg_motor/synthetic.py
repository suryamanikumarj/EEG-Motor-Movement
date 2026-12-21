"""Synthetic PhysioNet-style runs for tests and the demo.

No real recordings can be shipped with this repository, so the tests use
generated data with the same structure: 160 Hz, T0/T1/T2 annotations of
about 4 s, and the physiology the models are supposed to find.

What is simulated:
  * background EEG (1/f noise) with a 10 Hz mu and 20 Hz beta rhythm over
    the motor cortex (C3, Cz, C4 and neighbours)
  * event-related desynchronisation: during a movement the mu/beta rhythm
    drops over the opposite hemisphere (right fist -> C3, left fist -> C4,
    both fists -> both, feet -> Cz)
  * artifacts the preprocessing has to remove: slow drift, 50 Hz hum and
    eye blinks on the frontal channels
"""
from pathlib import Path

import numpy as np

from .config import FS
from .labels import task_label

CHANNELS = ["FP1", "FP2", "F3", "FZ", "F4", "FC3", "FC4", "C3", "CZ", "C4",
            "CP3", "CP4", "P3", "PZ", "P4", "O1"]
MOTOR = {"C3": 1.0, "FC3": 0.6, "CP3": 0.6, "CZ": 1.0, "C4": 1.0, "FC4": 0.6, "CP4": 0.6}

# which motor channels lose their rhythm for each task
ERD = {
    "real_right_fist": {"C3", "FC3", "CP3"},
    "real_left_fist": {"C4", "FC4", "CP4"},
    "real_both_fists": {"C3", "FC3", "CP3", "C4", "FC4", "CP4"},
    "real_both_feet": {"CZ"},
}


def pink_noise(n, rng):
    spec = rng.normal(size=n // 2 + 1) + 1j * rng.normal(size=n // 2 + 1)
    f = np.arange(len(spec))
    spec[1:] /= np.sqrt(f[1:])
    spec[0] = 0
    x = np.fft.irfft(spec, n)
    return x / x.std()


def make_run(run=3, n_trials=15, seed=0, fs=FS, channels=CHANNELS, artifacts=True):
    """One run: returns (eeg_uV, channels, annotations, clean_eeg_uV).

    annotations: list of (onset_s, duration_s, code). Trials alternate
    rest (T0) and a movement (T1 or T2), each about 4.1 s long.
    """
    rng = np.random.default_rng(seed + 1000 * run)
    annotations, t = [], 0.0
    for i in range(n_trials * 2):
        code = "T0" if i % 2 == 0 else rng.choice(["T1", "T2"])
        dur = 4.1 + rng.uniform(-0.1, 0.1) if code != "T0" else 4.2
        annotations.append((round(t, 3), round(dur, 3), str(code)))
        t += dur
    n = int(np.ceil(t + 1)) * int(fs)   # whole seconds, as EDF stores 1 s records
    time = np.arange(n) / fs

    # amplitude envelope of the motor rhythm per channel (1 = full, 0.3 = ERD)
    envelope = {ch: np.ones(n) for ch in MOTOR}
    for onset, dur, code in annotations:
        task = task_label(run, code)
        a, b = int(onset * fs), min(n, int((onset + dur) * fs))
        for ch in ERD.get(task, ()):
            envelope[ch][a:b] = 0.3
    kernel = np.hanning(int(0.4 * fs))
    kernel /= kernel.sum()

    clean = np.zeros((n, len(channels)))
    mu_phase, beta_phase = rng.uniform(0, 2 * np.pi, 2)
    for j, ch in enumerate(channels):
        sig = 6.0 * pink_noise(n, rng)
        if ch in MOTOR:
            env = np.convolve(envelope[ch], kernel, mode="same")
            mu = np.sin(2 * np.pi * 10.5 * time + mu_phase + 0.3 * j)
            beta = 0.5 * np.sin(2 * np.pi * 21 * time + beta_phase + 0.2 * j)
            sig += 14.0 * MOTOR[ch] * env * (mu + beta)
        clean[:, j] = sig

    eeg = clean.copy()
    if artifacts:
        eeg += 25 * np.sin(2 * np.pi * 0.05 * time + rng.uniform(0, 6))[:, None]   # drift
        eeg += 6 * np.sin(2 * np.pi * 50 * time)[:, None]                           # mains hum
        blink = 120 * np.exp(-0.5 * ((np.arange(-40, 41)) / 10) ** 2)
        for start in rng.integers(0, n - 81, size=max(1, int(t // 6))):
            for ch, w in (("FP1", 1.0), ("FP2", 1.0), ("F3", 0.3), ("FZ", 0.35), ("F4", 0.3)):
                if ch in channels:
                    eeg[start:start + 81, channels.index(ch)] += w * blink
    return eeg.astype(np.float32), list(channels), annotations, clean.astype(np.float32)


def write_edf(path, eeg_uv, channels, annotations, fs=FS):
    """Save a run as EDF with annotations, so it can be read like PhysioNet data."""
    import mne

    info = mne.create_info([c.capitalize() if len(c) > 2 else c for c in channels], fs, "eeg")
    raw = mne.io.RawArray(np.asarray(eeg_uv, dtype=float).T * 1e-6, info, verbose="ERROR")
    raw.set_annotations(mne.Annotations([a[0] for a in annotations],
                                        [a[1] for a in annotations],
                                        [a[2] for a in annotations]))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    mne.export.export_raw(str(path), raw, fmt="edf", overwrite=True, verbose="ERROR")


def write_subject(folder, subject=1, runs=(3, 5, 11, 13), n_trials=15, seed=0):
    """Write S00xR03.edf ... for one synthetic subject. Returns the file paths."""
    paths = []
    for run in runs:
        eeg, ch, ann, _ = make_run(run, n_trials=n_trials, seed=seed + 17 * subject)
        p = Path(folder) / f"S{subject:03d}" / f"S{subject:03d}R{run:02d}.edf"
        write_edf(p, eeg, ch, ann)
        paths.append(p)
    return paths
