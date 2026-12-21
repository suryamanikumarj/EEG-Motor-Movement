"""Figures for the pipeline stages and results."""
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

from .config import FS

COLORS = {"raw": "#9aa3ad", "filtered": "#0f6e6e", "clean": "#e0822b"}


def stage_figure(raw, filtered, cleaned, channels, fs=FS, seconds=(10, 16), path=None):
    """Raw vs filtered vs ICA-cleaned on a frontal and a motor channel, plus spectra."""
    a, b = int(seconds[0] * fs), int(seconds[1] * fs)
    t = np.arange(a, b) / fs
    picks = [c for c in ("FP1", "C3") if c in channels] or channels[:2]
    fig, axes = plt.subplots(len(picks), 2, figsize=(12, 3.2 * len(picks)),
                             gridspec_kw={"width_ratios": [2.2, 1]})
    axes = np.atleast_2d(axes)
    for row, ch in zip(axes, picks):
        j = channels.index(ch)
        for name, sig in (("raw", raw), ("filtered", filtered), ("clean", cleaned)):
            row[0].plot(t, sig[a:b, j], color=COLORS[name], lw=0.9, label=name)
            f, p = welch(sig[:, j], fs=fs, nperseg=512)
            row[1].semilogy(f, p, color=COLORS[name], lw=1.1)
        row[0].set_title(f"{ch}: time", loc="left", fontsize=10)
        row[0].set_ylabel("µV")
        row[1].set_title(f"{ch}: power spectrum", loc="left", fontsize=10)
        row[1].set_xlim(0, 60)
    axes[0, 0].legend(frameon=False, ncol=3, fontsize=9)
    axes[-1, 0].set_xlabel("time (s)")
    axes[-1, 1].set_xlabel("Hz")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
        plt.close(fig)
    return fig


def confusion_figure(cm, classes, title="", path=None):
    cm = np.asarray(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.8, 5))
    ax.imshow(norm, cmap="Greens", vmin=0, vmax=1)
    short = [c.replace("real_", "").replace("_", " ") for c in classes]
    ax.set_xticks(range(len(classes)), short, rotation=30, ha="right")
    ax.set_yticks(range(len(classes)), short)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if norm[i, j] > 0.6 else "black", fontsize=9)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, loc="left", fontsize=10)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
        plt.close(fig)
    return fig
