"""Animated walk through the pipeline on a synthetic run.

    python demo/pipeline_demo.py            # writes docs/assets/pipeline.gif

Step 1 raw recording, step 2 filtered, step 3 ICA-cleaned, step 4 the
2 s windows with their task, step 5 the alpha-band entropy over C3, Cz and C4
for each task: the drop on the opposite side of the moving hand.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from eeg_motor.config import BANDS, CLASSES, FS  # noqa: E402
from eeg_motor.features import differential_entropy  # noqa: E402
from eeg_motor.filtering import filter_eeg  # noqa: E402
from eeg_motor.ica import remove_artifacts  # noqa: E402
from eeg_motor.labels import label_samples  # noqa: E402
from eeg_motor.segmentation import segment  # noqa: E402
from eeg_motor.synthetic import make_run  # noqa: E402

TEAL, ORANGE, GREY = "#0f6e6e", "#e0822b", "#9aa3ad"
TASK_COLORS = {"rest": "#d9dee4", "real_left_fist": "#f2c48d", "real_right_fist": "#9fd3cf",
               "real_both_fists": "#c9b6e4", "real_both_feet": "#f4a6a6"}


def main(out=Path(__file__).resolve().parents[1] / "docs" / "assets" / "pipeline.gif"):
    runs = [make_run(r, n_trials=14, seed=3) for r in (3, 5)]
    eeg, ch, ann, _ = runs[1]
    labels = label_samples(len(eeg), FS, ann, "R05")
    filt = filter_eeg(eeg)
    clean, _ = remove_artifacts(filt)

    # entropy per task from both runs
    Xs, ys = [], []
    for r, (e, c, a, _) in zip((3, 5), runs):
        cl, _ = remove_artifacts(filter_eeg(e))
        X, y = segment(cl, label_samples(len(e), FS, a, r), keep=set(CLASSES))
        Xs.append(X)
        ys.append(y)
    X, y = np.concatenate(Xs), np.concatenate(ys)
    F = differential_entropy(X)
    alpha = list(BANDS).index("alpha") * len(ch)
    sites = ["C3", "CZ", "C4"]
    de = {k: [F[y == k, alpha + ch.index(s)].mean() for s in sites] for k in CLASSES}

    a, b = int(8 * FS), int(20 * FS)
    t = np.arange(a, b) / FS
    picks = [ch.index("FP1"), ch.index("C3")]

    fig = plt.figure(figsize=(9, 5.2), dpi=80)
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1.4], hspace=0.75)
    ax = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    title = fig.suptitle("", x=0.06, ha="left", fontsize=13, fontweight="bold")

    steps = [("1  Raw recording: drift, 50 Hz hum, eye blinks", eeg, GREY),
             ("2  Bandpass 0.4-60 Hz + 50 Hz notch", filt, TEAL),
             ("3  ICA removes the blink component", clean, ORANGE),
             ("4  2 s windows, one task each", clean, ORANGE),
             ("5  Alpha entropy drops opposite the moving hand", clean, ORANGE)]
    frames_per_step = 14

    def draw(frame):
        step = min(frame // frames_per_step, len(steps) - 1)
        name, sig, color = steps[step]
        title.set_text(name)
        ax.clear()
        for k, j in enumerate(picks):
            off = -150 * k
            ax.plot(t, sig[a:b, j] + off, color=color, lw=0.8)
            ax.text(t[0] - 0.2, off, ch[j], ha="right", va="center", fontsize=9)
        if step >= 3:
            for onset, dur, code in ann:
                lab = labels[int((onset + dur / 2) * FS)]
                if onset + dur < t[0] or onset > t[-1]:
                    continue
                lo_t, hi_t = max(onset, t[0]), min(onset + dur, t[-1])
                ax.axvspan(lo_t, hi_t, color=TASK_COLORS.get(lab, "#eee"), alpha=0.6, lw=0)
                if hi_t - lo_t > 1.5:
                    ax.text((lo_t + hi_t) / 2, 70, lab.replace("real_", "").replace("_", " "),
                            ha="center", fontsize=8)
        ax.set_xlim(t[0] - 1.2, t[-1])
        ax.set_ylim(-260, 100)
        ax.set_yticks([])
        ax.set_xlabel("time (s)")
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)

        ax2.clear()
        if step == 4:
            xs = np.arange(len(sites))
            w = 0.16
            for i, k in enumerate(CLASSES):
                ax2.bar(xs + (i - 2) * w, de[k], w, color=TASK_COLORS[k],
                        edgecolor="#555", lw=0.4, label=k.replace("real_", "").replace("_", " "))
            ax2.set_xticks(xs, sites)
            lo = min(min(v) for v in de.values())
            ax2.set_ylim(lo - 0.3, max(max(v) for v in de.values()) + 0.2)
            ax2.set_ylabel("alpha DE")
            ax2.legend(ncol=5, fontsize=7, frameon=False, loc="upper center",
                       bbox_to_anchor=(0.5, 1.35))
        else:
            ax2.axis("off")
        return []

    anim = FuncAnimation(fig, draw, frames=frames_per_step * len(steps) + 10, blit=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out, writer=PillowWriter(fps=5))
    print("wrote", out)


if __name__ == "__main__":
    main()
