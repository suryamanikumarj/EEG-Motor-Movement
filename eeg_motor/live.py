"""Live window that shows each step of the pipeline while it is running.

Used by `python -m eeg_motor.pipeline --live` and `pytest --live`.
Without a display (e.g. on a server) the window is skipped.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

from .config import BANDS, CLASSES, FS

STEP_PAUSE = 0.02   # seconds between animation frames
GREY, TEAL, ORANGE = "#9aa3ad", "#0f6e6e", "#e0822b"
TASK_COLORS = {"rest": "#d9dee4", "real_left_fist": "#f2c48d", "real_right_fist": "#9fd3cf",
               "real_both_fists": "#c9b6e4", "real_both_feet": "#f4a6a6"}
MODEL_COLORS = {"rnn": "#9aa3ad", "lstm": TEAL, "bilstm": ORANGE}


def short(name):
    return name.replace("real_", "").replace("_", " ")


class LiveView:
    def __init__(self, title="EEG motor movement - live pipeline"):
        plt.ion()
        self.fig = plt.figure(figsize=(13, 8.5))
        if self.fig.canvas.manager:
            self.fig.canvas.manager.set_window_title(title)
        gs = self.fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.05], hspace=0.6, wspace=0.3)
        self.ax_sig = self.fig.add_subplot(gs[0, :2])
        self.ax_psd = self.fig.add_subplot(gs[0, 2])
        self.ax_seg = self.fig.add_subplot(gs[1, :])
        self.ax_de = self.fig.add_subplot(gs[2, :2])
        self.ax_train = self.fig.add_subplot(gs[2, 2])
        for ax, txt in [(self.ax_sig, "1-3 · filtering and ICA"), (self.ax_psd, "spectrum"),
                        (self.ax_seg, "4 · 2 s windows"), (self.ax_de, "5 · features"),
                        (self.ax_train, "6 · training")]:
            ax.set_title(txt, fontsize=10, color="0.5")
            ax.set_xticks([])
            ax.set_yticks([])
        self.status = self.fig.suptitle("starting ...", fontsize=13, weight="bold")
        self.interactive = plt.get_backend().lower() not in (
            "agg", "pdf", "svg", "ps", "cairo", "template")
        self._refresh()

    def _refresh(self, pause=STEP_PAUSE):
        self.fig.canvas.draw_idle()
        if self.interactive:
            plt.pause(pause)
        else:
            self.fig.canvas.draw()

    def _stage(self, text):
        self.status.set_text(text)
        self._refresh()

    # ------------------------------------------------------------- stages 1-3
    def show_preprocessing(self, raw, filtered, cleaned, channels, fs=FS, name="",
                           seconds=(8, 20), frames=30):
        """Raw trace, then filtered and ICA-cleaned drawn over it from left to right."""
        a, b = int(seconds[0] * fs), int(seconds[1] * fs)
        t = np.arange(a, b) / fs
        picks = [c for c in ("FP1", "C3") if c in channels] or channels[:2]
        idx = [channels.index(c) for c in picks]
        offset = 4 * np.std(raw[a:b, idx])

        ax = self.ax_sig
        ax.cla()
        for k, j in enumerate(idx):
            ax.plot(t, raw[a:b, j] - k * offset, color=GREY, lw=0.6, label="raw" if k == 0 else None)
            ax.text(t[0] - 0.15, -k * offset, picks[k], ha="right", va="center", fontsize=8)
        ax.set_xlim(t[0] - 1, t[-1])
        ax.set_yticks([])
        ax.set_xlabel("time (s)", fontsize=8)

        psd_ch = idx[0]
        f, p_raw = welch(raw[:, psd_ch], fs=fs, nperseg=512)
        _, p_flt = welch(filtered[:, psd_ch], fs=fs, nperseg=512)
        _, p_cln = welch(cleaned[:, psd_ch], fs=fs, nperseg=512)
        self.ax_psd.cla()
        self.ax_psd.semilogy(f, p_raw, color=GREY, lw=1, label="raw")
        (psd_line,) = self.ax_psd.semilogy(f, p_raw, color=TEAL, lw=1.2, label="processed")
        self.ax_psd.set_xlim(0, 60)
        band = (f > 1) & (f < 60)
        floor = np.percentile(np.concatenate([p_cln[band], p_flt[band]]), 2)
        self.ax_psd.set_ylim(floor * 0.3, p_raw[band].max() * 3)
        self.ax_psd.set_title(f"spectrum {picks[0]}", fontsize=10)
        self.ax_psd.set_xlabel("Hz", fontsize=8)
        self.ax_psd.legend(fontsize=7)

        for step, (sig, color, label, p_to, p_from) in enumerate(
                [(filtered, TEAL, "filtered", p_flt, p_raw), (cleaned, ORANGE, "after ICA", p_cln, p_flt)]):
            self._stage(f"Step {step + 2} · {name}: "
                        + ("bandpass 0.4-60 Hz + 50 Hz notch" if step == 0 else "ICA removes the blink component"))
            ax.set_title(f"{2 + step} · {label}", fontsize=10)
            lines = [ax.plot([], [], color=color, lw=0.8, label=label if k == 0 else None)[0]
                     for k in range(len(idx))]
            ax.legend(loc="upper right", fontsize=7, ncol=3)
            n = b - a
            for i in range(1, frames + 1):
                m = int(n * i / frames)
                for k, (line, j) in enumerate(zip(lines, idx)):
                    line.set_data(t[:m], sig[a:a + m, j] - k * offset)
                w = i / frames
                psd_line.set_ydata(np.exp((1 - w) * np.log(p_from) + w * np.log(p_to)))
                self._refresh()

    # ------------------------------------------------------------------ stage 4
    def show_windows(self, cleaned, labels, channels, fs=FS, step_sec=1.0, win_sec=2.0, max_sec=60):
        """C3 over the first minute; each 2 s window is marked kept (task colour) or dropped."""
        self._stage("Step 4 · 2 s windows: kept if the whole window is one task")
        ax = self.ax_seg
        ax.cla()
        j = channels.index("C3") if "C3" in channels else 0
        n = min(len(cleaned), int(max_sec * fs))
        t = np.arange(n) / fs
        ax.plot(t, cleaned[:n, j], color="0.35", lw=0.4)
        ax.set_xlim(0, t[-1])
        ax.set_xlabel("time (s)", fontsize=8)
        ax.set_ylabel(f"{channels[j]} (µV)", fontsize=8)
        lo, hi = ax.get_ylim()
        counter = ax.text(1.0, 1.03, "", transform=ax.transAxes, ha="right", fontsize=10, weight="bold")
        win, step = int(win_sec * fs), int(step_sec * fs)
        kept = dropped = 0
        for start in range(0, n - win + 1, step):
            chunk = labels[start:start + win]
            pure = chunk[0] is not None and all(x == chunk[0] for x in chunk)
            row = (start // step) % 2
            y0 = lo + (hi - lo) * (0.02 + 0.07 * row)
            color = TASK_COLORS.get(chunk[0], "0.8") if pure else "#e4572e"
            ax.add_patch(plt.Rectangle((start / fs, y0), win_sec, (hi - lo) * 0.06,
                                       color=color, alpha=0.9, lw=0.3, ec="white"))
            kept, dropped = kept + pure, dropped + (not pure)
            counter.set_text(f"kept {kept}   dropped {dropped} (task change)")
            self._refresh(0.03)
        ax.set_title("4 · 2 s windows, 50 % overlap (red = crosses a task change)", fontsize=10)

    # ------------------------------------------------------------------ stage 5
    def show_features(self, F, y, channels):
        """Alpha-band entropy over C3, Cz and C4 per task, one task at a time."""
        self._stage("Step 5 · differential entropy: alpha drops opposite the moving hand")
        ax = self.ax_de
        ax.cla()
        alpha = list(BANDS).index("alpha") * len(channels)
        sites = [c for c in ("C3", "CZ", "C4") if c in channels]
        classes = [c for c in CLASSES if c in set(y)]
        values = {c: [F[y == c, alpha + channels.index(s)].mean() for s in sites] for c in classes}
        allv = np.concatenate(list(values.values()))
        x = np.arange(len(sites))
        w = 0.8 / len(classes)
        ax.set_xticks(x, sites)
        ax.set_ylim(allv.min() - 0.3, allv.max() + 0.2)
        ax.set_ylabel("alpha DE", fontsize=8)
        ax.set_title(f"5 · DE features: {F.shape[0]} windows x {F.shape[1]} values", fontsize=10)
        for i, c in enumerate(classes):
            ax.bar(x + (i - (len(classes) - 1) / 2) * w, values[c], w,
                   color=TASK_COLORS[c], edgecolor="0.4", lw=0.4, label=short(c))
            ax.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
            self._refresh(0.35)

    # ------------------------------------------------------------------ stage 6
    def training_callback(self, model_name):
        """Keras callback that draws the validation accuracy after every epoch."""
        import tensorflow as tf

        view, ax = self, self.ax_train
        if not getattr(self, "_train_ready", False):
            ax.cla()
            ax.axhline(0.2, color="0.7", ls=":", lw=1)
            ax.text(0.6, 0.21, "chance", fontsize=7, color="0.5")
            ax.set_xlabel("epoch", fontsize=8)
            ax.set_ylabel("validation accuracy", fontsize=8)
            ax.set_ylim(0, 1.05)
            ax.set_title("6 · training", fontsize=10)
            self._train_ready = True
        (line,) = ax.plot([], [], color=MODEL_COLORS.get(model_name, "0.3"), lw=1.5,
                          marker="o", ms=2, label=model_name)
        ax.legend(fontsize=7, loc="lower right")
        history = []

        class _Live(tf.keras.callbacks.Callback):
            def on_train_begin(self, logs=None):
                view._stage(f"Step 6 · training {model_name} ...")

            def on_epoch_end(self, epoch, logs=None):
                history.append((logs or {}).get("val_accuracy", np.nan))
                line.set_data(range(1, len(history) + 1), history)
                ax.set_xlim(0.5, max(len(history), self.params.get("epochs", 1)) + 0.5)
                view._refresh(0.001)

        return _Live()

    def show_results(self, scores):
        text = "   ".join(f"{k} {v:.0%}" for k, v in scores.items())
        self._stage(f"Done ✔   test accuracy:  {text}")

    def save(self, path):
        self.fig.savefig(path, dpi=110)

    def close(self, hold=True):
        """Keeps the window open until the user closes it (hold=True)."""
        if self.interactive and hold:
            plt.ioff()
            plt.show()
        plt.close(self.fig)
