"""Record the live window as an animated GIF (docs/assets/live_mode.gif).

    python demo/live_recording.py

Runs the pipeline on the sample data with the live window drawn off-screen and
keeps a frame of it every few drawing steps.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from eeg_motor import live  # noqa: E402
from eeg_motor.pipeline import main  # noqa: E402

FRAMES, EVERY = [], 3
_count = {"n": 0}


class RecordingView(live.LiveView):
    def _refresh(self, pause=live.STEP_PAUSE):
        self.fig.canvas.draw()
        _count["n"] += 1
        if _count["n"] % EVERY == 0 or "Done" in self.status.get_text():
            buf = np.asarray(self.fig.canvas.buffer_rgba())[..., :3]
            FRAMES.append(Image.fromarray(buf.copy()))


    def show_results(self, scores):
        # the sample data is easy on purpose, so the GIF shows no accuracy numbers
        self._stage("Done ✔   all steps finished on the sample data")


live.LiveView = RecordingView

if __name__ == "__main__":
    main(["--data", str(ROOT / "sample_data"), "--subjects", "1", "2", "--model", "all",
          "--inputs", "de", "--split", "run", "--epochs", "40", "--size", "0.5",
          "--live", "--no-hold", "--out", "/tmp/live_recording"])
    width = 900
    frames = [f.resize((width, int(f.height * width / f.width)), Image.LANCZOS) for f in FRAMES]
    frames += [frames[-1]] * 12                       # hold the final screen
    out = ROOT / "docs" / "assets" / "live_mode.gif"
    pal = frames[-1].quantize(colors=96, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(out, save_all=True, append_images=q[1:], duration=110, loop=0, optimize=True)
    print(f"wrote {out} ({len(frames)} frames)")
