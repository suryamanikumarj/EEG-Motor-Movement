"""Stage 8 · End to end: the command-line pipeline on EDF files"""
import json

import pytest

from eeg_motor.pipeline import main


@pytest.mark.slow
def test_pipeline_command(data_dir, tmp_path, request):
    live = ["--live", "--no-hold"] if request.config.getoption("--live") else []
    results = main([*live, "--data", str(data_dir), "--subjects", "1", "2", "--model", "lstm",
                    "--inputs", "de", "--split", "run", "--epochs", "40", "--size", "0.5",
                    "--out", str(tmp_path)])
    saved = json.loads((tmp_path / "results.json").read_text())
    assert saved["results"][0]["model"] == "lstm"
    assert (tmp_path / "confusion_lstm.png").exists()
    assert results[0]["balanced_accuracy"] > 0.3


def test_live_view_draws_every_stage(data_dir, tmp_path):
    """The live window, drawn off-screen: every panel gets content."""
    import matplotlib.pyplot as plt

    from eeg_motor.features import differential_entropy
    from eeg_motor.io import find_runs
    from eeg_motor.live import LiveView, STEP_PAUSE  # noqa: F401
    from eeg_motor.pipeline import build_dataset

    view = LiveView()
    files = find_runs(data_dir, subjects=[1], runs=[3, 5])
    X, y, _, infos = build_dataset(files, log=lambda *a: None, view=view)
    view.show_features(differential_entropy(X), y, infos[0]["channels"])
    view.show_results({"lstm": 0.5})
    view.save(tmp_path / "live.png")
    assert len(view.ax_sig.lines) >= 4          # raw + filtered + cleaned traces
    assert len(view.ax_seg.patches) > 20        # window markers
    assert len(view.ax_de.patches) == 15        # 5 tasks x C3, Cz, C4
    assert "Done" in view.status.get_text()
    view.close(hold=False)
    plt.close("all")
