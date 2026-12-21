"""Stage 8 · End to end: the command-line pipeline on EDF files"""
import json

import pytest

from eeg_motor.pipeline import main


@pytest.mark.slow
def test_pipeline_command(data_dir, tmp_path):
    results = main(["--data", str(data_dir), "--subjects", "1", "2", "--model", "lstm",
                    "--inputs", "de", "--split", "run", "--epochs", "40", "--size", "0.5",
                    "--out", str(tmp_path)])
    saved = json.loads((tmp_path / "results.json").read_text())
    assert saved["results"][0]["model"] == "lstm"
    assert (tmp_path / "confusion_lstm.png").exists()
    assert results[0]["balanced_accuracy"] > 0.3
