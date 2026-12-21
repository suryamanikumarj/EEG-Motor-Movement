"""Stage 7 · Models: RNN, LSTM and Bi-LSTM build, train and beat chance"""
import numpy as np
import pytest

from eeg_motor.models import MODELS, build_model
from eeg_motor.pipeline import make_inputs, prepare


@pytest.mark.parametrize("name", MODELS)
def test_builds_for_raw_and_de_inputs(name):
    for shape in [(320, 16), (1, 80)]:
        model = build_model(name, shape, 5, size=0.1)
        out = model.predict(np.zeros((2, *shape), dtype=np.float32), verbose=0)
        assert out.shape == (2, 5)
        assert np.allclose(out.sum(axis=1), 1, atol=1e-5)


def test_full_size_matches_the_notebooks():
    lstm = build_model("lstm", (320, 64), 5)
    units = [l.units for l in lstm.layers if hasattr(l, "units")]
    assert units == [128, 128, 128, 256, 512, 256, 64, 5]


@pytest.mark.slow
@pytest.mark.parametrize("name", ["rnn", "lstm", "bilstm"])
def test_learns_on_de_features(name, dataset):
    from eeg_motor.train import fit_and_score
    X, y, groups, _ = dataset
    data, enc = prepare(make_inputs(X, "de"), y, groups, how="run")
    r = fit_and_score(name, data, len(enc.classes_), epochs=60, size=0.5, patience=15)
    assert r["balanced_accuracy"] > 0.35          # chance is 0.20
