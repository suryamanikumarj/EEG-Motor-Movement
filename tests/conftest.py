"""Shared fixtures: synthetic PhysioNet-style runs, pushed through the pipeline stage by stage.

Run all tests:            pytest
Also save stage figures:  pytest --save-figures      (written to tests/figures/)
Skip the slow ones:       pytest -m "not slow"
Watch it run:             pytest --live          (opens the live pipeline window)
"""
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import sys  # noqa: E402

import matplotlib  # noqa: E402

if "--live" not in sys.argv:
    matplotlib.use("Agg")  # headless unless the live window was requested

import pytest  # noqa: E402

from eeg_motor.filtering import filter_eeg  # noqa: E402
from eeg_motor.ica import remove_artifacts  # noqa: E402
from eeg_motor.io import find_runs, load_edf  # noqa: E402
from eeg_motor.pipeline import build_dataset  # noqa: E402
from eeg_motor.segmentation import segment  # noqa: E402
from eeg_motor.synthetic import make_run, write_subject  # noqa: E402

FIG_DIR = Path(__file__).parent / "figures"


def pytest_addoption(parser):
    parser.addoption("--save-figures", action="store_true",
                     help="save a figure for each pipeline stage to tests/figures/")
    parser.addoption("--live", action="store_true",
                     help="end-to-end test opens the live window that animates every stage")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: trains neural networks (a minute or two)")


# --- Stage banners -----------------------------------------------------------------
# A header is printed whenever pytest reaches the next pipeline stage, so the
# test run reads like the pipeline itself.
_state = {"config": None, "module": None}
_docs_key = pytest.StashKey[dict]()


def pytest_sessionstart(session):
    _state["config"] = session.config


def pytest_itemcollected(item):
    item.config.stash.setdefault(_docs_key, {})[item.nodeid.split("::")[0]] = item.module.__doc__


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_logstart(nodeid, location):
    module = nodeid.split("::")[0]
    config = _state["config"]
    if module == _state["module"] or config is None:
        return
    _state["module"] = module
    doc = config.stash.get(_docs_key, {}).get(module)
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    if reporter and doc:
        reporter.ensure_newline()
        reporter.write_sep("─", doc.strip().splitlines()[0], cyan=True, bold=True)


# --- Data fixtures -------------------------------------------------------------------
@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    """Two synthetic subjects, runs R03 R05 R11 R13, written as EDF files."""
    root = tmp_path_factory.mktemp("physionet")
    for subject in (1, 2):
        write_subject(root, subject=subject, runs=(3, 5, 11, 13), n_trials=12)
    return root


@pytest.fixture(scope="session")
def ground_truth():
    """(eeg_with_artifacts, channels, annotations, clean_eeg) for run R05, before any file I/O."""
    return make_run(5, n_trials=12, seed=17)


@pytest.fixture(scope="session")
def run_file(data_dir):
    return find_runs(data_dir, subjects=[1], runs=[5])[0]


@pytest.fixture(scope="session")
def loaded(run_file):
    return load_edf(run_file)          # eeg, channels, labels, fs


@pytest.fixture(scope="session")
def filtered(loaded):
    eeg, _, _, fs = loaded
    return filter_eeg(eeg, fs)


@pytest.fixture(scope="session")
def cleaned(filtered, loaded):
    return remove_artifacts(filtered, loaded[3])   # (eeg, removed)


@pytest.fixture(scope="session")
def windows(cleaned, loaded):
    return segment(cleaned[0], loaded[2], loaded[3])


@pytest.fixture(scope="session")
def dataset(data_dir):
    files = find_runs(data_dir, subjects=[1, 2])
    return build_dataset(files, log=lambda *a: None)   # X, y, groups, infos


@pytest.fixture(scope="session")
def figure_dir(request):
    if not request.config.getoption("--save-figures"):
        return None
    FIG_DIR.mkdir(exist_ok=True)
    return FIG_DIR
