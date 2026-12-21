"""Stage 1 · Loading: EDF files, channel names and event labels"""
import numpy as np

from eeg_motor.io import clean_channel_name, find_runs, load_emotiv_csv
from eeg_motor.labels import task_label


def test_finds_runs_by_subject_and_run(data_dir):
    assert len(find_runs(data_dir)) == 8
    files = find_runs(data_dir, subjects=[2], runs=[11, 13])
    assert [f.stem for f in files] == ["S002R11", "S002R13"]


def test_edf_round_trip_keeps_the_signal(loaded, ground_truth):
    eeg, channels, labels, fs = loaded
    assert fs == 160
    assert eeg.shape == ground_truth[0].shape
    # EDF stores 16-bit values: a few nanovolts of rounding at most
    assert np.max(np.abs(eeg - ground_truth[0])) < 0.01


def test_channel_names_are_cleaned():
    assert clean_channel_name("Fc5.") == "FC5"
    assert clean_channel_name("Cz..") == "CZ"


def test_every_sample_gets_its_task(loaded, ground_truth):
    _, _, labels, fs = loaded
    for onset, dur, code in ground_truth[2]:
        middle = int((onset + dur / 2) * fs)
        assert labels[middle] == task_label("R05", code)


def test_event_codes_depend_on_the_run():
    assert task_label("R03", "T1") == "real_left_fist"
    assert task_label("R03", "T2") == "real_right_fist"
    assert task_label("R05", "T1") == "real_both_fists"
    assert task_label("R05", "T2") == "real_both_feet"
    assert task_label("R04", "T1") == "imagined_left_fist"
    assert task_label("R13", "T0") == "rest"


def test_emotiv_csv_is_cleaned(tmp_path):
    csv = tmp_path / "rec.csv"
    csv.write_text("Timestamp,EEG.Counter,EEG.C3,EEG.C4,MOT.Q0,label\n"
                   "0.0,1,1.5,2.5,0.1,Both_Fist\n"
                   "0.1,2,,2.0,0.1,relax\n"
                   "0.2,3,1.0,1.0,0.1,left_fist\n")
    eeg, channels, labels = load_emotiv_csv(csv)
    assert channels == ["C3", "C4"]                   # counter, motion and time dropped
    assert not np.isnan(eeg).any()                    # empty sample filled
    assert labels == ["real_both_fists", "rest", "real_left_fist"]
