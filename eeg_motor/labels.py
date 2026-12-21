"""Turn PhysioNet event codes (T0/T1/T2) into task names.

T0 is always rest. T1 and T2 mean different movements depending on the run:
in left/right runs T1 is the left fist and T2 the right fist, in fists/feet
runs T1 is both fists and T2 both feet.
"""
from .config import EXECUTED_RUNS, FISTS_FEET_RUNS, LEFT_RIGHT_RUNS


def run_number(run_id):
    """'R04' -> 4, 'S001R04' -> 4, 4 -> 4."""
    if isinstance(run_id, int):
        return run_id
    return int(str(run_id).upper().split("R")[-1])


def task_label(run_id, code):
    """Map one event code of one run to a task name, e.g. ('R03', 'T1') -> 'real_left_fist'."""
    run = run_number(run_id)
    code = str(code).strip()
    if code == "T0":
        return "rest"
    kind = "real" if run in EXECUTED_RUNS else "imagined"
    if run in LEFT_RIGHT_RUNS:
        return {"T1": f"{kind}_left_fist", "T2": f"{kind}_right_fist"}.get(code, "unknown")
    if run in FISTS_FEET_RUNS:
        return {"T1": f"{kind}_both_fists", "T2": f"{kind}_both_feet"}.get(code, "unknown")
    return "unknown"


def label_samples(n_samples, fs, annotations, run_id):
    """Per-sample task labels from (onset_s, duration_s, code) annotations.

    Samples not covered by any annotation get None.
    """
    labels = [None] * n_samples
    for onset, duration, code in annotations:
        start = int(round(onset * fs))
        stop = min(n_samples, int(round((onset + duration) * fs)))
        name = task_label(run_id, code)
        for i in range(max(start, 0), stop):
            labels[i] = name
    return labels
