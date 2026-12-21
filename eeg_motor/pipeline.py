"""Run the whole pipeline on PhysioNet EDF files.

    python -m eeg_motor.pipeline --data path/to/physionet --subjects 1 2 3 \
        --model lstm --inputs raw --split run --epochs 30

Stages: load EDF -> bandpass + notch -> ICA -> 2 s windows -> (DE features)
        -> split -> balance + scale -> RNN / LSTM / Bi-LSTM -> test scores
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .config import CLASSES, EXECUTED_RUNS, FS
from .data import ChannelScaler, balance, encode, split
from .features import differential_entropy
from .filtering import filter_eeg
from .ica import remove_artifacts
from .io import find_runs, load_edf
from .labels import run_number
from .segmentation import segment


def preprocess_run(path, use_ica=True):
    """One EDF run -> (windows, labels, info dict)."""
    eeg, channels, labels, fs = load_edf(path)
    filtered = filter_eeg(eeg, fs)
    cleaned, removed = remove_artifacts(filtered, fs) if use_ica else (filtered, [])
    X, y = segment(cleaned, labels, fs, keep=set(CLASSES))
    info = {"file": Path(path).name, "channels": channels, "fs": fs,
            "ica_removed": removed, "windows": len(y)}
    return X, y, info, (eeg, filtered, cleaned)


def build_dataset(files, use_ica=True, log=print):
    """Windows from many runs plus the subject and run of each window."""
    Xs, ys, subj, runs, infos = [], [], [], [], []
    for f in files:
        X, y, info, _ = preprocess_run(f, use_ica)
        stem = Path(f).stem.upper()
        Xs.append(X)
        ys.append(y)
        subj += [int(stem[1:4])] * len(y)
        runs += [run_number(stem)] * len(y)
        infos.append(info)
        log(f"  {info['file']}: {info['windows']} windows, "
            f"ICA removed {len(info['ica_removed'])} components")
    X = np.concatenate(Xs)
    y = np.concatenate(ys)
    return X, y, {"subject": np.array(subj), "run": np.array(runs)}, infos


def make_inputs(X, how, fs=FS):
    """'raw' keeps (n, 320, ch); 'de' gives (n, 1, 5*ch) as in our notebooks."""
    if how == "raw":
        return X
    if how == "de":
        return differential_entropy(X, fs)[:, None, :]
    raise ValueError(how)


def prepare(X, y_names, groups, how="run", seed=42):
    """Split first, then balance and scale using the training part only."""
    y, enc = encode(y_names)
    tr, va, te = split(y, groups, how=how, seed=seed)
    rest = int(enc.transform(["rest"])[0])
    X_tr, y_tr = balance(X[tr], y[tr], rest_class=rest, seed=seed)
    scaler = ChannelScaler().fit(X_tr)
    return {"X_train": scaler.transform(X_tr), "y_train": y_tr,
            "X_val": scaler.transform(X[va]), "y_val": y[va],
            "X_test": scaler.transform(X[te]), "y_test": y[te]}, enc


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", required=True, help="folder with PhysioNet .edf files")
    p.add_argument("--subjects", type=int, nargs="+", default=[1])
    p.add_argument("--model", default="lstm", choices=["rnn", "lstm", "bilstm", "all"])
    p.add_argument("--inputs", default="raw", choices=["raw", "de"])
    p.add_argument("--split", default="run", choices=["window", "run", "subject"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--size", type=float, default=1.0, help="scale all layer sizes")
    p.add_argument("--no-ica", action="store_true")
    p.add_argument("--out", default="results")
    a = p.parse_args(argv)

    from .plots import confusion_figure
    from .train import fit_and_score

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = find_runs(a.data, subjects=a.subjects, runs=EXECUTED_RUNS)
    if not files:
        raise SystemExit(f"no executed-movement runs found in {a.data}")
    print(f"1/4  preprocessing {len(files)} runs")
    X, y_names, groups, _ = build_dataset(files, use_ica=not a.no_ica)
    print(f"2/4  {len(y_names)} windows, inputs = {a.inputs}, split = {a.split}")
    data, enc = prepare(make_inputs(X, a.inputs), y_names, groups, how=a.split)
    names = ["rnn", "lstm", "bilstm"] if a.model == "all" else [a.model]
    results = []
    for name in names:
        print(f"3/4  training {name}")
        r = fit_and_score(name, data, len(enc.classes_), epochs=a.epochs, size=a.size, verbose=2)
        print(f"     test accuracy {r['accuracy']:.1%}, balanced {r['balanced_accuracy']:.1%}")
        confusion_figure(r["confusion"], list(enc.classes_),
                         f"{name}, {a.inputs}, {a.split} split", out / f"confusion_{name}.png")
        results.append({k: v for k, v in r.items() if k != "history"})
    (out / "results.json").write_text(json.dumps(
        {"args": vars(a), "classes": list(enc.classes_), "results": results}, indent=2))
    print(f"4/4  results written to {out}/")
    return results


if __name__ == "__main__":
    main()
