# EEG Motor Movement Classification

[![tests](https://github.com/suryamanikumarj/EEG-Motor-Movement/actions/workflows/tests.yml/badge.svg)](https://github.com/suryamanikumarj/EEG-Motor-Movement/actions/workflows/tests.yml)

Which movement is a person making, read only from their EEG? This project
classifies five tasks (**rest, left fist, right fist, both fists, both feet**)
with recurrent networks. It is the basis of a brain-computer interface, for
example to control a prosthesis or a wheelchair.

Project group, Summer 2025, Signal and System Theory group, Paderborn University.

![Pipeline on sample data](docs/assets/pipeline.gif)

*The pipeline on synthetic sample data: the raw signal is filtered, ICA removes
the eye blinks, the recording is cut into 2 s windows, and the alpha-band entropy
drops over the motor cortex opposite the moving hand (C3 for the right fist,
C4 for the left, Cz for the feet).*

## Pipeline

```
PhysioNet EDF (64 ch, 160 Hz)            Emotiv EPOC Flex CSV (29 ch, 128 Hz)
        │  io.load_edf                            │  io.load_emotiv_csv
        ▼                                         ▼
  bandpass 0.4-60 Hz + 50 Hz notch      filtering.py   zero-phase, no time shift
        ▼
  FastICA, blink/muscle components out   ica.py         kurtosis and 30-80 Hz power rule
        ▼
  2 s windows, 50 % overlap              segmentation.py never across a task change
        ▼
  raw windows (320 × ch)   or   differential entropy, 5 bands × ch   features.py
        ▼
  split → balance → scale                data.py        balance and scale on training data only
        ▼
  RNN · LSTM · Bi-LSTM                   models.py      the architectures from our notebooks
        ▼
  accuracy, balanced accuracy, confusion matrix          train.py
```

## My part

The project was a team of five. I built:

- the **preprocessing pipeline**: EDF extraction, event labelling (T0/T1/T2 → task, per run), bandpass and notch filtering, ICA artifact removal with automatic component selection, before/after plots
- the **segmentation**: event-aware 2 s windows that never mix two tasks
- the **RNN, LSTM and Bi-LSTM classifiers**, on raw EEG and on differential-entropy features, for one subject, three subjects and our own Emotiv recordings

My teammates built the EEGNet variants, CNN-Transformer, DNN, GNN, SVM and kNN models. They are not in this repository.

## Results

Test accuracy on five classes, as reported in the project. Every number comes from one of
my notebooks in [`notebooks/`](notebooks/), where the training curves and confusion matrices are saved.

| Model | PhysioNet, 1 subject, raw | PhysioNet, 3 subjects, raw | PhysioNet, DE features | Emotiv, 3 subjects, raw |
|---|---|---|---|---|
| RNN | 24.6 % | 23.7 % | 58.2 % | – |
| LSTM | 71.6 % | **78.3 %** | 68.5 % | 64.2 % |
| Bi-LSTM | 56.7 % | 68.1 % | **69.0 %** | **73.4 %** |

Chance level is 20 %. A plain RNN stays at chance on raw EEG: it cannot hold
information over 320 time steps. The gated LSTM and Bi-LSTM can, and the
DE features lift the RNN from 24 % to 58 %, because they already
summarise each window. The 78.3 % run was saved only as a figure
([confusion matrix](docs/assets/lstm_three_subjects_confusion.png)).

### How to read these numbers

Looking back at the notebooks, these numbers are **optimistic**:

1. **Overlapping windows were split at random.** Neighbouring windows share half
   their samples, so most test windows had a near-copy in training.
2. **Balancing came before splitting.** Motion classes were oversampled with
   replacement, so some test windows were exact duplicates of training windows.
3. **The scaler was fitted on all data**, test windows included.

This repository fixes all three. `data.py` splits first, then balances and scales
using only the training part, and offers three splits:

| `--split` | What is held out | What the score means |
|---|---|---|
| `window` | random windows (the notebook way) | upper bound, leaks between neighbours |
| `run` | whole runs R11 and R13 | new recording of a known person |
| `subject` | one whole subject | a person the model has never seen |

The test suite checks that the `run` and `subject` splits keep every test sample out of training.

## Run it

```bash
pip install -r requirements.txt

# the sample data in this repository (synthetic, two subjects)
python -m eeg_motor.pipeline --data sample_data --subjects 1 2 --model all --inputs de --split run

# the same, with a window that shows every step while it runs
python -m eeg_motor.pipeline --data sample_data --subjects 1 2 --model all --inputs de --live

# real data: download PhysioNet EEGMMIDB into data/physionet/
#   https://physionet.org/content/eegmmidb/1.0.0/
python -m eeg_motor.pipeline --data data/physionet --subjects 1 2 3 --model lstm --inputs raw --split run --epochs 64
```

Results (scores as JSON, one confusion matrix per model) go to `results/`.

**Live mode.** With `--live` a window animates the pipeline as it runs: the first
run is filtered and cleaned on screen, every 2 s window is marked as kept or
dropped, the alpha entropy over C3, Cz and C4 appears task by task, and the
validation accuracy of each model is drawn after every epoch. A snapshot is
saved as `results/live_view.png`. Without a display the window is skipped.

![Live mode recording](docs/assets/live_mode.gif)

*Recorded with `python demo/live_recording.py` on the sample data.*
Only the executed-movement runs (R03, R05, R07, R09, R11, R13) are used.

**Where to put files**

```
data/physionet/S001/S001R03.edf ...   PhysioNet download (any folder depth works)
data/emotiv/*.csv                      our own recordings, never committed
```

## Tests

```bash
pytest                    # all 42 tests, about 3 minutes
pytest -m "not slow"      # without network training, under a minute
pytest --save-figures     # also writes stage figures to tests/figures/
pytest --live             # opens the live window during the end-to-end test
```

The tests run on synthetic recordings (`eeg_motor/synthetic.py`) that have the
same format and the same physiology as the real data: a mu rhythm over the motor
cortex that weakens during movement, plus drift, 50 Hz hum and eye blinks.
They are grouped by pipeline stage, and the output shows a header for each stage:

```
──────── Stage 1 · Loading: EDF files, channel names and event labels ────────
──────── Stage 2 · Filtering: 0.4-60 Hz bandpass and 50 Hz notch ─────────────
──────── Stage 3 · ICA: eye blinks removed, motor rhythm kept ────────────────
──────── Stage 4 · Segmentation: 2 s windows, never across a task change ─────
──────── Stage 5 · Features: differential entropy shows the mu-rhythm drop ───
──────── Stage 6 · Splits: no test window leaks into training ────────────────
──────── Stage 7 · Models: RNN, LSTM and Bi-LSTM build, train and beat chance ─
──────── Stage 8 · End to end: the command-line pipeline on EDF files ────────
```

GitHub Actions runs them on every push.

## Repository

```
eeg_motor/        the pipeline as a Python package
  config.py       sampling rate, filter settings, bands, classes, run numbers
  io.py           PhysioNet EDF and Emotiv CSV loading
  labels.py       T0/T1/T2 + run number -> task name
  filtering.py    bandpass and notch
  ica.py          FastICA with automatic artifact detection
  segmentation.py 2 s windows
  features.py     differential entropy per band and channel
  data.py         splits, balancing, scaling
  models.py       RNN, LSTM, Bi-LSTM (+ the smaller Emotiv variants)
  train.py        training with early stopping, test scores
  pipeline.py     command line
  live.py         live window (--live)
  synthetic.py    sample-data generator
notebooks/        my original experiments, with their outputs
tests/            one file per pipeline stage
sample_data/      two synthetic subjects as EDF files
demo/             script for the animation above
```

## Data and privacy

No real recordings are in this repository. PhysioNet EEGMMIDB is public
(Schalk et al., 2004, BCI2000). Our Emotiv recordings are personal data from
team members and stay private; the notebooks refer to them as `subject_1.csv` to `subject_3.csv`.

## Credits

Team project of five students in the Signal and System Theory group,
Paderborn University (Prof. Dr. Peter Schreier), supervised by
Dr.-Ing. Mohammad Soleymani. This repository contains only my part.
The package, tests, live view and fixed splits were written in 2026 from my project code and notebooks.
