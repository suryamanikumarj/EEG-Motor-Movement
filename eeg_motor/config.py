"""Settings shared by every stage of the pipeline."""

# PhysioNet EEG Motor Movement/Imagery dataset: 64 channels at 160 Hz
FS = 160

# Filtering (zero-phase, see filtering.py)
BANDPASS = (0.4, 60.0)   # Hz
BANDPASS_ORDER = 2
NOTCH_FREQ = 50.0        # power line in Europe
NOTCH_Q = 30.0

# ICA: a component counts as an artifact if its kurtosis is extreme (blinks)
# or if 30-80 Hz power dominates 1-15 Hz power (muscle)
ICA_KURTOSIS_RANGE = (1.0, 10.0)
ICA_HF_LF_RATIO = 2.0
EYE_CHANNELS = ("Fp1", "Fp2", "Fpz", "AF7", "AF8")

# Segmentation: 2 s windows, 1 s step (50 % overlap), never across a task boundary
WIN_SEC = 2.0
STEP_SEC = 1.0

# Differential-entropy bands (Hz)
BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 45),
}

# The five classes of executed (real) movement
CLASSES = ["rest", "real_left_fist", "real_right_fist", "real_both_fists", "real_both_feet"]

# PhysioNet runs. R01/R02 are baselines (eyes open/closed).
#   3, 7, 11  executed left/right fist      4, 8, 12  imagined left/right fist
#   5, 9, 13  executed both fists/feet      6, 10, 14 imagined both fists/feet
LEFT_RIGHT_RUNS = {3, 4, 7, 8, 11, 12}
FISTS_FEET_RUNS = {5, 6, 9, 10, 13, 14}
EXECUTED_RUNS = {3, 5, 7, 9, 11, 13}
