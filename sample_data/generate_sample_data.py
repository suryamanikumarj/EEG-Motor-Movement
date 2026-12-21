"""Re-create the synthetic sample recordings in this folder.

    python sample_data/generate_sample_data.py

Two subjects, executed-movement runs R03, R05, R11 and R13, in the same EDF
format as the PhysioNet download. See eeg_motor/synthetic.py for what is
simulated.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eeg_motor.synthetic import write_subject  # noqa: E402

if __name__ == "__main__":
    here = Path(__file__).parent
    for subject in (1, 2):
        for p in write_subject(here, subject=subject, runs=(3, 5, 11, 13), n_trials=12):
            print("wrote", p.relative_to(here))
