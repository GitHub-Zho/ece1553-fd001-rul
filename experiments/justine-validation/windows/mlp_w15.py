"""MLP baseline, input window W = 15 cycles.

The ONLY thing specific to this file is the window length. Data, search space, training rules, seeds and
selection are shared (common/), so all seven window scripts are comparable by construction.

    python windows/mlp_w15.py tune     # 15 configs x 3 tuning seeds
    python windows/mlp_w15.py freeze   # pick lowest mean dense-validation RMSE
    python windows/mlp_w15.py final    # refit with seeds 42, 43, 44; score the test set once
    python windows/mlp_w15.py          # all three, in order
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.runner import run_window  # noqa: E402

WINDOW = 15

if __name__ == "__main__":
    run_window(WINDOW)
