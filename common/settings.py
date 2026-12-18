"""Every number that must be identical across the seven window experiments lives here.

If a value is in this file, no window script can change it. That is what makes the windows comparable:
the ONLY thing that differs between mlp_w01.py ... mlp_w30.py is the window length W.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
# MLP_REDO_RESULTS / MLP_REDO_EPOCHS exist ONLY so the pipeline can be smoke-tested quickly. Leave them unset for real runs.
RESULTS = Path(os.environ.get("MLP_REDO_RESULTS", ROOT / "results"))

# Window lengths asked for by the professor: how many consecutive cycles (ending at the prediction cycle) the MLP sees.
WINDOWS = (1, 5, 10, 15, 20, 25, 30)

# ---------------------------------------------------------------------------------------------------------
# WHY EVERY TRAINING EXAMPLE STARTS AT CYCLE 30 (and runs to the engine's last cycle)
#
# An example "at cycle t" is the last W rows ending at t, i.e. cycles t-W+1 ... t. The largest window is 30,
# so the first cycle where a 30-row window exists without inventing fake (padded) rows is cycle 30.
#
# We use cycle 30 as the first endpoint for ALL windows, not just W = 30, for three reasons:
#   1. Same targets. Every window is trained on exactly the same engines, cycles and remaining-life labels
#      (14,207 examples). The only difference is how many past rows are shown. If W = 1 trained from cycle 1,
#      it would see 29 extra early-life examples that W = 30 can never see, and a difference in error could
#      come from the extra data, not from the window length.
#   2. No padding. Padding a short history with zeros or copies would add a fake signal that grows with W.
#   3. Scoring is possible for every window. The 20 fixed validation cutoffs start at cycle 30 or later and every
#      test engine has at least 31 observed cycles, so a full 30-row window always exists at a scored point.
# The cost: W = 1 throws away cycles 1-29 of each training engine. That is acceptable because early cycles
# have the least informative labels (remaining life is far above the 125 cap there anyway).
#
# "To the end": the last endpoint is the engine's final cycle T (remaining life 0), as in the repo.
# ---------------------------------------------------------------------------------------------------------
FIRST_ENDPOINT = 30

# Sensors kept (NASA sensor numbers). Dropped: the 3 operating settings (FD001 has one condition) and the
# 7 sensors (1, 5, 6, 10, 16, 18, 19): six are exactly constant in the training file and sensor 6 takes only two values. Same list as the repo.
SENSORS = (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)
N_SENSORS = len(SENSORS)

CAP = 125                 # training targets are min(remaining life, 125); scores use true remaining life
SPLIT_SEED = 42           # same engine split as the repo: 80 train / 20 validation
EPOCHS = int(os.environ.get("MLP_REDO_EPOCHS", 80))  # every run trains exactly 80 epochs; the best-validation epoch is kept
BATCH = 256               # natural MLP batching: 256 shuffled examples per update
CLIP_NORM = 5.0           # gradient clipping, same value as the repo, guards against rare unstable steps

# Tuning seeds are DIFFERENT from final seeds on purpose: a configuration is picked partly because it was
# lucky on its tuning seeds; retraining it from scratch on fresh seeds gives an unbiased stability estimate.
TUNE_SEEDS = (1, 2, 3)
FINAL_SEEDS = (42, 43, 44)

BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_SEED = 1553     # same as the repo
