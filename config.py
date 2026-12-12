from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
PREPARED = ROOT / "prepared"
RESULTS = ROOT / "results"
SENSORS = (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)
WINDOW = 30
CAP = 125
SPLIT_SEED = 42
CUTOFF_SEED = 1553
FINAL_SEEDS = (42, 43, 44)
# One full pass over every eligible training endpoint per epoch.
BATCH = 256
MAX_EPOCHS = 100
PATIENCE = 10
TRIALS = [(h, lr) for h in (8, 16) for lr in (.001, .002, .003, .005, .008)]
