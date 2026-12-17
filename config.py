"""Shared FD001 settings for the active experiment."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
SENSORS = (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)
CAP = 125
SPLIT_SEED = 42
CUTOFF_SEED = 1553
FINAL_SEEDS = (42, 43, 44)
