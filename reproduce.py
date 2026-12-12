"""Retrain the ten configurations and the three final seeds in order."""
from config import FINAL_SEEDS, RESULTS, TRIALS
from lstm import freeze, train, tune_one
from predict_lstm import export
from data import prepare
from verify import verify
from plots import plot_results
import json


if __name__ == "__main__":
    prepare()
    verify()
    for trial in range(len(TRIALS)):
        tune_one(trial)
    freeze()
    best = json.loads((RESULTS / "frozen.json").read_text())
    for seed in FINAL_SEEDS:
        train(best["trial"], seed, RESULTS / "final" / f"seed_{seed}")
    export()
    plot_results()
