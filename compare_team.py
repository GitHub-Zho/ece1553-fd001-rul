"""Build the final table once all nine frozen prediction files have arrived."""
import argparse
import csv
from pathlib import Path
import numpy as np
from config import RESULTS, FINAL_SEEDS
from evaluate import evaluate


def compare(split):
    jobs = []
    for model in ("MLP", "GRU", "LSTM"):
        for seed in FINAL_SEEDS:
            root = RESULTS / ("final" if model == "LSTM" else model.lower())
            jobs.append((model, seed, root / f"seed_{seed}" / f"{split}_predictions.csv"))
    missing = [str(path.relative_to(RESULTS.parent)) for _, _, path in jobs if not path.is_file()]
    if missing:
        raise SystemExit("Missing prediction files:\n" + "\n".join(missing))
    records = [dict(model=m, seed=s, **evaluate(split, path)) for m, s, path in jobs]
    summary = []
    for model in ("MLP", "GRU", "LSTM"):
        row = dict(model=model, split=split)
        for metric in ("MAE", "RMSE", "NASA"):
            values = [r[metric] for r in records if r["model"] == model]
            row[metric + "_mean"] = float(np.mean(values))
            row[metric + "_sd"] = float(np.std(values, ddof=1))
        summary.append(row)
    for name, rows in (("per_seed", records), ("summary", summary)):
        with (RESULTS / f"comparison_{split}_{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["val", "test"])
    compare(p.parse_args().split)
