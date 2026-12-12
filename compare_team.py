"""Compare all frozen prediction files on identical engines and endpoints."""
import argparse
import csv
import json

import numpy as np

from config import RESULTS, FINAL_SEEDS
from evaluate import read_predictions, reference_data
from metrics import scores

MODELS = ("MLP", "GRU", "LSTM")


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run_info(folder):
    path = folder / "summary.json"
    if not path.exists():
        return dict(train_time="", params="", epochs="", seconds_per_epoch="")
    summary = json.loads(path.read_text())
    seconds = summary.get("seconds", summary.get("train_time", ""))
    epochs = summary.get("epochs", "")
    speed = float(seconds) / int(epochs) if seconds != "" and epochs else ""
    return dict(train_time=seconds, params=summary.get("params", ""), epochs=epochs,
                seconds_per_epoch=speed)


def paired_rmse(truth, predictions):
    """Resample engines in pairs, retaining all matched seeds for each sampled engine."""
    rng = np.random.default_rng(1553)
    draws = rng.integers(len(truth), size=(5000, len(truth)))
    sampled, observed = {}, {}
    for model, values in predictions.items():
        squared = (np.asarray(values) - truth)**2
        sampled[model] = np.sqrt(squared[:, draws].mean(axis=2)).mean(axis=0)
        observed[model] = np.sqrt(squared.mean(axis=1)).mean()
    rows = []
    for model in ("GRU", "LSTM"):
        lower, upper = np.percentile(sampled[model] - sampled["MLP"], [2.5, 97.5])
        rows.append(dict(model=model, baseline="MLP", delta_RMSE=observed[model] - observed["MLP"],
                         lower_95=lower, upper_95=upper))
    return rows


def compare(split):
    jobs = []
    for model in MODELS:
        root = RESULTS / ("final" if model == "LSTM" else model.lower())
        for seed in FINAL_SEEDS:
            jobs.append((model, seed, root / f"seed_{seed}" / f"{split}_predictions.csv"))
    missing = [str(path.relative_to(RESULTS.parent)) for _, _, path in jobs if not path.is_file()]
    if missing:
        raise SystemExit("Missing prediction files:\n" + "\n".join(missing))

    predictions = {model: [] for model in MODELS}
    metadata = {}
    for model, seed, path in jobs:
        predictions[model].append(read_predictions(split, path))
        metadata[model, seed] = run_info(path.parent)
    # Read the labels only after every submission has passed the key and value checks.
    truth = reference_data(split)
    records, summary = [], []
    for model in MODELS:
        runs = []
        for seed, pred in zip(FINAL_SEEDS, predictions[model]):
            runs.append(dict(model=model, seed=seed, **scores(truth, pred), **metadata[model, seed]))
        records.extend(runs)
        row = dict(model=model, split=split)
        for metric in ("MAE", "RMSE", "NASA", "train_time", "seconds_per_epoch"):
            values = [r[metric] for r in runs]
            complete = all(value != "" for value in values)
            row[metric + "_mean"] = np.mean(values) if complete else ""
            row[metric + "_sd"] = np.std(values, ddof=1) if complete else ""
        counts = {r["params"] for r in runs}
        row["params"] = runs[0]["params"] if len(counts) == 1 else ""
        summary.append(row)
    paired = paired_rmse(truth, predictions)
    for name, rows in (("per_seed", records), ("summary", summary), ("paired", paired)):
        write_rows(RESULTS / f"comparison_{split}_{name}.csv", rows)
    from plots import plot_comparison
    plot_comparison(split, summary, paired, RESULTS / f"comparison_{split}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["val", "test"])
    compare(parser.parse_args().split)
