"""Matched 80-epoch FD001 sensitivity check using published, frozen settings."""
import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np
import torch

from config import FINAL_SEEDS, RAW
from experiment import (MAX_EPOCHS, MODELS, OUTPUT, THREADS, Predictor,
                        bootstrap, development, eval_batch, fit, predict,
                        raw_engines, save_predictions, write_csv, write_json)
from metrics import scores

ABLATION = Path(__file__).resolve().parent / "results_no_patience"
CHECKPOINTS = ("original_best", "no_patience_best", "epoch80")
BASE_COMMIT = "d8f34d73dfbb3f9183379b9eb297be13263886c2"


def read_json(p):
    return json.loads(p.read_text())


def frozen(model):
    return read_json(OUTPUT / model / "frozen.json")


def train(model, seed, out):
    train_items, val, _, _ = development()
    dest = out / model / f"seed_{seed}"
    if (dest / "summary.json").exists():
        raise FileExistsError(f"Output already exists: {dest}")
    chosen = frozen(model)
    fit(model, chosen["width"], chosen["learning_rate"], seed,
        train_items, val, dest, MAX_EPOCHS, patience=None, save_last=True)


def compare_history(baseline, fresh):
    def history(path):
        with path.open(newline="") as f:
            return [[int(r["epoch"]), float(r["train_capped_MSE_cycles_squared"]),
                     float(r["validation_RMSE_cycles"])] for r in csv.DictReader(f)]
    a, b = history(baseline), history(fresh)
    if len(b) != MAX_EPOCHS or [row[0] for row in b] != list(range(1, MAX_EPOCHS + 1)):
        raise ValueError(f"Expected exactly {MAX_EPOCHS} epochs in {fresh}")
    # Same CPU runtime/seeds; allow minor float variation across platforms.
    np.testing.assert_allclose(b[:len(a)], a, atol=1e-4, rtol=1e-6)
    return len(a)


def score(out):
    # Check all models/seeds and verify exact matching historical training
    # prefixes before accessing the official test set for this sensitivity.
    audit = []
    for model in MODELS:
        fr = frozen(model)
        for seed in FINAL_SEEDS:
            original = OUTPUT / model / "final" / f"seed_{seed}"
            dest = out / model / f"seed_{seed}"
            before, now = (read_json(d / "summary.json") for d in (original, dest))
            if (not (dest / "last.pt").is_file() or now["stop_epoch"] != MAX_EPOCHS
                    or now["patience"] is not None or before["seed"] != seed or now["seed"] != seed
                    or any(now[k] != fr[k] or before[k] != fr[k] for k in ("model","width","learning_rate"))):
                raise ValueError(f"Incomplete or unmatched 80-epoch run: {dest}")
            n = compare_history(original / "history.csv", dest / "history.csv")
            audit.append((model, seed, n, before["best_epoch"], now["best_epoch"], now["stop_epoch"]))
    write_csv(out / "prefix_audit.csv",
              ("model", "seed", "original_epochs_matched", "original_best_epoch",
               "no_patience_best_epoch", "no_patience_stop_epoch"), audit)

    _, val, lo, hi = development()
    raw = raw_engines("test")
    truth = np.loadtxt(RAW / "RUL_FD001.txt")
    if truth.shape != (100,) or not np.isfinite(truth).all():
        raise ValueError("Invalid official RUL labels")
    test = [(i, torch.from_numpy(((raw[i] - lo) / (hi - lo)).astype(np.float32)), truth[i-1])
            for i in sorted(raw)]
    rows = []
    predictions = {}
    for split, items in (("val", val), ("test", test)):
        yy = np.array([row[2] for row in items])
        batch = eval_batch(items)
        for model in MODELS:
            fr = frozen(model)
            for seed in FINAL_SEEDS:
                original = OUTPUT / model / "final" / f"seed_{seed}"
                dest = out / model / f"seed_{seed}"
                before, now = (read_json(d / "summary.json") for d in (original, dest))
                for scenario, checkpoint, epoch in (
                    (CHECKPOINTS[0], original / "best.pt", before["best_epoch"]),
                    (CHECKPOINTS[1], dest / "best.pt", now["best_epoch"]),
                    (CHECKPOINTS[2], dest / "last.pt", MAX_EPOCHS),
                ):
                    net = Predictor(model, fr["width"])
                    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
                    pp = predict(net, batch)
                    if scenario == CHECKPOINTS[0]:
                        with (original / f"{split}_predictions.csv").open(newline="") as f:
                            previous = list(csv.DictReader(f))
                        assert [(int(r["engine"]), int(r["cycle"]), float(r["true_RUL"])) for r in previous] == [(i, len(x), float(y)) for i,x,y in items]
                        np.testing.assert_allclose(pp, [float(r["pred_RUL"]) for r in previous], atol=1e-4, rtol=1e-6)
                    elif scenario == CHECKPOINTS[1]:
                        save_predictions(dest / f"{split}_predictions.csv", items, pp)
                    else:
                        save_predictions(dest / f"epoch80_predictions_{split}.csv", items, pp)
                    rows.append(dict(model=model, seed=seed, split=split, checkpoint=scenario,
                                     epoch=epoch, **scores(yy, pp)))
                    predictions[(model, seed, split, scenario)] = pp
    write_csv(out / "per_seed.csv", ("model","seed","split","checkpoint","epoch","MAE","RMSE","NASA"),
              (r.values() for r in rows))
    ag, comparisons = {}, {}
    for split, items in (("val", val), ("test", test)):
        yy = np.array([row[2] for row in items])
        ag[split], comparisons[split] = {}, {}
        for model in MODELS:
            ag[split][model] = {}
            for scenario in CHECKPOINTS:
                ss = [r for r in rows if r["split"] == split and r["model"] == model and r["checkpoint"] == scenario]
                ag[split][model][scenario] = {
                    metric: dict(mean=float(np.mean([r[metric] for r in ss])),
                                 sd=float(np.std([r[metric] for r in ss], ddof=1)))
                    for metric in ("MAE", "RMSE", "NASA")}
                if scenario == CHECKPOINTS[0]:
                    continue
                a, b = (np.array([predictions[(model, seed, split, scenario_i)] for seed in FINAL_SEEDS])
                        for scenario_i in (scenario, CHECKPOINTS[0]))
                comparisons[split][f"{model}_{scenario}_minus_original_best"] = bootstrap(yy, a, b)
        for scenario in CHECKPOINTS:
            a, b = (np.array([predictions[(model_i, seed, split, scenario)] for seed in FINAL_SEEDS])
                    for model_i in ("lstm", "gru"))
            comparisons[split][f"lstm_minus_gru_{scenario}"] = bootstrap(yy, a, b)
    write_json(out / "aggregate.json", dict(
        baseline_commit=BASE_COMMIT, numpy=np.__version__, torch=torch.__version__,
        python=platform.python_version(), seeds=FINAL_SEEDS, epochs=MAX_EPOCHS,
        metrics=ag, paired_bootstrap_RMSE=comparisons))
    for split in ag:
        for model, variants in ag[split].items():
            print(split, model, [(k, round(v["RMSE"]["mean"], 3)) for k,v in variants.items()])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ABLATION)
    sub = p.add_subparsers(dest="action", required=True)
    t = sub.add_parser("train")
    t.add_argument("model", choices=MODELS)
    t.add_argument("seed", type=int, choices=FINAL_SEEDS)
    sub.add_parser("score")
    a = p.parse_args()
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    if a.action == "train":
        train(a.model, a.seed, a.output)
    else:
        score(a.output)


if __name__ == "__main__":
    main()
