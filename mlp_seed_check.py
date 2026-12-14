"""Validation-only sensitivity analysis for the MLP baseline.

Run python mlp_seed_check.py after freezing the MLP. The three experiments
compare seeds 42–51, patience 30 and 50, and the Adam reference configuration.
All outputs go to results/mlp_side/. See MLP_RESULTS.md for interpretation.
"""
import csv
import json

import numpy as np

import mlp
from config import RESULTS, FINAL_SEEDS

SIDE = RESULTS / "mlp_side"
FROZEN = json.loads((mlp.MLP_RESULTS / "frozen.json").read_text())["trial"]
ADAM_BEST = 3  # best Adam trial from tuning (val RMSE 36.18)


def run(label, trial, seed, patience):
    """One validation-only training run using mlp.train unchanged, except for patience."""
    folder = SIDE / f"{label}_p{patience}" / f"seed_{seed}"
    mlp.train(trial, seed, folder, predict=False, patience=patience)
    s = json.loads((folder / "summary.json").read_text())
    return dict(experiment=label, trial=trial, patience=patience, seed=seed, epochs=s["epochs"],
                best_epoch=s["best_epoch"], val_MAE=s["MAE"], val_RMSE=s["RMSE"], val_NASA=s["NASA"],
                train_MSE_at_best=s["train_MSE"], seconds=s["seconds"])


def main():
    SIDE.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(42, 52):                                   # A
        rows.append(run("A_frozen_seed_spread", FROZEN, seed, 10))
    for patience in (30, 50):                                    # B
        for seed in FINAL_SEEDS:
            rows.append(run("B_frozen_longer_patience", FROZEN, seed, patience))
    for seed in FINAL_SEEDS:                                     # C
        rows.append(run("C_adam_reference", ADAM_BEST, seed, 10))
    with (SIDE / "seed_check.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

    print("\nexperiment                  patience  seeds  mean val RMSE  SD     worst")
    for key in dict.fromkeys((r["experiment"], r["patience"]) for r in rows):
        r = [x["val_RMSE"] for x in rows if (x["experiment"], x["patience"]) == key]
        print(f"{key[0]:28s}{key[1]:<10d}{len(r):<7d}{np.mean(r):<15.2f}{np.std(r, ddof=1):<7.2f}{max(r):.2f}")
    plot(rows)


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = list(dict.fromkeys((r["experiment"], r["patience"]) for r in rows))
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, key in enumerate(groups):
        vals = [r for r in rows if (r["experiment"], r["patience"]) == key]
        ax.scatter([i] * len(vals), [v["val_RMSE"] for v in vals], alpha=.8)
        for v in vals:
            if v["seed"] == 43:
                ax.annotate("seed 43", (i, v["val_RMSE"]), xytext=(6, 0), textcoords="offset points", fontsize=8)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{k[0].split('_', 1)[1]}\npatience {k[1]}" for k in groups], fontsize=7)
    ax.set_ylabel("validation RMSE (cycles)")
    ax.set_title("MLP seed check (validation only, side experiment)")
    fig.tight_layout()
    fig.savefig(SIDE / "seed_check.png", dpi=150)


if __name__ == "__main__":
    main()
