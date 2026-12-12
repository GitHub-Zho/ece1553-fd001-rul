import csv
import os
import tempfile
import numpy as np
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir() + "/ece1553_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import RESULTS, FINAL_SEEDS
from windows import load_inputs


def plot_results():
    val = load_inputs("val", "lstm")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3), layout="constrained")
    colors = ("#235789", "#ba582f", "#32806c")
    for seed, color in zip(FINAL_SEEDS, colors):
        folder = RESULTS / "final" / f"seed_{seed}"
        with (folder / "history.csv").open() as f:
            history = list(csv.DictReader(f))
        rmse = [float(r["RMSE"]) for r in history]
        ax = axes[0]
        ax.plot(range(1,len(rmse)+1), rmse, color=color, label=str(seed))
        best = int(np.argmin(rmse))
        ax.plot(best+1, rmse[best], "o", color=color, ms=4)
        ax = axes[1]
        with (folder / "val_predictions.csv").open() as f:
            rows = list(csv.DictReader(f))
        preds = {(int(r["engine"]),int(r["cycle"])):float(r["pred_RUL"]) for r in rows}
        ax.scatter(val["y_raw"], [preds[tuple(k)] for k in val["keys"]], color=color, s=18, alpha=.65)
    axes[0].set(title="Validation during training", xlabel="Epoch", ylabel="RMSE (cycles)")
    axes[0].legend(title="Seed")
    axes[1].plot([0,210],[0,210], "--", color="0.55", lw=1)
    axes[1].set(title="Best checkpoint per seed", xlabel="Actual remaining cycles", ylabel="Predicted remaining cycles", xlim=(0,210), ylim=(0,210))
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.15)
    fig.savefig(RESULTS / "validation.png", dpi=175)
    plt.close(fig)


def plot_comparison(split, summary, paired, path):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), layout="constrained")
    ax, contrast = axes
    ax.bar([row["model"] for row in summary], [row["RMSE_mean"] for row in summary],
           yerr=[row["RMSE_sd"] for row in summary], capsize=5,
           color=["#718090", "#32806c", "#235789"])
    ax.set(ylabel="RMSE (cycles)", title="Mean and SD across three seeds")
    contrast.axvline(0, ls="--", color="0.55")
    for i, row in enumerate(paired):
        contrast.hlines(i, row["lower_95"], row["upper_95"], lw=2.5, color="#235789")
        contrast.plot(row["delta_RMSE"], i, "o", color="#235789")
    contrast.set_yticks(range(len(paired)), [r["model"] for r in paired])
    contrast.set(ylim=(-.6, 1.6), xlabel="RMSE difference from MLP (cycles)",
                 title="Paired 95% bootstrap intervals")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"FD001 {split} comparison")
    fig.savefig(path, dpi=175)
    plt.close(fig)


def plot_stages(stages):
    selected = [r for r in stages if r["readout"] == "final"]
    labels = ["1–30", "31–125", "126+"]
    bands = ["1-30", "31-125", "126+"]
    fig, axes = plt.subplots(1, 2, figsize=(9.7, 4.3), layout="constrained")
    for ax, metric, title in zip(axes, ("RMSE", "bias"), ("RMSE", "Average prediction minus actual RUL")):
        values = np.array([[r[metric] for r in selected if r["band"] == band] for band in bands])
        means = values.mean(axis=1)
        ax.bar(labels, means, width=.58, color="#d0e2ef")
        for j, seed in enumerate(FINAL_SEEDS):
            ax.scatter(np.arange(3) + (j-1)*.12, values[:, j], s=35,
                       color=("#225c88", "#b05926", "#14715e")[j], label=str(seed), zorder=3)
        ax.set(title=title, ylabel="Cycles", xlabel="Actual remaining cycles")
        ax.axhline(0, color=".45", linewidth=.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(y=.15)
    axes[0].legend(title="Seed", frameon=False, loc="upper left")
    fig.suptitle("FD001 validation engines · LSTM error by remaining life", fontsize=14)
    fig.savefig(RESULTS / "stage_review.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot_results()
