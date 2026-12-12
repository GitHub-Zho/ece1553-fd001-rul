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


if __name__ == "__main__":
    plot_results()
