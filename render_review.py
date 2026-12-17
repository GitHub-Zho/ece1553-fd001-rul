"""Regenerate benchmark tables and training curves from frozen FD001 artifacts."""
import argparse
import csv
import json
from pathlib import Path
import statistics

import numpy as np

NAMES = ("mlp_one_cycle", "mlp", "mlp_stride5", "gru", "lstm")
LABELS = {"mlp_one_cycle": "MLP (1 cycle)", "mlp": "MLP (5 cycles)",
          "mlp_stride5": "MLP (5 cycles, stride 5)", "gru": "GRU", "lstm": "LSTM"}
SEEDS = (42, 43, 44)


def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def value(row, *keys):
    for key in keys:
        if key in row:
            return row[key]
    raise KeyError((keys, tuple(row)))


def score(actual, predicted):
    error = predicted - actual
    return (np.sqrt(np.mean(error**2, axis=-1)),
            np.mean(np.abs(error), axis=-1),
            np.sum(np.where(error < 0, np.expm1(-error / 13),
                            np.expm1(error / 10)), axis=-1))


def index_predictions(path):
    result = {}
    for row in csv_rows(path):
        key = (int(value(row, "engine", "engine_id", "unit")),
               int(value(row, "cycle", "endpoint", "cutoff")))
        if key in result:
            raise ValueError(f"Duplicate engine/endpoint: {path} {key}")
        actual = float(value(row, "actual_rul", "true_rul", "y_true", "actual", "rul_true", "true_RUL"))
        pred = float(value(row, "pred_rul", "predicted_rul", "y_pred", "prediction", "pred", "rul_pred", "pred_RUL"))
        if not np.isfinite([actual, pred]).all():
            raise ValueError(f"Non-finite prediction: {path} {key}")
        result[key] = (actual, pred)
    return result


def reference_labels(root):
    manifest = csv_rows(root / "prepared" / "validation_manifest.csv")
    dev_cycles = {int(engine): int(cycle) for engine, cycle in
                  np.loadtxt(root / "raw" / "train_FD001.txt", usecols=(0, 1))}
    if len(manifest) != 20 or len({int(r["engine"]) for r in manifest}) != 20:
        raise ValueError("Expected 20 unique validation engines")
    if any(dev_cycles[int(r["engine"])] != int(r["trajectory_length"]) for r in manifest):
        raise ValueError("Validation trajectory lengths differ from raw data")
    val = {(int(r["engine"]), int(r["cutoff_cycle"])):
           int(r["trajectory_length"]) - int(r["cutoff_cycle"])
           for r in manifest}
    test_rul = np.loadtxt(root / "raw" / "RUL_FD001.txt")
    test_cycles = {int(engine): int(cycle) for engine, cycle in
                   np.loadtxt(root / "raw" / "test_FD001.txt", usecols=(0, 1))}
    test = {(engine, cycle): test_rul[engine - 1]
            for engine, cycle in test_cycles.items()}
    return {"val": val, "test": test}


def generate(root, results, out):
    labels = reference_labels(root)
    lines = ["# Frozen FD001 results", "",
             "Regenerated from the checked-in predictions by `python render_review.py`.",
             "RMSE and MAE are in cycles. NASA score is summed over engines; lower is better.",
             ""]
    histories = {}
    out.mkdir(exist_ok=True, parents=True)
    for split, expected in labels.items():
        ordered = sorted(expected)
        actual = np.array([expected[k] for k in ordered])
        model_preds = []
        lines += [f"## {'Validation' if split == 'val' else 'Official test'}",
                  f"One endpoint per engine, {len(ordered)} engines.", "",
                  "| Model | Seed | RMSE | MAE | NASA score |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for model in NAMES:
            pred_samples = []
            for seed in SEEDS:
                folder = results / model / "final" / f"seed_{seed}"
                index = index_predictions(folder / f"{split}_predictions.csv")
                if set(index) != set(expected) or not all(index[k][0] == expected[k] for k in ordered):
                    raise ValueError(f"Endpoint or label mismatch: {split} {model} {seed}")
                pred = np.array([index[key][1] for key in ordered])
                pred_samples.append(pred)
                lines.append(f"| {LABELS[model]} | {seed} | " +
                             " | ".join(f"{x:.2f}" for x in score(actual, pred)) + " |")
                histories[(model, seed)] = csv_rows(folder / "history.csv")
                if [int(row["epoch"]) for row in histories[(model, seed)]] != list(range(1, 81)):
                    raise ValueError(f"Expected all 80 epochs: {folder}")
            model_preds.append(pred_samples)
        model_preds = np.array(model_preds)
        if split == "test":
            test_actual, test_predictions, test_keys = actual, model_preds, ordered
        lines += ["", "| Model | RMSE (mean ± SD) | MAE (mean ± SD) | NASA (mean ± SD) |",
                  "| --- | ---: | ---: | ---: |"]
        for model, pred in zip(NAMES, model_preds, strict=True):
            metrics = score(actual, pred)
            lines.append(f"| {LABELS[model]} | " +
                         " | ".join(f"{np.mean(x):.2f} ± {np.std(x, ddof=1):.2f}"
                                    for x in metrics) + " |")
        draws = np.random.default_rng(1553).integers(len(ordered), size=(5000, len(ordered)))
        err2 = (model_preds - actual)**2
        rms = np.sqrt(err2[:, :, draws].mean(axis=-1)).mean(axis=1)
        point = np.sqrt(err2.mean(axis=-1)).mean(axis=1)
        lines += ["", "| Pair (first minus second) | Δ RMSE | 95% paired bootstrap interval |",
                  "| --- | ---: | ---: |"]
        for a,b in ((1,0),(2,0),(3,0),(4,0),(2,1),(3,1),(4,1),(4,3),(3,2),(4,2)):
            lo, hi = np.quantile(rms[a]-rms[b], [.025,.975])
            lines.append(f"| {LABELS[NAMES[a]]} − {LABELS[NAMES[b]]} | {point[a]-point[b]:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
        lines += [""]
    lines += ["Bootstrap uses 5,000 resamples of whole engines, pairing the engine indices across all models and seeds. It estimates uncertainty conditional on the fitted runs, not seed-to-seed or split-to-split uncertainty.", ""]
    lines += ["## Training and checkpoint selection", "",
              "| Model | Seed | Best epoch by validation RMSE | Last epoch |",
              "| --- | ---: | ---: | ---: |"]
    for (model, seed), hist in histories.items():
        best = min(hist,key=lambda x:float(value(x,"val_rmse","validation_rmse","validation_RMSE_cycles")))
        lines.append(f"| {LABELS[model]} | {seed} | {best['epoch']} | {hist[-1]['epoch']} |")
    out.mkdir(exist_ok=True, parents=True)
    (out / "fd001-results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (out / "fd001-test-predictions.csv").open("w", newline="") as f:
        columns = ["engine", "last_observed_cycle", "actual_rul"]
        columns += [f"{m}_{suffix}" for m in NAMES
                    for suffix in [*(f"seed_{s}" for s in SEEDS), "mean", "sample_sd"]]
        writer = csv.writer(f)
        writer.writerow(columns)
        for j, ((engine, endpoint), y) in enumerate(zip(test_keys, test_actual, strict=True)):
            row = [engine, endpoint, int(y)]
            for pred in test_predictions:
                v = pred[:, j]
                row += [f"{x:.6f}" for x in (*v, v.mean(), v.std(ddof=1))]
            writer.writerow(row)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(NAMES), figsize=(16.3, 6.4), constrained_layout=True)
    for col, model in enumerate(NAMES):
        for seed, color in zip(SEEDS, ("#245aad", "#9f4219", "#16746a"), strict=True):
            h = histories[(model, seed)]
            epochs = [int(r["epoch"]) for r in h]
            val = [float(value(r, "val_rmse", "validation_rmse","validation_RMSE_cycles")) for r in h]
            train = [float(value(r, "train_mse", "train_loss", "training_mse","train_capped_MSE_cycles_squared")) for r in h]
            axes[0,col].plot(epochs, train, color=color, label=f"Seed {seed}")
            axes[1,col].plot(epochs, val, color=color)
            i = int(np.argmin(val))
            axes[1,col].scatter(epochs[i], val[i], c=color, edgecolors="white", zorder=3)
        axes[0,col].set_title(LABELS[model])
        axes[1,col].set_xlabel("Epoch")
        for ax in axes[:,col]:
            ax.grid(alpha=0.22)
    axes[0,0].set_ylabel("Training loss (logged MSE)")
    axes[1,0].set_ylabel("Uncapped validation RMSE (cycles)")
    axes[0,0].legend(frameon=False)
    fig.suptitle("FD001 training histories · 80 epochs, no early stopping · dots mark validation-best checkpoints")
    fig.savefig(out / "fd001-training-curves.svg", metadata={"Date": None})
    plt.close(fig)
    fig, panels = plt.subplots(2, 3, figsize=(11, 7.2), sharex=True, sharey=True,
                               constrained_layout=True)
    bound_low = min(0, float(test_predictions.mean(axis=1).min()))
    bound_high = max(float(test_actual.max()), float(test_predictions.mean(axis=1).max())) + 5
    for ax, model, preds, color in zip(list(panels.flat)[:len(NAMES)], NAMES, test_predictions,
                                       ("#6c7480", "#a9501c", "#8c3b9d", "#16746a", "#245aad"), strict=True):
        ax.scatter(test_actual, preds.mean(axis=0), c=color, alpha=.72, s=16,
                   linewidths=0)
        ax.plot([bound_low, bound_high], [bound_low, bound_high], "--",
                color="#424b5e", lw=1)
        ax.set(xlim=(bound_low, bound_high), ylim=(bound_low, bound_high), title=LABELS[model])
        ax.grid(alpha=.18)
    panels.flat[-1].axis("off")
    fig.supxlabel("Actual remaining useful life (cycles)")
    fig.supylabel("Mean predicted remaining useful life (cycles)")
    fig.suptitle("FD001 official test · each point is one engine")
    fig.savefig(out / "fd001-test-predictions.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results_full_history"))
    p.add_argument("--out", type=Path, default=Path("docs"))
    a = p.parse_args()
    generate(Path(__file__).resolve().parent, a.results, a.out)
