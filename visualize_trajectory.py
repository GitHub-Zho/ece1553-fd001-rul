"""Retrospective FD001 validation trajectory: aligned RUL traces every five cycles."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiment import (CAP, FINAL_SEEDS, MIN_CYCLE, MODELS, OUTPUT,
                        Predictor, development, raw_engines)

LABELS = {"mlp_one_cycle": "MLP (1 cycle)", "mlp": "MLP (5 cycles)", "mlp_stride5": "MLP (5 cycles, stride 5)",
          "gru": "GRU (full history)", "lstm": "LSTM (full history)"}


def run(engine, results, out):
    torch.set_num_threads(1)
    _, validation, lo, hi = development()
    vals = {row[0]: len(row[1]) for row in validation}
    if engine not in vals:
        raise ValueError("Choose a held-out development engine for this diagnostic")
    raw = raw_engines("train")[engine]
    end = len(raw)
    cut = vals[engine]
    observed = torch.from_numpy(((raw - lo) / (hi - lo)).astype(np.float32))
    cycles = np.asarray(sorted({*range(MIN_CYCLE, end + 1, 5), cut, end}))
    truth = end - cycles
    models = [m for m in LABELS if m in MODELS or (results / m / "frozen.json").exists()]
    predictions = {}
    for model in models:
        folder = results / model
        width = json.loads((folder / "frozen.json").read_text())["width"]
        ys = []
        for seed in FINAL_SEEDS:
            model_kind = model
            net = Predictor(model_kind, width).eval()
            net.load_state_dict(torch.load(folder / "final" / f"seed_{seed}" / "best.pt",
                                           map_location="cpu", weights_only=True))
            with torch.inference_mode():
                ys.append((net(observed[None, ...])[0, cycles - 1] * CAP).numpy())
        predictions[model] = np.asarray(ys)

    out.mkdir(parents=True, exist_ok=True)
    stem = f"fd001-validation-engine-{engine}"
    with (out / f"{stem}.csv").open("w", newline="") as f:
        columns = ["cycle", "actual_rul", "benchmark_validation_cutoff"]
        columns += [f"{m}_{suffix}" for m in models
                    for suffix in [*(f"seed_{s}" for s in FINAL_SEEDS), "mean", "sample_sd"]]
        writer = csv.writer(f)
        writer.writerow(columns)
        for j, t in enumerate(cycles):
            row = [int(t), int(truth[j]), int(t == cut)]
            for pred in predictions.values():
                p = pred[:, j]
                row += [f"{x:.6f}" for x in (*p, p.mean(), p.std(ddof=1))]
            writer.writerow(row)

    fig, (ax, err) = plt.subplots(2, 1, sharex=True, figsize=(9.8, 6.7),
                                  height_ratios=(2, 1), constrained_layout=True)
    ax.plot(cycles, truth, c="#1e2433", linestyle="--", linewidth=2, label="True uncapped RUL")
    colors = {"mlp_one_cycle": "#6c7480", "mlp": "#a9501c", "mlp_stride5": "#8c3b9d", "gru": "#16746a", "lstm": "#245aad"}
    for model, pred in predictions.items():
        mean = pred.mean(axis=0)
        ax.plot(cycles, mean, c=colors[model], lw=1.8, label=LABELS[model])
        err.plot(cycles, mean - truth, c=colors[model], lw=1.6)
    for panel in (ax, err):
        panel.axvline(cut, c="#536071", alpha=.75, linestyle=":", label="Benchmark cutoff")
        panel.grid(alpha=.22)
    err.axhline(0, c="#1e2433", linewidth=1)
    ax.set_ylabel("Remaining life (cycles)")
    err.set_ylabel("Prediction − actual")
    err.set_xlabel("Observed engine cycle")
    ax.legend(frameon=False, ncol=2, fontsize=8)
    fig.suptitle(f"FD001 · validation engine {engine} · retrospective RUL trace\n"
                 f"Plots show three-seed means; only cycle {cut} contributes to validation RMSE.")
    fig.savefig(out / f"{stem}.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=int, default=7)
    p.add_argument("--results", type=Path, default=OUTPUT)
    p.add_argument("--out", type=Path, default=Path("docs"))
    a = p.parse_args()
    run(a.engine, a.results, a.out)
