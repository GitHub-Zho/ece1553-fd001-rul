"""Show aligned FD001 predictions for one held-out engine and export every cycle."""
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

LABELS = {"mlp_one_cycle": "1-cycle MLP", "mlp": "5-cycle MLP",
          "mlp_stride5": "5-cycle MLP (stride-5 training)",
          "gru": "GRU", "lstm": "LSTM"}
COLORS = {"mlp_one_cycle": "#545e70", "mlp": "#a94c1a", "mlp_stride5": "#8d3890",
          "gru": "#0f7566", "lstm": "#225dae"}
MARKERS = dict(zip(LABELS, ("o", "s", "^", "D", "P"), strict=True))


def run(engine, results, out):
    torch.set_num_threads(1)
    _, validation, lo, hi = development()
    cutoffs = {row[0]: len(row[1]) for row in validation}
    if engine not in cutoffs:
        raise ValueError("Choose a held-out development engine for this diagnostic")
    raw = raw_engines("train")[engine]
    failure_cycle = len(raw)
    cutoff = cutoffs[engine]
    observed = torch.from_numpy(((raw - lo) / (hi - lo)).astype(np.float32))
    cycles = np.arange(1, failure_cycle + 1)
    truth = failure_cycle - cycles
    # Use the user's early examples, the fixed benchmark cutoff, and a
    # near-failure checkpoint. Do not connect them as a continuous line.
    shown = np.asarray(sorted({c for c in (1, 5, 10, 15, 20, 25, cutoff,
                                           failure_cycle - 9) if 1 <= c <= failure_cycle}))
    models = list(LABELS)
    if set(models) != set(MODELS):
        raise ValueError("Worked example model list does not match the active benchmark")
    predictions = {}
    for model in models:
        folder = results / model
        width = json.loads((folder / "frozen.json").read_text())["width"]
        ys = []
        for seed in FINAL_SEEDS:
            net = Predictor(model, width).eval()
            seed_folder = folder / "final" / f"seed_{seed}"
            net.load_state_dict(torch.load(seed_folder / "best.pt", map_location="cpu",
                                           weights_only=True))
            with torch.inference_mode():
                pred = (net(observed[None, ...])[0] * CAP).numpy().astype(np.float64)
                eligible = shown if model == "mlp_one_cycle" else shown[shown >= MIN_CYCLE]
                for t in eligible:
                    prefix_pred = float(net(observed[None, :t])[0, -1] * CAP)
                    np.testing.assert_allclose(prefix_pred, pred[t-1], rtol=2e-5, atol=2e-4,
                                               err_msg=f"{model} seed {seed} cutoff {t}: causal replay")
            with (seed_folder / "val_predictions.csv").open(newline="") as f:
                bench = next(r for r in csv.DictReader(f)
                             if int(r["engine"]) == engine and int(r["cycle"]) == cutoff)
                np.testing.assert_allclose(pred[cutoff-1], float(bench["pred_RUL"]),
                                           rtol=2e-5, atol=2e-4)
            if model != "mlp_one_cycle":
                pred[:MIN_CYCLE-1] = np.nan
            ys.append(pred)
        predictions[model] = np.asarray(ys)

    out.mkdir(parents=True, exist_ok=True)
    stem = f"fd001-validation-engine-{engine}"
    with (out / f"{stem}.csv").open("w", newline="") as f:
        columns = ["engine", "observed_cycle", "failure_cycle", "ground_truth_rul",
                   "fixed_validation_cutoff", "shown_in_dot_chart", "evaluation_status",
                   "one_cycle_input", "five_cycle_input", "full_history_input"]
        columns += [f"{m}_{suffix}" for m in models
                    for suffix in [*(f"seed_{seed}" for seed in FINAL_SEEDS), "mean_rul",
                                   "sample_sd", "mean_prediction_minus_truth"]]
        writer = csv.writer(f)
        writer.writerow(columns)
        shown_set = set(shown.tolist())
        for j, t in enumerate(cycles):
            valid = t >= MIN_CYCLE
            status = ("fixed_validation_cutoff" if t == cutoff else
                      "one_cycle_only_before_training_range" if not valid else
                      "retrospective_non_benchmark_point")
            row = [engine, int(t), failure_cycle, int(truth[j]), int(t == cutoff),
                   int(t in shown_set), status, str(t),
                   f"{t-MIN_CYCLE+1}-{t}" if valid else "", f"1-{t}" if valid else ""]
            for values in predictions.values():
                p = values[:, j]
                row += ([f"{x:.6f}" for x in (*p, p.mean(), p.std(ddof=1),p.mean()-truth[j])]
                        if np.isfinite(p).all() else [""]*(len(FINAL_SEEDS)+3))
            writer.writerow(row)

    # Show error rather than a long trace. The zero line is each row's
    # ground truth, whose numerical RUL is printed beside that row.
    fig,ax = plt.subplots(figsize=(9.4,5.9))
    fig.subplots_adjust(left=.19, right=.985, top=.855, bottom=.255)
    offsets = np.linspace(-.22,.22,len(models))
    x_values = []
    for model,offset in zip(models, offsets, strict=True):
        vals = predictions[model][:,shown-1]
        yes = np.isfinite(vals).all(axis=0)
        x = vals[:,yes].mean(axis=0) - truth[shown[yes]-1]
        x_values.extend(x.tolist())
        y = np.arange(len(shown))[yes] + offset
        ax.scatter(x,y,c=COLORS[model],marker=MARKERS[model],s=39,
                   edgecolors="white",linewidths=.5,label=LABELS[model],zorder=4)
    for j,t in enumerate(shown):
        if t == cutoff:
            ax.axhspan(j-.5,j+.5,color="#eaf2ff",zorder=0)
    ax.axvline(0,color="#2c394a",linewidth=1.1,linestyle="--",zorder=2)
    ax.set_yticks(np.arange(len(shown)),
                  [f"Cycle {t}{'*' if t==1 else '†' if t==cutoff else ''}  |  true {truth[t-1]}"
                   for t in shown])
    ax.set_ylim(len(shown)-.48,-.52)
    ax.set_xlim(min(-10,min(x_values)-8),max(12,max(x_values)+8))
    ax.grid(axis="both",alpha=.18,zorder=1)
    ax.set_xlabel("Prediction − ground truth (cycles)  ·  0 is correct")
    ax.set_title(f"Engine {engine}: frozen predictions at selected cycles\n"
                 f"Failure cycle {failure_cycle}; markers show three-seed means, not a fitted trend",
                 loc="left",fontweight="bold")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.21),ncol=3,frameon=False,fontsize=8)
    fig.text(.032,.023,"* Cycle 1: single-cycle MLP only, outside training endpoint range.   "
             "† Fixed validation cutoff.",fontsize=7.7,color="#47556a")
    fig.savefig(out / f"{stem}.svg", metadata={"Date":None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=int, default=7)
    p.add_argument("--results", type=Path, default=OUTPUT)
    p.add_argument("--out", type=Path, default=Path("docs"))
    a = p.parse_args()
    run(a.engine, a.results, a.out)
