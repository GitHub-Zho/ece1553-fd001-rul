"""Build the tables and the plot that answer: how does error change with window length?

Reads results/w*/ (after the window scripts finished) and writes into results/:
  summary_by_window.csv / .md   per-window parameters, validation and test scores (mean +- SD over the 3 final seeds)
  bands_by_window.csv           test RMSE by remaining-life band (<=30, 31-80, 81-125, >125 cycles left)
  bootstrap_vs_w01.csv          each window minus W=1, paired bootstrap over the 100 test engines
  bootstrap_adjacent.csv        each window minus the previous window
  rmse_vs_window.png            test RMSE against window length (mean +- SD, dots = individual seeds)
  neutral_summary.txt           plain statements of what the numbers show, no verdict

The window to report as "selected" is the one with the lowest mean DENSE validation RMSE of the frozen configurations.
Test scores for all windows are shown equally; they are never used to pick a window.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.evaluate import BANDS, paired_bootstrap  # noqa: E402
from common.settings import FINAL_SEEDS, RESULTS, WINDOWS  # noqa: E402


def load(W):
    d = RESULTS / f"w{W:02d}"
    runs = [json.loads((d / f"seed_{s}" / "summary.json").read_text()) for s in FINAL_SEEDS]
    preds, truth = [], None
    for s in FINAL_SEEDS:
        with (d / f"seed_{s}" / "test_predictions.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        preds.append([float(r["pred_RUL"]) for r in rows]); truth = [float(r["true_RUL"]) for r in rows]
    return runs, np.array(preds), np.array(truth), json.loads((d / "frozen.json").read_text())


def ms(values):
    v = np.asarray(values, dtype=float)
    return v.mean(), v.std(ddof=1)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    avail = [W for W in WINDOWS if (RESULTS / f"w{W:02d}" / f"seed_{FINAL_SEEDS[-1]}" / "summary.json").exists()]
    if not avail:
        raise SystemExit("No finished windows in results/. Run the window scripts first.")
    data = {W: load(W) for W in avail}
    summary, bands = [], []
    for W in avail:
        runs, preds, truth, frozen = data[W]
        row = dict(window=W, inputs=14 * W, config=frozen["config"], layers=runs[0]["layers"], width=runs[0]["width"],
                   lr=runs[0]["lr"], dropout=runs[0]["dropout"], weight_decay=runs[0]["weight_decay"], params=runs[0]["params"],
                   tuning_dense_val_RMSE=round(frozen["mean_dense_val_RMSE"], 2))
        for key, name in (("dense_val_RMSE", "dense_val_RMSE"), ("fixed_val_RMSE", "fixed_val_RMSE"), ("test_RMSE", "test_RMSE"),
                          ("test_MAE", "test_MAE"), ("test_NASA", "test_NASA"), ("train_RMSE_at_best", "train_RMSE")):
            m, s = ms([r[key] for r in runs]); row[name + "_mean"] = round(m, 2); row[name + "_sd"] = round(s, 2)
        row["best_epochs"] = "/".join(str(r["best_epoch"]) for r in runs)
        summary.append(row)
        b = dict(window=W)
        for name, _, _ in BANDS:
            b[f"RMSE {name}"] = round(float(np.mean([r[f"test_RMSE_band_{name}"] for r in runs])), 2)
        bands.append(b)
    write_csv(RESULTS / "summary_by_window.csv", summary)
    write_csv(RESULTS / "bands_by_window.csv", bands)

    md = ["| Window | Inputs | Params | Config | Dense val RMSE | Fixed val RMSE | Test RMSE | Test MAE | Test NASA | Train RMSE |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in summary:
        md.append(f"| {r['window']} | {r['inputs']} | {r['params']:,} | {r['config']} | {r['dense_val_RMSE_mean']:.2f} ± {r['dense_val_RMSE_sd']:.2f} | "
                  f"{r['fixed_val_RMSE_mean']:.2f} ± {r['fixed_val_RMSE_sd']:.2f} | {r['test_RMSE_mean']:.2f} ± {r['test_RMSE_sd']:.2f} | "
                  f"{r['test_MAE_mean']:.2f} ± {r['test_MAE_sd']:.2f} | {r['test_NASA_mean']:,.0f} ± {r['test_NASA_sd']:,.0f} | {r['train_RMSE_mean']:.2f} |")
    (RESULTS / "summary_by_window.md").write_text("\n".join(md) + "\n")

    def boot(pairs, name):
        rows = []
        for a, b in pairs:
            d, lo, hi = paired_bootstrap(data[a][2], data[a][1], data[b][1])
            rows.append(dict(window=a, versus=b, delta_test_RMSE=round(d, 2), ci_low=round(lo, 2), ci_high=round(hi, 2),
                             interval_excludes_zero=bool(lo > 0 or hi < 0)))
        write_csv(RESULTS / name, rows)
        return rows
    vs1 = boot([(W, 1) for W in avail if W != 1], "bootstrap_vs_w01.csv") if 1 in avail else []
    adj = boot([(avail[i], avail[i - 1]) for i in range(1, len(avail))], "bootstrap_adjacent.csv") if len(avail) > 1 else []

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.array(avail)
    ax.errorbar(x, [r["test_RMSE_mean"] for r in summary], yerr=[r["test_RMSE_sd"] for r in summary], marker="o", capsize=4, label="Test RMSE (mean ± SD, 3 seeds)")
    for W in avail:
        ax.scatter([W] * len(FINAL_SEEDS), [r["test_RMSE"] for r in data[W][0]], s=14, color="gray", zorder=3)
    ax.errorbar(x, [r["dense_val_RMSE_mean"] for r in summary], yerr=[r["dense_val_RMSE_sd"] for r in summary], marker="s", capsize=4, linestyle="--", label="Dense validation RMSE (vs. capped RUL)")
    ax.set_xticks(x); ax.set_xlabel("Input window length (cycles)"); ax.set_ylabel("RMSE (cycles)")
    ax.set_title("MLP error against input window length (gray dots = individual seeds)")
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(RESULTS / "rmse_vs_window.png", dpi=150)

    best_val = min(summary, key=lambda r: (r["dense_val_RMSE_mean"], r["window"]))
    best_test = min(summary, key=lambda r: r["test_RMSE_mean"])
    lines = [f"Windows completed: {avail}.",
             f"Window with the lowest mean dense-validation RMSE (the pre-agreed selection rule): W={best_val['window']} ({best_val['dense_val_RMSE_mean']:.2f}).",
             f"Window with the lowest mean test RMSE (descriptive only, not used for selection): W={best_test['window']} ({best_test['test_RMSE_mean']:.2f}).",
             f"Test RMSE ranges from {min(r['test_RMSE_mean'] for r in summary):.2f} to {max(r['test_RMSE_mean'] for r in summary):.2f} across windows; "
             f"the largest seed SD at any window is {max(r['test_RMSE_sd'] for r in summary):.2f}."]
    for r in vs1:
        lines.append(f"W={r['window']} minus W=1: {r['delta_test_RMSE']:+.2f} cycles [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]"
                     f"{'' if r['interval_excludes_zero'] else ' (interval includes 0)'}.")
    lines.append("Intervals come from resampling the 100 test engines; they do not include uncertainty from retraining. "
                 "Differences smaller than the seed SD should be read cautiously. Selected model sizes vary across windows, so window length and model capacity are not fully separated. The parameter-matched W=1 versus W=30 control provides an additional comparison.")
    (RESULTS / "neutral_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(md)); print(); print("\n".join(lines))


if __name__ == "__main__":
    main()
