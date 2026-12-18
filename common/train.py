"""Training one run, tuning one window, and the final runs for one window.

THREE LEVELS (see the guide):
  epoch    one pass over the 14,207 training examples (56 weight updates of 256 examples)
  run      one configuration + one seed, trained for exactly 80 epochs, best-validation epoch kept
  window   tune: every config x 3 tuning seeds; freeze the best; final: refit it with 3 fresh seeds
"""
import csv
import json
import platform
import time

import numpy as np
import torch
from torch import nn

from . import search_space
from .data import build
from .evaluate import band_rmse, scores
from .model import WindowMLP, predict_cycles
from .settings import BATCH, CAP, CLIP_NORM, EPOCHS, FINAL_SEEDS, RESULTS, TUNE_SEEDS

torch.set_num_threads(1)


def window_dir(W):
    return RESULTS / f"w{W:02d}"


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def train_run(W, cfg, seed):
    """Train one (config, seed). Returns the model at its best epoch plus a record of what happened."""
    d = build(W)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)  # controls the shuffle order
    model = WindowMLP(d["n_inputs"], cfg["layers"], cfg["width"], cfg["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])  # wd = L2 penalty
    x, y = torch.from_numpy(d["x_train"]), torch.from_numpy(d["y_train"])
    xd = torch.from_numpy(d["x_dense"])
    best, best_epoch, best_state, history = float("inf"), 0, None, []
    t0 = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for idx in torch.from_numpy(rng.permutation(len(x))).split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(x[idx]), y[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM, error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            dense_pred = (model(xd) * CAP).numpy().astype("float64")
        dense = scores(d["y_dense_cap"], dense_pred)          # selection metric: dense validation vs capped RUL
        fixed = scores(d["y_fixed"], predict_cycles(model, d["x_fixed"]))  # continuity metric: 1 cutoff/engine, true RUL
        history.append(dict(epoch=epoch, train_MSE_cycles2=total / len(x) * CAP**2, dense_val_RMSE=dense["RMSE"],
                            fixed_val_RMSE=fixed["RMSE"]))
        if dense["RMSE"] < best:
            best, best_epoch = dense["RMSE"], epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    seconds = time.perf_counter() - t0
    dense_pred = predict_cycles(model, d["x_dense"])
    fixed_pred = predict_cycles(model, d["x_fixed"])
    record = dict(window=W, config=cfg["id"], seed=seed, params=sum(p.numel() for p in model.parameters()),
                  best_epoch=best_epoch, seconds=round(seconds, 2),
                  train_RMSE_at_best=float(np.sqrt(history[best_epoch - 1]["train_MSE_cycles2"])),
                  **{f"dense_val_{k}": v for k, v in scores(d["y_dense_cap"], dense_pred).items()},
                  **{f"fixed_val_{k}": v for k, v in scores(d["y_fixed"], fixed_pred).items()})
    return model, record, history, dense_pred, fixed_pred


def tune(W):
    out = window_dir(W)
    rows = []
    for cfg in search_space.CONFIGS:
        for seed in TUNE_SEEDS:
            _, rec, _, _, _ = train_run(W, cfg, seed)
            rows.append(rec)
            print(f"W={W:2d} cfg={cfg['id']:2d} seed={seed} dense_val_RMSE={rec['dense_val_RMSE']:.2f} epoch={rec['best_epoch']} {rec['seconds']}s", flush=True)
    write_csv(out / "tuning_runs.csv", rows)


def freeze(W):
    out = window_dir(W)
    with (out / "tuning_runs.csv").open(newline="") as f:
        runs = list(csv.DictReader(f))
    summary = []
    for cfg in search_space.CONFIGS:
        r = np.array([float(x["dense_val_RMSE"]) for x in runs if int(x["config"]) == cfg["id"]])
        summary.append(dict(config=cfg["id"], layers=cfg["layers"], width=cfg["width"], lr=cfg["lr"], dropout=cfg["dropout"],
                            weight_decay=cfg["wd"], params=int(next(x["params"] for x in runs if int(x["config"]) == cfg["id"])),
                            mean_dense_val_RMSE=r.mean(), sd_dense_val_RMSE=r.std(ddof=1), worst_seed_RMSE=r.max()))
    write_csv(out / "tuning_summary.csv", summary)
    winner = min(summary, key=lambda s: (s["mean_dense_val_RMSE"], s["config"]))
    (out / "frozen.json").write_text(json.dumps(dict(window=W, config=winner["config"],
        mean_dense_val_RMSE=winner["mean_dense_val_RMSE"], sd_dense_val_RMSE=winner["sd_dense_val_RMSE"],
        selection_rule="lowest mean dense-validation RMSE over the tuning seeds; ties go to the lower config id"), indent=2))
    print(f"W={W:2d} frozen config {winner['config']} mean dense val RMSE {winner['mean_dense_val_RMSE']:.2f}")


def write_predictions(path, keys, pred, truth=None):
    rows = [dict(engine=int(k[0]), cycle=int(k[1]), pred_RUL=float(p), **({} if truth is None else dict(true_RUL=float(t))))
            for k, p, t in zip(keys, pred, truth if truth is not None else pred)]
    write_csv(path, rows)


def final(W):
    out = window_dir(W)
    cfg = search_space.CONFIGS[json.loads((out / "frozen.json").read_text())["config"] - 1]
    d = build(W)
    for seed in FINAL_SEEDS:
        dest = out / f"seed_{seed}"
        if (dest / "summary.json").exists():
            continue  # never overwrite a finished run, so the test set is scored once
        model, rec, history, dense_pred, fixed_pred = train_run(W, cfg, seed)
        test_pred = predict_cycles(model, d["x_test"])  # first and only test scoring for this configuration
        test = scores(d["y_test"], test_pred)
        rec.update({f"test_{k}": v for k, v in test.items()})
        rec.update({f"test_RMSE_band_{k}": v[1] for k, v in band_rmse(d["y_test"], test_pred).items()})
        rec.update(layers=cfg["layers"], width=cfg["width"], lr=cfg["lr"], dropout=cfg["dropout"], weight_decay=cfg["wd"],
                   torch=str(torch.__version__), platform=platform.platform())
        dest.mkdir(parents=True, exist_ok=True)
        write_csv(dest / "history.csv", history)
        write_predictions(dest / "val_dense_predictions.csv", d["keys_dense"], dense_pred, d["y_dense_raw"])
        write_predictions(dest / "val_fixed_predictions.csv", d["keys_fixed"], fixed_pred, d["y_fixed"])
        write_predictions(dest / "test_predictions.csv", d["keys_test"], test_pred, d["y_test"])
        torch.save(model.state_dict(), dest / "best.pt")
        (dest / "summary.json").write_text(json.dumps(rec, indent=2))
        print(f"W={W:2d} final seed={seed} test_RMSE={test['RMSE']:.2f} dense_val_RMSE={rec['dense_val_RMSE']:.2f}", flush=True)
