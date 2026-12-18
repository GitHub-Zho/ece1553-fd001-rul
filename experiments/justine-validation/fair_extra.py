"""Robustness checks for the fair comparison, under exactly the protocol of the window-MLP study and rnn_fair.py.

Each model keeps the configuration its own search selected (results/w01, w30, rnn_gru, rnn_lstm frozen.json);
nothing is re-tuned here.

  seeds  ten final seeds (42-51) for MLP W=1, MLP W=30, GRU and LSTM on the official split, all trained in one
         environment (MLP 42-44 retrained here; see seeds()), for a two-level bootstrap over test engines and seeds.
  cv     five-fold cross-validation by engine for MLP W=1, MLP W=30 and the GRU, seeds 42-44.
         Fold 0 is the official split (the seeds-study runs 42-44 are reused). The 80 official training engines are shuffled
         (seed 2026) into folds 1-4 of 20; each fold trains on the other 80 engines with min-max bounds refitted on
         them, selects the checkpoint on dense validation of its own 20 held-out engines (cycles >= 30, capped RUL),
         and is scored on the official test set scaled with the fold's bounds. One fixed cutoff per held-out engine
         is drawn uniformly from [30, T-1] (seed 1553 + fold) for the secondary fixed-validation score.

Usage:  python fair_extra.py seeds      python fair_extra.py cv
Results: results/fair_extra/{seeds,cv}/<model>/[fold_k/]seed_s/{summary.json, test_predictions.csv}
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rnn_fair as R  # noqa: E402
from common import search_space, train  # noqa: E402
from common.data import build, load_engines, split_ids, windows_ending_at  # noqa: E402
from common.evaluate import scores  # noqa: E402
from common.model import predict_cycles  # noqa: E402
from common.settings import CAP, FINAL_SEEDS, FIRST_ENDPOINT, RESULTS  # noqa: E402

OUT = RESULTS / "fair_extra"
EXTRA_SEEDS = tuple(range(45, 52))
FOLDS = range(5)
MODELS = {"mlp_w01": ("mlp", 1), "mlp_w30": ("mlp", 30), "gru": ("rnn", "gru"), "lstm": ("rnn", "lstm")}
_official_build = train.build


def frozen(name):
    kind, arg = MODELS[name]
    if kind == "mlp":
        return search_space.CONFIGS[json.loads((RESULTS / f"w{arg:02d}" / "frozen.json").read_text())["config"] - 1]
    return R.CONFIGS[json.loads((RESULTS / f"rnn_{arg}" / "frozen.json").read_text())["config"] - 1]


def official_dir(name, seed):
    kind, arg = MODELS[name]
    d = RESULTS / (f"w{arg:02d}" if kind == "mlp" else f"rnn_{arg}") / f"seed_{seed}"
    return d if (d / "summary.json").exists() else None


# ------------------------------------------------------------------ fold data
def fold_split(fold):
    tr, va = split_ids()
    if fold == 0:
        return tr, va
    folds = np.array_split(np.random.default_rng(2026).permutation(tr), 4)
    val = sorted(int(i) for i in folds[fold - 1])
    return sorted(i for i in range(1, 101) if i not in val), val


def fold_cutoffs(fold, val, dev):
    rng = np.random.default_rng(1553 + fold)
    return {e: int(rng.integers(FIRST_ENDPOINT, len(dev[e]))) for e in val}


def bounds(tr, dev):
    rows = np.concatenate([dev[i] for i in tr])
    return rows.min(axis=0), rows.max(axis=0)


def mlp_fold_data(W, fold):
    if fold == 0:
        return _official_build(W)
    dev, test = load_engines("train"), load_engines("test")
    tr, val = fold_split(fold)
    lo, hi = bounds(tr, dev)
    sc = lambda a: ((a - lo) / (hi - lo)).astype(np.float32)

    def dense(ids):
        xs = [windows_ending_at(sc(dev[e]), W, FIRST_ENDPOINT, len(dev[e])) for e in ids]
        ys = [len(dev[e]) - np.arange(FIRST_ENDPOINT, len(dev[e]) + 1) for e in ids]
        return np.concatenate(xs), np.concatenate(ys).astype(np.float32)
    xtr, ytr = dense(tr)
    xdv, ydv = dense(val)
    cut = fold_cutoffs(fold, val, dev)
    rul = np.loadtxt(R.DATA / "RUL_FD001.txt")
    return dict(W=W, n_inputs=W * 14, x_train=xtr, y_train=np.minimum(ytr, CAP) / CAP, x_dense=xdv, y_dense_cap=np.minimum(ydv, CAP),
                x_fixed=np.concatenate([windows_ending_at(sc(dev[e]), W, cut[e], cut[e]) for e in val]),
                y_fixed=np.array([len(dev[e]) - cut[e] for e in val], dtype=np.float64),
                x_test=np.concatenate([windows_ending_at(sc(test[e]), W, len(test[e]), len(test[e])) for e in range(1, 101)]),
                y_test=rul.astype(np.float64))


def rnn_fold_data(fold):
    if fold == 0:
        return R.data()
    dev, test = load_engines("train"), load_engines("test")
    tr, val = fold_split(fold)
    lo, hi = bounds(tr, dev)
    sc = lambda a: torch.from_numpy(((a - lo) / (hi - lo)).astype(np.float32))
    cut = fold_cutoffs(fold, val, dev)
    rul = np.loadtxt(R.DATA / "RUL_FD001.txt")
    ydv = np.concatenate([len(dev[e]) - np.arange(FIRST_ENDPOINT, len(dev[e]) + 1) for e in val]).astype(np.float64)
    return dict(train=[sc(dev[e]) for e in tr], val=[(e, sc(dev[e])) for e in val], cut=cut,
                test=[(e, sc(test[e]), rul[e - 1]) for e in range(1, 101)], y_dense_cap=np.minimum(ydv, CAP),
                y_fixed=np.array([len(dev[e]) - cut[e] for e in val], dtype=np.float64), y_test=rul.astype(np.float64))


# ------------------------------------------------------------------ one run
def run_one(name, seed, fold, dest):
    if (dest / "summary.json").exists():
        return
    kind, arg = MODELS[name]
    cfg = frozen(name)
    if kind == "mlp":
        d = mlp_fold_data(arg, fold)
        train.build = lambda W, d=d: d                       # train_run reads its data through train.build
        try:
            model, rec, *_ = train.train_run(arg, cfg, seed)
        finally:
            train.build = _official_build
        test = predict_cycles(model, d["x_test"]); y = d["y_test"]
    else:
        D = rnn_fold_data(fold)
        model, rec, _, _, _, test = R.train_run(arg, cfg, seed, D); y = D["y_test"]
    rec.update({f"test_{k}": v for k, v in scores(y, test).items()}, model_name=name, fold=fold)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "summary.json").write_text(json.dumps(rec, indent=2))
    np.savetxt(dest / "test_predictions.csv", np.c_[np.arange(1, 101), y, test], delimiter=",",
               header="engine,true_RUL,pred_RUL", comments="", fmt=["%d", "%.0f", "%.6f"])
    print(f"{name:8s} fold={fold} seed={seed} dense_val={rec['dense_val_RMSE']:.2f} test={rec['test_RMSE']:.2f} "
          f"epoch={rec['best_epoch']} {rec['seconds']}s", flush=True)


def seeds():
    """Ten seeds per model, all trained in this environment. The committed MLP runs (42-44) were trained on another
    platform/PyTorch build and differ slightly when retrained, so MLP seeds 42-44 are retrained here too; the GRU and
    LSTM seeds 42-44 in results/rnn_* were already trained here and are reused."""
    for seed in FINAL_SEEDS + EXTRA_SEEDS:
        for name in MODELS:
            if seed in FINAL_SEEDS and MODELS[name][0] == "rnn":
                continue
            run_one(name, seed, 0, OUT / "seeds" / name / f"seed_{seed}")


def cv():
    for fold in FOLDS[1:]:
        for name in ("mlp_w01", "mlp_w30", "gru"):
            for seed in FINAL_SEEDS:
                run_one(name, seed, fold, OUT / "cv" / name / f"fold_{fold}" / f"seed_{seed}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    {"seeds": seeds, "cv": cv}[sys.argv[1]]()
