"""Full-history GRU and LSTM trained under the SAME protocol as the window-MLP study, so all models are comparable.

Shared with the MLP study (imported from common/, nothing redefined):
  * raw files, cleaning checks, the 14 sensors, the seed-42 engine split (80 train / 20 validation),
    min-max scaling fitted on the 80 training engines, the 20 fixed validation cutoffs, the 100 test engines;
  * training targets min(RUL, 125) / 125 at endpoints from cycle 30 (FIRST_ENDPOINT) to each engine's last cycle;
  * checkpoint = epoch with the lowest DENSE validation RMSE (every validation cycle from 30 on, vs capped RUL);
  * Adam, exactly 80 epochs, gradient clipping at 5, tuning seeds 1-3, final seeds 42-44, 5,000-draw bootstrap.

What differs, and why:
  * Input: the recurrent models read each engine from cycle 1 and emit a prediction at every cycle; the prediction at
    cycle t uses cycles 1..t only (causal). Loss and scores use exactly the same endpoints as the MLP (cycle >= 30).
  * Batching: 8 whole engines per update (sequences cannot be cut into shuffled rows without losing their history).
    Every training endpoint still counts once per epoch, and each endpoint is weighted equally in the loss.
  * Search space: 15 configurations built with the same design rule as common/search_space.py (a centre point,
    one change at a time, then deliberate mixed configurations), over layers {1, 2}, width {16, 32, 64, 128},
    learning rate {0.001, 0.003, 0.008}, dropout {0, 0.1} (between stacked layers only) and weight decay {0, 1e-4}.

Usage:  python rnn_fair.py gru [tune|freeze|final|all]      (same for lstm)
Results: results/rnn_gru/ and results/rnn_lstm/, in the same layout and column names as results/w*/.
"""
import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.data import build, load_engines  # noqa: E402
from common.evaluate import band_rmse, scores  # noqa: E402
from common.settings import CAP, CLIP_NORM, DATA, EPOCHS, FINAL_SEEDS, FIRST_ENDPOINT, RESULTS, TUNE_SEEDS  # noqa: E402
from common.train import write_csv, write_predictions  # noqa: E402

torch.set_num_threads(1)
ENGINES_PER_BATCH = 8

CONFIGS = [
    # ---- Block A: centre + one change at a time ----
    dict(id=1,  layers=1, width=32,  lr=0.003, dropout=0.0, wd=0.0,    role="centre"),
    dict(id=2,  layers=1, width=16,  lr=0.003, dropout=0.0, wd=0.0,    role="narrower"),
    dict(id=3,  layers=1, width=64,  lr=0.003, dropout=0.0, wd=0.0,    role="wider"),
    dict(id=4,  layers=1, width=128, lr=0.003, dropout=0.0, wd=0.0,    role="widest"),
    dict(id=5,  layers=2, width=32,  lr=0.003, dropout=0.0, wd=0.0,    role="deeper"),
    dict(id=6,  layers=1, width=32,  lr=0.001, dropout=0.0, wd=0.0,    role="slower learning"),
    dict(id=7,  layers=1, width=32,  lr=0.008, dropout=0.0, wd=0.0,    role="faster learning"),
    dict(id=8,  layers=1, width=32,  lr=0.003, dropout=0.0, wd=0.0001, role="weight decay"),
    dict(id=9,  layers=2, width=32,  lr=0.003, dropout=0.1, wd=0.0,    role="deeper + dropout"),
    # ---- Block B: deliberate mixed configurations ----
    dict(id=10, layers=2, width=128, lr=0.001, dropout=0.1, wd=0.0,    role="big + slow + dropout"),
    dict(id=11, layers=1, width=16,  lr=0.008, dropout=0.0, wd=0.0001, role="small + fast + decay"),
    dict(id=12, layers=2, width=64,  lr=0.001, dropout=0.0, wd=0.0001, role="deep + slow + decay"),
    dict(id=13, layers=2, width=32,  lr=0.008, dropout=0.0, wd=0.0,    role="deep + fast"),
    dict(id=14, layers=1, width=128, lr=0.008, dropout=0.0, wd=0.0001, role="stress test: wide + fast + decay"),
    dict(id=15, layers=2, width=16,  lr=0.003, dropout=0.0, wd=0.0,    role="small deep"),
]
assert len(CONFIGS) == 15 and [c["id"] for c in CONFIGS] == list(range(1, 16))


class SeqRNN(nn.Module):
    def __init__(self, cell, layers, width, dropout):
        super().__init__()
        rnn = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn(14, width, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(width, 1)

    def forward(self, x):                      # x [B, T, 14] -> [B, T] in scaled units (x125 = cycles)
        return self.head(self.rnn(x)[0]).squeeze(-1)


def data():
    """Scaled full sequences, reusing the MLP study's split, scaling and manifest (build(1) runs its checks)."""
    d = build(1)
    lo, hi = d["lo"], d["hi"]
    dev, test = load_engines("train"), load_engines("test")
    scale = lambda a: torch.from_numpy(((a - lo) / (hi - lo)).astype(np.float32))
    with (DATA / "validation_manifest.csv").open(newline="") as f:
        cut = {int(r["engine"]): int(r["cutoff_cycle"]) for r in csv.DictReader(f)}
    rul = np.loadtxt(DATA / "RUL_FD001.txt")
    return dict(
        train=[scale(dev[e]) for e in d["train_ids"]],
        val=[(e, scale(dev[e])) for e in d["val_ids"]], cut=cut,
        test=[(e, scale(test[e]), rul[e - 1]) for e in range(1, 101)],
        keys_dense=d["keys_dense"], y_dense_raw=d["y_dense_raw"], y_dense_cap=d["y_dense_cap"],
        keys_fixed=d["keys_fixed"], y_fixed=d["y_fixed"], keys_test=d["keys_test"], y_test=d["y_test"])


def pad(seqs):
    return nn.utils.rnn.pad_sequence(seqs, batch_first=True)       # right padding: never affects earlier cycles


@torch.no_grad()
def predict_all(model, seqs):
    """Predictions in cycles at every cycle of each sequence (list of numpy arrays)."""
    model.eval()
    out = model(pad(seqs)) * CAP
    return [out[i, :len(s)].numpy().astype("float64") for i, s in enumerate(seqs)]


def evaluate(model, D):
    val = predict_all(model, [x for _, x in D["val"]])
    dense = np.concatenate([p[FIRST_ENDPOINT - 1:] for p in val])                    # cycles 30..T, same order as keys_dense
    fixed = np.array([p[D["cut"][e] - 1] for (e, _), p in zip(D["val"], val)])       # prediction at each fixed cutoff
    test = np.array([p[-1] for p in predict_all(model, [x for _, x, _ in D["test"]])])
    return dense, fixed, test


def train_run(cell, cfg, seed, D):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SeqRNN(cell, cfg["layers"], cfg["width"], cfg["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    targets = [torch.clamp(len(x) - torch.arange(1, len(x) + 1, dtype=torch.float32), max=CAP) / CAP for x in D["train"]]
    n_end = sum(len(x) - FIRST_ENDPOINT + 1 for x in D["train"])
    best, best_epoch, best_state, history = float("inf"), 0, None, []
    t0 = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for idx in np.array_split(rng.permutation(len(D["train"])), int(np.ceil(len(D["train"]) / ENGINES_PER_BATCH))):
            x, y = pad([D["train"][i] for i in idx]), pad([targets[i] for i in idx])
            lengths = torch.tensor([len(D["train"][i]) for i in idx])
            t = torch.arange(1, x.shape[1] + 1)
            mask = (t[None] >= FIRST_ENDPOINT) & (t[None] <= lengths[:, None])
            opt.zero_grad(set_to_none=True)
            sq = (model(x) - y) ** 2
            loss = sq[mask].mean()                                                        # each endpoint weighted equally
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM, error_if_nonfinite=True)
            opt.step()
            total += sq[mask].sum().item()
        dense, fixed, _ = evaluate(model, D)
        dv = scores(D["y_dense_cap"], dense)
        history.append(dict(epoch=epoch, train_MSE_cycles2=total / n_end * CAP**2, dense_val_RMSE=dv["RMSE"],
                            fixed_val_RMSE=scores(D["y_fixed"], fixed)["RMSE"]))
        if dv["RMSE"] < best:
            best, best_epoch = dv["RMSE"], epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    dense, fixed, test = evaluate(model, D)
    rec = dict(model=cell, config=cfg["id"], seed=seed, params=sum(p.numel() for p in model.parameters()),
               best_epoch=best_epoch, seconds=round(time.perf_counter() - t0, 2),
               train_RMSE_at_best=float(np.sqrt(history[best_epoch - 1]["train_MSE_cycles2"])),
               **{f"dense_val_{k}": v for k, v in scores(D["y_dense_cap"], dense).items()},
               **{f"fixed_val_{k}": v for k, v in scores(D["y_fixed"], fixed).items()})
    return model, rec, history, dense, fixed, test


def out_dir(cell):
    return RESULTS / f"rnn_{cell}"


def tune(cell, D):
    path = out_dir(cell) / "tuning_runs.csv"
    done = []
    if path.exists():
        with path.open(newline="") as f:
            done = list(csv.DictReader(f))
    have = {(int(r["config"]), int(r["seed"])) for r in done}
    for cfg in CONFIGS:
        for seed in TUNE_SEEDS:
            if (cfg["id"], seed) in have:
                continue
            _, rec, _, _, _, _ = train_run(cell, cfg, seed, D)
            done.append(rec)
            write_csv(path, done)                                                        # saved after every run: restartable
            print(f"{cell} cfg={cfg['id']:2d} seed={seed} dense_val_RMSE={rec['dense_val_RMSE']:.2f} "
                  f"epoch={rec['best_epoch']} {rec['seconds']}s", flush=True)


def freeze(cell):
    out = out_dir(cell)
    with (out / "tuning_runs.csv").open(newline="") as f:
        runs = list(csv.DictReader(f))
    summary = []
    for cfg in CONFIGS:
        r = np.array([float(x["dense_val_RMSE"]) for x in runs if int(x["config"]) == cfg["id"]])
        summary.append(dict(config=cfg["id"], layers=cfg["layers"], width=cfg["width"], lr=cfg["lr"], dropout=cfg["dropout"],
                            weight_decay=cfg["wd"], params=int(next(x["params"] for x in runs if int(x["config"]) == cfg["id"])),
                            mean_dense_val_RMSE=r.mean(), sd_dense_val_RMSE=r.std(ddof=1), worst_seed_RMSE=r.max()))
    write_csv(out / "tuning_summary.csv", summary)
    w = min(summary, key=lambda s: (s["mean_dense_val_RMSE"], s["config"]))
    (out / "frozen.json").write_text(json.dumps(dict(model=cell, config=w["config"], mean_dense_val_RMSE=w["mean_dense_val_RMSE"],
        sd_dense_val_RMSE=w["sd_dense_val_RMSE"],
        selection_rule="lowest mean dense-validation RMSE over the tuning seeds; ties go to the lower config id"), indent=2))
    print(f"{cell} frozen config {w['config']} mean dense val RMSE {w['mean_dense_val_RMSE']:.2f}")


def final(cell, D):
    out = out_dir(cell)
    cfg = CONFIGS[json.loads((out / "frozen.json").read_text())["config"] - 1]
    for seed in FINAL_SEEDS:
        dest = out / f"seed_{seed}"
        if (dest / "summary.json").exists():
            continue                                                                     # test set scored once per run
        model, rec, history, dense, fixed, test = train_run(cell, cfg, seed, D)
        rec.update({f"test_{k}": v for k, v in scores(D["y_test"], test).items()})
        rec.update({f"test_RMSE_band_{k}": v[1] for k, v in band_rmse(D["y_test"], test).items()})
        rec.update(layers=cfg["layers"], width=cfg["width"], lr=cfg["lr"], dropout=cfg["dropout"], weight_decay=cfg["wd"],
                   torch=str(torch.__version__), platform=platform.platform())
        dest.mkdir(parents=True, exist_ok=True)
        write_csv(dest / "history.csv", history)
        write_predictions(dest / "val_dense_predictions.csv", D["keys_dense"], dense, D["y_dense_raw"])
        write_predictions(dest / "val_fixed_predictions.csv", D["keys_fixed"], fixed, D["y_fixed"])
        write_predictions(dest / "test_predictions.csv", D["keys_test"], test, D["y_test"])
        torch.save(model.state_dict(), dest / "best.pt")
        (dest / "summary.json").write_text(json.dumps(rec, indent=2))
        print(f"{cell} final seed={seed} test_RMSE={rec['test_RMSE']:.2f} dense_val_RMSE={rec['dense_val_RMSE']:.2f}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("gru", "lstm"):
        sys.exit(__doc__)
    cell, stage = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "all")
    torch.use_deterministic_algorithms(True)
    D = data()
    if stage in ("tune", "all"):
        tune(cell, D)
    if stage in ("freeze", "all"):
        freeze(cell)
    if stage in ("final", "all"):
        final(cell, D)
