"""MLP baseline (single current-cycle input). New file; shared modules are imported unchanged.

    python mlp.py tune 0..9     # one seed-42 tuning trial, writes results/mlp/tuning/trial_NN
    python mlp.py freeze        # pick lowest validation RMSE, write results/mlp/tuning.csv + frozen.json
    python mlp.py final 42      # refit frozen config (also 43, 44), write predictions
    python mlp.py all           # the three commands above end to end
Protocol is identical to lstm.py: batch 256, MSE on capped labels, <=100 epochs, patience 10 on
validation RMSE (raw RUL), best checkpoint restored, readout multiplied by 125 and left unbounded.
"""
import argparse
import csv
import json
import platform
import time

import torch
from torch import nn

from config import BATCH, CAP, FINAL_SEEDS, MAX_EPOCHS, PATIENCE, RESULTS, SENSORS
from evaluate import write_predictions
from metrics import scores
from windows import load_inputs

MLP_RESULTS = RESULTS / "mlp"

# Ten fixed configurations (free choices: layers, neurons, activation, optimizer, learning rate).
TRIALS = [
    dict(layers=(64, 64),      act="relu", opt="adam", lr=1e-3),
    dict(layers=(64, 64),      act="relu", opt="adam", lr=3e-3),
    dict(layers=(128, 64),     act="relu", opt="adam", lr=1e-3),
    dict(layers=(128, 64),     act="relu", opt="adam", lr=3e-3),
    dict(layers=(64, 32),      act="tanh", opt="adam", lr=1e-3),
    dict(layers=(64, 32),      act="tanh", opt="adam", lr=3e-3),
    dict(layers=(128, 64, 32), act="relu", opt="adam", lr=1e-3),
    dict(layers=(32,),         act="relu", opt="adam", lr=3e-3),
    dict(layers=(128, 128),    act="relu", opt="adam", lr=5e-4),
    dict(layers=(64, 64),      act="relu", opt="sgd",  lr=3e-5),
]
ACTS = dict(relu=nn.ReLU, tanh=nn.Tanh)


class RULMLP(nn.Module):
    def __init__(self, layers, act):
        super().__init__()
        parts, width = [], len(SENSORS)
        for n in layers:
            parts += [nn.Linear(width, n), ACTS[act]()]
            width = n
        parts.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*parts)

    def forward(self, x):
        return self.net(x).squeeze(-1) * CAP


def make_optimizer(params, cfg):
    if cfg["opt"] == "adam":
        return torch.optim.Adam(params, lr=cfg["lr"])
    return torch.optim.SGD(params, lr=cfg["lr"], momentum=0.9)


def write_history(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def train(trial, seed, folder, predict=False, patience=PATIENCE):
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    cfg = TRIALS[trial]
    training, val = load_inputs("train", "mlp"), load_inputs("val", "mlp")
    x, y, vx = map(torch.from_numpy, (training["x"], training["y_cap"], val["x"]))
    model = RULMLP(cfg["layers"], cfg["act"])
    optimizer = make_optimizer(model.parameters(), cfg)
    best, best_epoch, history = float("inf"), 0, []
    started = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        loss_sum = 0.
        for batch in torch.randperm(len(x)).split(BATCH):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(x[batch]), y[batch])
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch)
        model.eval()
        with torch.inference_mode():
            validation = scores(val["y_raw"], model(vx).numpy())
        history.append(dict(epoch=epoch, train_MSE=loss_sum / len(x), **validation))
        if validation["RMSE"] < best:
            best, best_epoch = validation["RMSE"], epoch
            torch.save(model.state_dict(), folder / "best.pt")
        if epoch - best_epoch >= patience:
            break
    elapsed = time.perf_counter() - started
    write_history(folder / "history.csv", history)
    summary = dict(trial=trial, seed=seed, layers="-".join(map(str, cfg["layers"])), activation=cfg["act"],
                   optimizer=cfg["opt"], lr=cfg["lr"], params=sum(p.numel() for p in model.parameters()),
                   epochs=epoch, best_epoch=best_epoch, seconds=elapsed, seconds_per_epoch=elapsed / epoch,
                   platform=platform.platform(), torch_version=str(torch.__version__),
                   threads=torch.get_num_threads(), **history[best_epoch - 1])
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    if predict:  # final runs only; test inputs are touched after the config is frozen
        model.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
        model.eval()
        with torch.inference_mode():
            write_predictions(folder / "val_predictions.csv", val["keys"], model(vx).numpy())
            test = load_inputs("test", "mlp")
            write_predictions(folder / "test_predictions.csv", test["keys"],
                              model(torch.from_numpy(test["x"])).numpy())
    print(folder.name, round(best, 3), epoch, round(elapsed, 1), flush=True)


def tune_one(trial):
    train(trial, 42, MLP_RESULTS / "tuning" / f"trial_{trial:02d}")


def freeze():
    summaries = [json.loads((MLP_RESULTS / "tuning" / f"trial_{t:02d}" / "summary.json").read_text())
                 for t in range(len(TRIALS))]
    winner = min(summaries, key=lambda s: (s["RMSE"], s["trial"]))
    write_history(MLP_RESULTS / "tuning.csv", summaries)
    (MLP_RESULTS / "frozen.json").write_text(json.dumps(dict(
        trial=winner["trial"], layers=winner["layers"], activation=winner["activation"],
        optimizer=winner["optimizer"], lr=winner["lr"], seeds=FINAL_SEEDS), indent=2))
    print("frozen trial", winner["trial"], winner["layers"], winner["RMSE"])


def final(seed):
    frozen = json.loads((MLP_RESULTS / "frozen.json").read_text())
    trial = frozen["trial"]
    cfg = TRIALS[trial]
    if (frozen["layers"] != "-".join(map(str, cfg["layers"]))
            or frozen["activation"] != cfg["act"] or frozen["optimizer"] != cfg["opt"]
            or frozen["lr"] != cfg["lr"] or frozen["seeds"] != list(FINAL_SEEDS)):
        raise ValueError("Current MLP settings differ from the frozen configuration")
    train(trial, seed, MLP_RESULTS / f"seed_{seed}", predict=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["tune", "freeze", "final", "all"])
    p.add_argument("index", nargs="?", type=int)
    a = p.parse_args()
    if a.stage == "tune":
        if a.index not in range(len(TRIALS)):
            p.error("Choose a trial index from 0 through 9")
        tune_one(a.index)
    elif a.stage == "freeze":
        freeze()
    elif a.stage == "final":
        if a.index not in FINAL_SEEDS:
            p.error("Use a registered final seed")
        final(a.index)
    else:
        for t in range(len(TRIALS)):
            tune_one(t)
        freeze()
        for s in FINAL_SEEDS:
            final(s)
