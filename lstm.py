import argparse
import csv
import json
import platform
import time

import numpy as np
import torch
from torch import nn

from config import BATCH, CAP, FINAL_SEEDS, MAX_EPOCHS, PATIENCE, RESULTS, SENSORS, TRIALS
from metrics import scores
from windows import load_inputs


class RULLSTM(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.recurrent = nn.LSTM(len(SENSORS), hidden, batch_first=True)
        self.readout = nn.Linear(hidden, 1)

    def forward(self, x):
        _, (last, _) = self.recurrent(x)
        return self.readout(last[-1]).squeeze(-1) * CAP


def write_history(path, history):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)


def train(trial, seed, folder, model_class=RULLSTM):
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    training, val = load_inputs("train", "lstm"), load_inputs("val", "lstm")
    x, y, vx = map(torch.from_numpy, (training["x"], training["y_cap"], val["x"]))
    hidden, lr = TRIALS[trial]
    model = model_class(hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_epoch, history = float("inf"), 0, []
    started = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        loss_sum = 0.
        for batch in torch.randperm(len(x)).split(BATCH):
            optimizer.zero_grad()
            pred = model(x[batch])
            loss = nn.functional.mse_loss(pred, y[batch])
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
        if epoch - best_epoch >= PATIENCE:
            break
    elapsed = time.perf_counter() - started
    write_history(folder / "history.csv", history)
    summary = dict(trial=trial, seed=seed, hidden=hidden, lr=lr, params=sum(p.numel() for p in model.parameters()),
                   epochs=epoch, best_epoch=best_epoch, seconds=elapsed, seconds_per_epoch=elapsed/epoch,
                   platform=platform.platform(), torch_version=str(torch.__version__), **history[best_epoch-1])
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    print(folder.name, best, epoch, round(elapsed, 1), flush=True)


def tune_one(trial):
    train(trial, 42, RESULTS / "tuning" / f"trial_{trial:02d}")


def freeze():
    summaries = [json.loads((RESULTS / "tuning" / f"trial_{t:02d}" / "summary.json").read_text()) for t in range(len(TRIALS))]
    winner = min(summaries, key=lambda s:(s["RMSE"], s["trial"]))
    write_history(RESULTS / "tuning.csv", summaries)
    (RESULTS / "frozen.json").write_text(json.dumps(dict(trial=winner["trial"], hidden=winner["hidden"], lr=winner["lr"], seeds=FINAL_SEEDS), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["tune", "freeze", "final"])
    parser.add_argument("index", nargs="?", type=int)
    args = parser.parse_args()
    if args.stage == "tune":
        tune_one(args.index)
    elif args.stage == "freeze":
        freeze()
    else:
        trial = json.loads((RESULTS / "frozen.json").read_text())["trial"]
        if args.index not in FINAL_SEEDS:
            parser.error("Use a registered final seed")
        train(trial, args.index, RESULTS / "final" / f"seed_{args.index}")
