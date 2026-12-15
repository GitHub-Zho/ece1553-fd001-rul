"""GRU for FD001 RUL, following the team protocol in README.md / FD001_Team_Handoff.pdf.

Mirrors lstm.py so the GRU-vs-LSTM comparison changes only the recurrent cell:
same prepared arrays (via windows.load_inputs), the same 10-trial grid (config.TRIALS),
batch 256, MSE on y_cap, up to 100 epochs, patience 10 on validation RMSE (y_raw),
best checkpoint restored, then refits with seeds 42, 43 and 44.

Run from the project folder:
    python gru.py all                 # 10 trials -> freeze -> 3 final seeds -> predictions
or step by step:
    python gru.py tune 0  ...  python gru.py tune 9
    python gru.py freeze
    python gru.py final 42 / 43 / 44
    python gru.py export              # rewrite prediction CSVs from saved checkpoints

Outputs (all under results/gru/):
    tuning/trial_XX/{best.pt,history.csv,summary.json}, tuning.csv, frozen.json
    seed_XX/{best.pt,history.csv,summary.json,val_predictions.csv,test_predictions.csv}
Then: python compare_team.py val   (once the MLP files are in results/mlp/)
"""
import argparse
import csv
import json
import platform
import time

import numpy as np
import torch
from torch import nn

from config import BATCH, CAP, FINAL_SEEDS, MAX_EPOCHS, PATIENCE, RESULTS, SENSORS, TRIALS
from evaluate import evaluate, write_predictions
from metrics import scores
from windows import load_inputs

OUT = RESULTS / "gru"


class RULGRU(nn.Module):
    """One unidirectional GRU layer, final hidden state, linear readout x 125 (unbounded)."""

    def __init__(self, hidden):
        super().__init__()
        self.recurrent = nn.GRU(len(SENSORS), hidden, batch_first=True)
        self.readout = nn.Linear(hidden, 1)

    def forward(self, x):                      # x: [N, 30, 14]
        _, last = self.recurrent(x)            # last: [layers, N, hidden]
        return self.readout(last[-1]).squeeze(-1) * CAP


def write_history(path, history):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)


def train(trial, seed, folder):
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)                   # same thread setting as the LSTM runs
    torch.manual_seed(seed)
    training, val = load_inputs("train", "gru"), load_inputs("val", "gru")
    x, y, vx = map(torch.from_numpy, (training["x"], training["y_cap"], val["x"]))
    hidden, lr = TRIALS[trial]
    model = RULGRU(hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_epoch, history = float("inf"), 0, []
    started = time.perf_counter()              # data loading excluded, as in lstm.py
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
        if epoch - best_epoch >= PATIENCE:
            break
    elapsed = time.perf_counter() - started
    write_history(folder / "history.csv", history)
    summary = dict(model="GRU", trial=trial, seed=seed, hidden=hidden, lr=lr,
                   params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                   epochs=epoch, best_epoch=best_epoch, seconds=elapsed,
                   seconds_per_epoch=elapsed / epoch, threads=torch.get_num_threads(),
                   platform=platform.platform(), processor=platform.processor(),
                   python_version=platform.python_version(), torch_version=str(torch.__version__),
                   numpy_version=np.__version__, **history[best_epoch - 1])
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{folder.name}: hidden={hidden} lr={lr} best val RMSE {best:.2f} at epoch {best_epoch}"
          f" ({epoch} epochs, {elapsed:.1f}s)", flush=True)


def freeze():
    summaries = [json.loads((OUT / "tuning" / f"trial_{t:02d}" / "summary.json").read_text())
                 for t in range(len(TRIALS))]
    winner = min(summaries, key=lambda s: (s["RMSE"], s["trial"]))
    write_history(OUT / "tuning.csv", summaries)
    (OUT / "frozen.json").write_text(json.dumps(
        dict(trial=winner["trial"], hidden=winner["hidden"], lr=winner["lr"], seeds=FINAL_SEEDS), indent=2))
    print(f"frozen: trial {winner['trial']} hidden={winner['hidden']} lr={winner['lr']} "
          f"val RMSE {winner['RMSE']:.2f}")


def export():
    torch.set_num_threads(1)
    cfg = json.loads((OUT / "frozen.json").read_text())
    for seed in FINAL_SEEDS:
        folder = OUT / f"seed_{seed}"
        model = RULGRU(cfg["hidden"])
        model.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
        model.eval()
        for split in ("val", "test"):
            d = load_inputs(split, "gru")
            with torch.inference_mode():
                pred = model(torch.from_numpy(d["x"])).numpy()
            write_predictions(folder / f"{split}_predictions.csv", d["keys"], pred)
        val = evaluate("val", folder / "val_predictions.csv")
        assert np.isclose(val["RMSE"], json.loads((folder / "summary.json").read_text())["RMSE"])
        print(f"seed {seed}: val " + "  ".join(f"{k} {v:.2f}" for k, v in val.items()))
        # Test labels are not scored here; use compare_team.py test once all models are frozen.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["tune", "freeze", "final", "export", "all"])
    parser.add_argument("index", nargs="?", type=int)
    args = parser.parse_args()
    if args.stage == "tune":
        if args.index is None or not 0 <= args.index < len(TRIALS):
            parser.error(f"Give a trial index 0-{len(TRIALS) - 1}")
        train(args.index, 42, OUT / "tuning" / f"trial_{args.index:02d}")
    elif args.stage == "freeze":
        freeze()
    elif args.stage == "final":
        if args.index not in FINAL_SEEDS:
            parser.error("Use a registered final seed: 42, 43 or 44")
        trial = json.loads((OUT / "frozen.json").read_text())["trial"]
        train(trial, args.index, OUT / f"seed_{args.index}")
    elif args.stage == "export":
        export()
    else:
        for t in range(len(TRIALS)):
            train(t, 42, OUT / "tuning" / f"trial_{t:02d}")
        freeze()
        trial = json.loads((OUT / "frozen.json").read_text())["trial"]
        for seed in FINAL_SEEDS:
            train(trial, seed, OUT / f"seed_{seed}")
        export()
