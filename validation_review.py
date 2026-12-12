"""Measure stage-specific errors on the 20 validation engines after checkpoint selection."""
import json

import numpy as np
import torch

from config import CAP, FINAL_SEEDS, PREPARED, RESULTS, WINDOW
from data import read_engines
from lstm import RULLSTM, write_history
from metrics import scores
from plots import plot_stages
from pooled_lstm import PooledLSTM
from windows import build_windows, load_inputs


def validation_windows():
    """All complete pre-failure windows, ordered by engine and end cycle."""
    meta = json.loads((PREPARED / "preprocessing.json").read_text())
    lo, hi = np.array(meta["minimum"]), np.array(meta["maximum"])
    engines = read_engines("train")
    windows, keys, rul = [], [], []
    for engine in meta["validation_ids"]:
        raw = engines[engine]
        # Last row is failure. End every diagnostic window strictly before it.
        scaled = ((raw[:-1] - lo) / (hi - lo)).astype("float32")
        windows.append(build_windows(scaled))
        keys.extend((engine, end) for end in range(WINDOW, len(raw)))
        rul.extend(range(len(raw) - WINDOW, 0, -1))
    return np.concatenate(windows), np.asarray(keys), np.asarray(rul)


def stage_errors(keys, truth, pred):
    # Give each engine the same weight within a band, regardless of life length.
    bands = {"1-30": truth <= 30, "31-125": (truth > 30) & (truth <= CAP),
             "126+": truth > CAP}
    for label, mask in bands.items():
        engines = np.unique(keys[mask, 0])
        errors = [pred[mask & (keys[:, 0] == i)] - truth[mask & (keys[:, 0] == i)]
                  for i in engines]
        yield dict(band=label, engines=len(engines), windows=int(mask.sum()),
                   MAE=np.mean([np.abs(d).mean() for d in errors]),
                   RMSE=np.sqrt(np.mean([np.mean(d**2) for d in errors])),
                   bias=np.mean([d.mean() for d in errors]))


def review():
    torch.set_num_threads(1)
    x, keys, y = validation_windows()
    val = load_inputs("val", "lstm")
    lookup = {tuple(k): i for i, k in enumerate(keys)}
    idx = [lookup[tuple(k)] for k in val["keys"]]
    np.testing.assert_array_equal(x[idx], val["x"])
    np.testing.assert_array_equal(y[idx], val["y_raw"])
    stages, endpoints = [], []
    for folder, model_class in (("final", RULLSTM), ("pooled", PooledLSTM)):
        for seed in FINAL_SEEDS:
            run = RESULTS / folder / f"seed_{seed}"
            summary = json.loads((run / "summary.json").read_text())
            model = model_class(summary["hidden"])
            model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
            model.eval()
            with torch.inference_mode():
                pred = model(torch.from_numpy(x)).numpy()
                current = model(torch.from_numpy(val["x"])).numpy()
            np.testing.assert_allclose(pred[idx], current, atol=1e-4)
            metrics = scores(val["y_raw"], current)
            np.testing.assert_allclose(metrics["RMSE"], summary["RMSE"], atol=1e-4)
            squared = (current - val["y_raw"])**2
            endpoints.append(dict(readout=folder, seed=seed, **metrics,
                                  fraction_sse_above_cap=squared[val["y_raw"] > CAP].sum() / squared.sum(),
                                  best_epoch=summary["best_epoch"], epochs=summary["epochs"]))
            for row in stage_errors(keys, y, pred):
                stages.append(dict(readout=folder, seed=seed, **row))
    write_history(RESULTS / "endpoint_review.csv", endpoints)
    write_history(RESULTS / "stage_review.csv", stages)
    plot_stages(stages)


if __name__ == "__main__":
    review()
