"""Refit Adam trial 3 as an exploratory comparison in results/mlp_adam/.

The main MLP is SGD trial 9. The default run uses validation data only.
The optional --with-test exports predictions and does not score test labels.
"""
import argparse
import json

import numpy as np
import torch

import mlp
from config import RESULTS, FINAL_SEEDS
from evaluate import write_predictions
from windows import load_inputs

TRIAL = 3
OUT = RESULTS / "mlp_adam"


def main(with_test):
    for seed in FINAL_SEEDS:
        folder = OUT / f"seed_{seed}"
        mlp.train(TRIAL, seed, folder, predict=False)
        cfg = mlp.TRIALS[TRIAL]
        model = mlp.RULMLP(cfg["layers"], cfg["act"])
        model.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
        model.eval()
        val = load_inputs("val", "mlp")
        with torch.inference_mode():
            write_predictions(folder / "val_predictions.csv", val["keys"],
                              model(torch.from_numpy(val["x"])).numpy())
            if with_test:
                test = load_inputs("test", "mlp")
                write_predictions(folder / "test_predictions.csv", test["keys"],
                                  model(torch.from_numpy(test["x"])).numpy())
    r = [json.loads((OUT / f"seed_{s}" / "summary.json").read_text()) for s in FINAL_SEEDS]
    v = [x["RMSE"] for x in r]
    print(f"Adam trial {TRIAL} val RMSE by seed: {[round(x, 2) for x in v]}  mean {np.mean(v):.2f} SD {np.std(v, ddof=1):.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--with-test", action="store_true")
    main(p.parse_args().with_test)
