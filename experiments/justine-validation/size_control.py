"""SIDE CONTROL (run after run_all.py): is the effect of window length really just "more weights"?

Input size grows with W, so the first layer of a W=30 network has far more weights than a W=1 network.
This script separates window length from parameter count in both directions, using the frozen winners:
  A. W=1  network widened so its parameter count matches the frozen W=30 winner (same layers, lr, regularization as W=1's winner)
  B. W=30 network narrowed so its parameter count matches the frozen W=1 winner (same layers, lr, regularization as W=30's winner)
Each is trained with the 3 final seeds. These are extra diagnostic models, not tuned and not used to select anything.
The test set is scored for them as a descriptive side result.
Writes results/size_control.csv.   Usage: python size_control.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import search_space, train  # noqa: E402
from common.data import build  # noqa: E402
from common.evaluate import scores  # noqa: E402
from common.model import WindowMLP, predict_cycles  # noqa: E402
from common.settings import FINAL_SEEDS, N_SENSORS, RESULTS  # noqa: E402


def count(n_inputs, layers, width):
    return sum(p.numel() for p in WindowMLP(n_inputs, layers, width, 0).parameters())


def frozen_cfg(W):
    cid = json.loads((RESULTS / f"w{W:02d}" / "frozen.json").read_text())["config"]
    return search_space.CONFIGS[cid - 1]


def width_for(target, n_inputs, layers):
    return min(range(2, 2048), key=lambda w: abs(count(n_inputs, layers, w) - target))


def main():
    rows = []
    for W, other in ((1, 30), (30, 1)):
        base, ref = frozen_cfg(W), frozen_cfg(other)
        target = count(N_SENSORS * other, ref["layers"], ref["width"])
        width = width_for(target, N_SENSORS * W, base["layers"])
        cfg = dict(base, width=width, id=f"{base['id']}_matched_to_W{other}")
        d = build(W)
        for seed in FINAL_SEEDS:
            model, rec, _, _, _ = train.train_run(W, cfg, seed)
            test = scores(d["y_test"], predict_cycles(model, d["x_test"]))
            rows.append(dict(window=W, matched_to_window=other, width=width, params=rec["params"], target_params=target, seed=seed,
                             dense_val_RMSE=round(rec["dense_val_RMSE"], 2), test_RMSE=round(test["RMSE"], 2), test_MAE=round(test["MAE"], 2)))
            print(rows[-1], flush=True)
    train.write_csv(RESULTS / "size_control.csv", rows)
    for W in (1, 30):
        r = [x["test_RMSE"] for x in rows if x["window"] == W]
        print(f"W={W} at matched size: test RMSE {np.mean(r):.2f} ± {np.std(r, ddof=1):.2f}")


if __name__ == "__main__":
    main()
