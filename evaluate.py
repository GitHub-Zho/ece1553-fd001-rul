"""Score teammate CSVs by engine and endpoint, independent of file ordering."""
import argparse
import csv
from pathlib import Path
import numpy as np
from config import RAW
from metrics import scores
from windows import load_inputs


def write_predictions(path, keys, predictions):
    predictions = np.asarray(predictions)
    if predictions.shape != (len(keys),) or not np.isfinite(predictions).all():
        raise ValueError("Expected one finite prediction per endpoint")
    with Path(path).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["engine", "cycle", "pred_RUL"])
        for (engine, cycle), prediction in zip(keys, predictions):
            w.writerow([int(engine), int(cycle), float(prediction)])


def read_predictions(split, path):
    data = load_inputs(split, "mlp")
    keys = list(map(tuple, data["keys"]))
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    pred = {(int(r["engine"]), int(r["cycle"])):float(r["pred_RUL"]) for r in rows}
    if len(rows) != len(keys) or set(pred) != set(keys):
        raise ValueError("Prediction keys must match every expected engine and cycle exactly once")
    values = np.array([pred[k] for k in keys])
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite prediction in {path}")
    return values


def reference_data(split):
    data = load_inputs(split, "mlp")
    y = data.get("y_raw")
    if split == "test":
        rul = np.loadtxt(RAW / "RUL_FD001.txt")
        if rul.shape != (100,):
            raise ValueError("Expected one official RUL per test engine")
        y = rul[data["keys"][:, 0] - 1]
    return y


def evaluate(split, path):
    prediction = read_predictions(split, path)
    return scores(reference_data(split), prediction)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["val", "test"])
    p.add_argument("predictions", type=Path)
    args = p.parse_args()
    print(evaluate(args.split, args.predictions))
