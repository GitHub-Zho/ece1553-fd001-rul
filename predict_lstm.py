"""Export predictions and validation metrics for the frozen LSTM checkpoints."""
import csv
import json
import numpy as np
import torch
from config import FINAL_SEEDS, RESULTS
from evaluate import write_predictions, evaluate
from lstm import RULLSTM
from windows import load_inputs


def export():
    torch.set_num_threads(1)
    records = []
    cfg = json.loads((RESULTS / "frozen.json").read_text())
    for seed in FINAL_SEEDS:
        folder = RESULTS / "final" / f"seed_{seed}"
        model = RULLSTM(cfg["hidden"])
        model.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
        model.eval()
        summary = json.loads((folder / "summary.json").read_text())
        for split in ("val", "test"):
            d = load_inputs(split, "lstm")
            with torch.inference_mode():
                pred = model(torch.from_numpy(d["x"])).numpy()
            write_predictions(folder / f"{split}_predictions.csv", d["keys"], pred)
        row = dict(model="LSTM", seed=seed, split="val", **evaluate("val", folder / "val_predictions.csv"),
                   train_time=summary["seconds"], params=summary["params"])
        assert np.isclose(row["RMSE"], summary["RMSE"])
        records.append(row)
    with (RESULTS / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    export()
