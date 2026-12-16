# Turbofan Remaining Useful Life Prediction

**University of Toronto · ECE1553H Applied Deep Learning · Fall 2026**

**Team:** Yuchen Zhou (shared data and evaluation pipeline, LSTM), Jay Soni (MLP), and Justine Meriel (GRU).

We estimate how many operating cycles a simulated turbofan engine has left using the FD001 subset of NASA C-MAPSS. The project compares a last-cycle MLP baseline against GRU and LSTM models that use 30-cycle sensor windows.

**Start with the [unified experiment review](REVIEW.md)** for the shared protocol, all 30 logged tuning trials, nine frozen runs, and the validation and test comparison.

## Quick start

From a fresh checkout with Python 3.12:

```sh
git clone https://github.com/GitHub-Zho/ece1553-fd001-rul.git
cd ece1553-fd001-rul
python -m venv .venv
# Activate the environment: source .venv/bin/activate (macOS/Linux)
# or .venv\Scripts\Activate.ps1 (Windows PowerShell).
python -m pip install -r requirements.txt
python verify.py
python -m unittest -v test_comparison
python compare_team.py val
```

The repo includes the raw files, prepared inputs, and frozen prediction CSVs, so this workflow does not retrain models or score official test labels. The validation comparison writes per-seed metrics, an aggregate table, paired RMSE differences, and a chart to `results/`. Run `python data.py` only if you need to regenerate the prepared arrays.

## Demo: one prediction from a frozen checkpoint

Run this snippet from the repository root. It reads a trained GRU checkpoint and predicts RUL for the first validation window without changing any files.

```python
import torch
from gru import RULGRU
from windows import load_inputs

val = load_inputs("val", "gru")
model = RULGRU(hidden=8)
model.load_state_dict(torch.load(
    "results/gru/seed_42/best.pt", map_location="cpu", weights_only=True
))
model.eval()
with torch.inference_mode():
    predicted = model(torch.from_numpy(val["x"][:1])).item()
engine, cycle = map(int, val["keys"][0])
actual = val["y_raw"][0]
print(f"Engine {engine}, cycle {cycle}: predicted {predicted:.2f}, actual {actual:.0f} cycles")
```

See [`gru_walkthrough.ipynb`](gru_walkthrough.ipynb) for the full GRU workflow. Use a disposable checkout for retraining or running the walkthrough end to end, because those workflows can replace the bundled results.

## Experimental setup

- **Split and preprocessing:** 80 development engines for training, 20 for validation, and 100 separate official test engines. Scaling is fitted on training engines only. All models use the same 14 sensors and matched `(engine, cycle)` endpoints, with one fixed validation cutoff per engine.
- **Inputs and target:** The MLP uses the last cycle of each window; the GRU and LSTM use all 30 cycles. Training minimizes MSE on RUL targets capped at 125 cycles. Evaluation uses uncapped labels and continuous, unclipped predictions.
- **Selection:** Model configurations were selected using validation RMSE, then refit with seeds 42, 43, and 44. The shared protocol uses batch size 256, at most 100 epochs, and early stopping with patience 10. The MLP uses a different search space from the recurrent models; its tuning notes document the learning-rate retries.

## Frozen validation results

| Model | Validation RMSE (cycles, mean ± sample SD) | Trainable parameters | Frozen results |
| --- | ---: | ---: | --- |
| GRU | **30.00 ± 0.34** | 585 | [`results/gru/`](results/gru/) |
| LSTM | 34.71 ± 3.91 | 777 | [`results/final/`](results/final/) |
| MLP | 40.20 ± 6.83 | 5,185 | [`results/mlp/`](results/mlp/) |

GRU had the lowest mean RMSE and smallest seed-to-seed spread on these 20 validation endpoints. This is a validation result, not a claim about the official test ranking. The MLP comparison changes both architecture and access to sensor history, and run times from different machines are not directly comparable.

The frozen checkpoints and prediction files are kept as submitted, including weaker seeds. When running the official test evaluation, use the frozen predictions (`python compare_team.py test`) and do not use test scores to revise model choices. The [MLP notes](MLP_RESULTS.md) document prior viewing of some MLP and LSTM test scores.

## Repository map

| Path | Purpose |
| --- | --- |
| [`config.py`](config.py), [`data.py`](data.py), [`windows.py`](windows.py) | Shared split, sensor preprocessing and model inputs |
| [`verify.py`](verify.py), [`test_comparison.py`](test_comparison.py) | Data alignment checks and regression tests |
| [`mlp.py`](mlp.py), [`gru.py`](gru.py), [`lstm.py`](lstm.py) | Model implementations |
| [`evaluate.py`](evaluate.py), [`metrics.py`](metrics.py), [`compare_team.py`](compare_team.py) | Endpoint alignment, RMSE/MAE/NASA score and model comparison |
| [`raw/`](raw/), [`prepared/`](prepared/) | FD001 files, prepared arrays, scaler metadata and engine manifest |
| [`REVIEW.md`](REVIEW.md), [`MLP_RESULTS.md`](MLP_RESULTS.md), [`FD001_Team_Handoff.pdf`](FD001_Team_Handoff.pdf) | Unified experiment review, MLP diagnostics, and original team protocol |

## Data and reference

NASA Ames Prognostics Center of Excellence, Turbofan Engine Degradation Simulation (C-MAPSS). Archive: [`CMAPSSData.zip`](https://zenodo.org/records/15346912); see the [original dataset readme](raw/readme.txt) for the FD001 file format. Reference: A. Saxena, K. Goebel, D. Simon, and N. Eklund, “Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation,” PHM 2008.
