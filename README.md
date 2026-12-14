# FD001 remaining useful life experiment

The MLP, GRU and LSTM use the same training engines, sensor order, normalization and prediction endpoints. The package includes FD001 raw files, prepared NumPy arrays, the MLP and LSTM experiments and their checkpoints. The [team handoff PDF](FD001_Team_Handoff.pdf) covers the protocol, validation findings, and the files each teammate should return. See pages 5–6 for the error analysis, pooling experiment, and final comparison commands.

## Validation review

[Read the LSTM findings and see the error-by-stage plot](REVIEW.md). The original LSTM remains the team entry. The extra, validation-only pooling experiment has its own checkpoints and is excluded from the main comparison.

## Start here

Clone the main branch or download its ZIP and open a terminal in the directory containing this README. Create a Python 3.11–3.13 environment, activate it and run:

```sh
python -m pip install -r requirements.txt
python verify.py
python team_example.py mlp
python team_example.py gru
```

The supplied arrays are ready to use. To regenerate them from the bundled raw files, run `python data.py` followed by `python verify.py`. The experiment ran on Apple ARM64 CPU with Python 3.13.5, NumPy 2.5.2, PyTorch 2.7.0 and Matplotlib 3.10.8. Other versions and hardware can produce small numerical differences.

## Use the same loader

```python
from windows import load_inputs
from team_example import training_loader
from evaluate import write_predictions, evaluate

model_name = "gru"                       # or "mlp"
batches = training_loader(model_name, seed=42)
val = load_inputs("val", model_name)
test = load_inputs("test", model_name)
# Training batches yield float32 inputs and capped targets in cycles.
# After implementing and fitting your model, calculate one prediction per row.
# Replace the next two variables with your own prediction vectors.
# write_predictions("val_predictions.csv", val["keys"], val_predictions)
# print(evaluate("val", "val_predictions.csv"))
# write_predictions("test_predictions.csv", test["keys"], test_predictions)
```

Use y_cap for training, y_raw for validation scoring. Predictions are continuous values in cycles, with no rounding or clipping. A model returning [N, 1] should squeeze only the last dimension. The evaluation script aligns predictions by engine and cycle even if rows are shuffled. Duplicate, missing or unexpected keys are errors. The sequence loader returns [N, 30, 14] and the MLP loader returns [N, 14]. Test arrays contain observations and keys only.

## MLP baseline

The [MLP results and reproducibility notes](MLP_RESULTS.md) cover all ten completed trials and the three submitted seeds. The team comparison uses SGD trial 9 in `results/mlp/`. Adam and the seed-sensitivity experiments are exploratory. Run `python mlp.py all` in a fresh copy for a full retraining run. To check a submitted validation result directly, run `python evaluate.py val results/mlp/seed_42/val_predictions.csv`.

MLP and LSTM predictions are included. The GRU predictions are still needed for the three-model comparison. The submitted MLP notes report prior test scoring for the MLP and LSTM. Keep the frozen selections and disclose that prior scoring in the report.

## Teammate return files

For each model, save the three final seeds under `results/mlp/seed_42/` or `results/gru/seed_42/`, substituting 43 and 44 for the other seeds. Each seed directory should contain `val_predictions.csv` and `test_predictions.csv`, both with columns `engine,cycle,pred_RUL`. Include the architecture and settings, trial log, selected epoch, checkpoint, history, trainable parameter count, elapsed training time, epochs run, hardware and software versions. Report time per epoch. Training time in the LSTM summaries includes validation and checkpoint writes through early stopping, excluding data loading. Use the same hardware and thread settings for a direct speed comparison.

Use the same 10-trial budget per model and select by lowest validation RMSE. Train each configuration with seed 42, batch 256, MSE on capped training labels, up to 100 epochs and patience 10; restore the lowest-RMSE checkpoint. Each epoch covers all endpoints once. Refit the winning settings separately with seeds 42, 43 and 44, retaining the same train/validation split. Each final seed keeps its own best validation checkpoint.

## Reproduce the LSTM

In a fresh copy of the project run `python reproduce.py` to regenerate the arrays, verify them, run all ten trials and three final fits, and regenerate predictions and figures. This replaces generated files in that copy. Run `python predict_lstm.py` to regenerate predictions from the bundled checkpoints without retraining. The model uses a single unidirectional LSTM, its final hidden state and a linear scalar readout multiplied by 125. This scaling is part of the readout, not a bound on predictions. All losses and reported predictions are in cycle units (MSE in squared cycles). Dropout and weight decay are zero; Adam uses its default betas. See config.py and lstm.py for exact settings.

## Team evaluation

```sh
python evaluate.py val results/final/seed_42/val_predictions.csv
python compare_team.py val
python compare_team.py test
```

Run the last two commands once all three sets of files have arrived and all model settings and checkpoints are frozen. Each comparison writes per-seed and mean/sample-SD tables, a paired RMSE difference table, and a chart to `results/`. For timing and parameter reporting, include a `summary.json` beside each prediction file with numeric fields `seconds`, `epochs` and `params` (see the [LSTM example](results/final/seed_42/summary.json)). Missing metadata leaves those fields blank. The paired intervals resample engines jointly across models and seeds. Use the frozen predictions for the final comparison. The NASA score sums penalties across engines, so compare it across models on the same split. A larger validation or test set can have a larger total even with a similar per-engine error.

## File map

| Path | Contents |
|---|---|
| raw/ | Official FD001 files and the original archive readme |
| prepared/engine_manifest.csv | Engine split, full trajectory lengths, selected endpoints and counts |
| prepared/preprocessing.json | Feature order, scaler bounds, engine IDs, counts and SHA-256 hashes |
| prepared/*.npz | Training, validation and test inputs plus keys; development labels only |
| results/tuning.csv | All ten tuning trials |
| results/frozen.json | Selected LSTM configuration and final seeds |
| results/tuning/ | Per-trial learning history, checkpoint and summary |
| results/final/ | Three final checkpoints, histories, summaries and prediction files |
| results/results.csv | Three LSTM validation rows |
| results/validation.png | Validation learning curves and actual-versus-predicted RUL |

## Dataset source

NASA Ames Prognostics Center of Excellence, PCoE Turbofan Engine Degradation Simulation. Archive: [CMAPSSData.zip, Zenodo record 15346912](https://zenodo.org/records/15346912). The downloaded archive matched the published MD5 `79a22f36e80606c69d0e9e4da5bb2b7a`. Extract train_FD001.txt, test_FD001.txt, RUL_FD001.txt and readme.txt into raw/ if restoring from the original. Reference: A. Saxena, K. Goebel, D. Simon and N. Eklund, “Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation,” PHM 2008.
