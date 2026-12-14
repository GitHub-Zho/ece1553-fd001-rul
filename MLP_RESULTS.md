# MLP baseline results (Person 1)

Input: 14 sensors at the last cycle of each window. Same split, scaling, endpoints, batch 256, MSE on capped labels,
max 100 epochs, patience 10 on validation RMSE (raw RUL), 10 trials at seed 42, then seeds 42/43/44. Readout x125, unbounded.
Use the submitted checkpoints in `results/mlp/` for the team comparison. Run `python mlp.py all` in a fresh copy to repeat training. This replaces the MLP outputs in that copy.

## Tuning (seed 42, 10 trials, selected by validation RMSE)
| Trial | Layers | Act | Optimizer | LR | Params | Epochs | Val RMSE |
|---|---|---|---|---|---|---|---|
| 0 | 64-64 | relu | Adam | 1e-3 | 5,185 | 29 | 36.94 |
| 1 | 64-64 | relu | Adam | 3e-3 | 5,185 | 26 | 37.11 |
| 2 | 128-64 | relu | Adam | 1e-3 | 10,241 | 21 | 37.67 |
| 3 | 128-64 | relu | Adam | 3e-3 | 10,241 | 47 | 36.18 |
| 4 | 64-32 | tanh | Adam | 1e-3 | 3,073 | 26 | 39.61 |
| 5 | 64-32 | tanh | Adam | 3e-3 | 3,073 | 27 | 37.95 |
| 6 | 128-64-32 | relu | Adam | 1e-3 | 12,289 | 27 | 36.24 |
| 7 | 32 | relu | Adam | 3e-3 | 513 | 32 | 38.01 |
| 8 | 128-128 | relu | Adam | 5e-4 | 18,561 | 31 | 37.28 |
| **9** | **64-64** | **relu** | **SGD m=0.9** | **3e-5** | **5,185** | **26** | **35.69** |

Note: trial 9 was first written with SGD lr 1e-2, then 1e-3; both diverged to NaN (the x125 readout amplifies gradients),
so lr was lowered to 3e-5 (1e-4 and 3e-4 also diverged). This was done before any final-seed or test run.

## Selected baseline and validation results

Trial 9 had the lowest seed-42 validation RMSE. Its two 64-unit ReLU layers and linear output have 5,185 trainable parameters. Training used SGD with momentum 0.9 and learning rate 0.00003. The team comparison includes all three submitted seeds.

| Seed | Best epoch | Epochs trained | MAE | RMSE | NASA sum | Training seconds |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 16 | 26 | 28.38 | 35.69 | 1,271.54 | 0.71 |
| 43 | 2 | 12 | 38.57 | 48.05 | 9,792.51 | 0.41 |
| 44 | 24 | 34 | 29.11 | 36.84 | 1,678.81 | 0.87 |
| Mean ± sample SD | | | 32.02 ± 5.69 | 40.20 ± 6.83 | 4,247.62 ± 4,806.33 | |

The submitted notes reported test scores for both the MLP and LSTM before the full three-model comparison. Record this prior access in the final report. The integration checks used validation labels and compared saved test predictions with checkpoint outputs. The model entry follows the original validation selection.

## Seed sensitivity

The [validation-only runs](results/mlp_side/seed_check.csv) showed substantial variability. Four of ten seeds (43, 46, 49 and 50) had validation RMSE above 45 cycles. Extending patience from 10 to 30 improved seed 43 from 48.05 to 45.22. Patience 50 gave the same result. A longer wait alone did not close the gap.

The Adam reference (trial 3) achieved validation RMSE of 36.18, 36.30 and 36.62 across seeds 42–44. This comparison also changes layer widths and learning rate, so it cannot isolate the effect of the optimizer. The reference and sensitivity runs live in `results/mlp_adam/` and `results/mlp_side/`. Use `python mlp_seed_check.py` and `python mlp_adam_alternative.py` to rerun them in a fresh copy.

## Reproducibility

The submitted runs used Linux x86-64 and PyTorch 2.15.0+cu132 with one CPU thread. Loading the original three checkpoints on macOS ARM64 with PyTorch 2.7.0 reproduced the supplied validation and test predictions within 0.00001 cycles. Training from scratch on the Mac selected trial 9 again, with validation RMSE of 35.69, 48.05 and 44.83. Seed 44 differed substantially from the supplied run. For comparison, use the saved predictions, identify the environment, and compare speed only under matched hardware and software.
