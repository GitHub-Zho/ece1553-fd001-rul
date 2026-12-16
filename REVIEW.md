# FD001 experiment review: MLP, GRU, and LSTM

ECE1553H Applied Deep Learning · University of Toronto

Yuchen Zhou (shared data and evaluation pipeline, LSTM), Jay Soni (MLP), and Justine Meriel (GRU)

**Question:** Can models that see recent sensor history estimate turbofan remaining useful life (RUL) more accurately than a baseline that sees one snapshot? On FD001, the GRU had the lowest mean RMSE on both validation (**30.00 cycles**) and official test (**15.80 cycles**). It also had the smallest spread across the three final seeds. The comparison changes both input history and architecture, so it does not identify which change caused the gain.

[Quick start](README.md) · [Shared protocol](#2-shared-data-and-training-protocol) · [Models and tuning](#3-models-and-tuning) · [Results](#4-results-from-the-frozen-checkpoints) · [Reproduction](#6-reproduce-and-audit) · [All 30 trials](#appendix-all-30-logged-trials)

## 1. From a sensor record to one prediction

At cycle 56, the question is **how many cycles remain**, not what each sensor will read at cycle 57. The MLP reads the 14 sensor values at cycle 56. The GRU and LSTM read 14 values per cycle from cycles 27 through 56. The input ends at the same point for all three. Each model outputs one number in cycles.

For example, validation engine 7 is cut off at cycle 56 and its complete development record ends at cycle 259. Its true RUL there is 203 cycles. The model only gets the prefix ending at 56; we use the known failure cycle to calculate the target. The saved seed-42 GRU predicts 123.90 cycles for that example. The [README demo](README.md#demo-one-prediction-from-a-frozen-checkpoint) reproduces it without retraining.

The **cutoff** is the last cycle supplied to the model. The **125-cycle cap** affects the target used for training: a training example with true RUL 203 uses 125 in the loss, while one with RUL 80 uses 80. Validation and test use the uncapped answers. The output layer is linear and scaled by 125; it can predict above 125. Treating long horizons alike simplifies the training target but can make long RUL harder to estimate precisely.

## 2. Shared data and training protocol

| Split | Engines | Prediction endpoints | Where the answer comes from |
| --- | ---: | --- | --- |
| Training | 80 | Every endpoint from cycle 30 through failure; 14,207 windows | Failure cycle minus endpoint, capped at 125 for MSE |
| Validation | 20 separate development engines | One fixed sampled endpoint per engine, from cycle 30 up to but excluding failure | Failure cycle minus endpoint, uncapped |
| Official test | 100 separate engines | Last cycle available in each already-shortened trajectory | NASA's separately supplied uncapped RUL labels |

The development split is by engine (seed 42), and the validation cutoff generator uses seed 1553. We use sensors 2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, and 21. Min–max scaling is fitted on training engines only and applied without clipping. Engine splits avoid sharing overlapping windows across training and validation. All models use the same sensor ordering, splits, and `(engine, cycle)` keys. The MLP takes the last row of the same window; starting it at cycle 30 keeps its training endpoints matched to the recurrent models. Thirty cycles was fixed for this comparison, not selected in a window-length sweep.

**Recipe:** Start each logged tuning run with seed 42, shuffle the training windows, use batch size 256 and mean squared error on capped labels, and train for at most 100 epochs. Check uncapped validation RMSE after each epoch. Save the checkpoint at a new minimum and stop after 10 epochs without improvement. Choose the configuration with the lowest saved validation RMSE, freeze it, and refit with seeds 42, 43, and 44. Each refit keeps its own best checkpoint. These are three training runs on one fixed split, not three folds of cross-validation. The training loss is in cycles squared; evaluation RMSE and MAE are in cycles.

Sources: [configuration](config.py), [preprocessing](data.py), [window construction](windows.py), [engine manifest](prepared/engine_manifest.csv), and [data checks](verify.py).

## 3. Models and tuning

| Model | Input per endpoint | Winning architecture and optimizer | Winning trial | Parameters | Seed-42 tuning RMSE |
| --- | --- | --- | ---: | ---: | ---: |
| [MLP](mlp.py) | 14 values at the endpoint | 64 → 64 hidden units, ReLU, SGD with momentum 0.9, LR 0.00003 | 9 | 5,185 | 35.69 |
| [GRU](gru.py) | 30 × 14 | One unidirectional layer, 8 hidden units, Adam, LR 0.008 | 4 | 585 | 29.79 |
| [LSTM](lstm.py) | 30 × 14 | One unidirectional layer, 8 hidden units, Adam, LR 0.005 | 3 | 777 | 30.20 |

- **MLP.** The snapshot flows through dense layers to a scalar readout. The 10 logged configurations vary depth, width, activation, optimizer, and learning rate; they are not a Cartesian grid. Some proposed SGD learning rates diverged and were retried before the final SGD setting was logged. The [MLP notes](MLP_RESULTS.md) give the retry and seed-sensitivity details.
- **GRU.** A gated state updates as each cycle is read, and the final hidden state feeds the scalar readout. The grid crosses hidden sizes **8 and 16** with learning rates **0.001, 0.002, 0.003, 0.005, and 0.008**. Adam and the one-layer design stay fixed. See the [walkthrough notebook](gru_walkthrough.ipynb) for the training and export workflow.
- **LSTM.** An LSTM maintains a separate cell state in addition to its hidden state. The benchmark uses the final hidden state for the readout and searches the same grid as GRU, keeping Adam and the one-layer design fixed. The [LSTM diagnostics](LSTM_REVIEW.md) preserve the original error-by-horizon analysis.

All three used the same selection metric and logged 10 configurations each. That does not make the search spaces or total tuning effort identical. The reported settings are the best among those evaluated, not a claim of optimality.

## 4. Results from the frozen checkpoints

### Per-seed results and stopping behavior

| Model | Seed | Best / last epoch | Val RMSE | Val MAE | Val NASA | Test RMSE | Test MAE | Test NASA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP | [42](results/mlp/seed_42/summary.json) | 16 / 26 | 35.69 | 28.38 | 1271.54 | 21.24 | 16.68 | 2306.38 |
| MLP | [43](results/mlp/seed_43/summary.json) | 2 / 12 | 48.05 | 38.57 | 9792.51 | 43.67 | 35.94 | 41298.60 |
| MLP | [44](results/mlp/seed_44/summary.json) | 24 / 34 | 36.84 | 29.11 | 1678.81 | 21.70 | 17.05 | 2670.46 |
| GRU | [42](results/gru/seed_42/summary.json) | 34 / 44 | 29.79 | 22.13 | 742.12 | 16.42 | 12.39 | 567.51 |
| GRU | [43](results/gru/seed_43/summary.json) | 32 / 42 | 29.80 | 22.62 | 698.60 | 15.38 | 12.00 | 439.65 |
| GRU | [44](results/gru/seed_44/summary.json) | 13 / 23 | 30.39 | 23.27 | 759.25 | 15.60 | 11.84 | 482.04 |
| LSTM | [42](results/final/seed_42/summary.json) | 46 / 56 | 30.20 | 22.60 | 718.10 | 15.27 | 11.71 | 416.21 |
| LSTM | [43](results/final/seed_43/summary.json) | 5 / 15 | 37.18 | 29.04 | 1531.01 | 21.15 | 15.36 | 2017.57 |
| LSTM | [44](results/final/seed_44/summary.json) | 2 / 12 | 36.76 | 29.02 | 1393.14 | 21.38 | 15.63 | 1957.52 |

![Validation RMSE curves for all three models and seeds on the same axes. Dots mark the best saved epoch.](docs/fd001-validation-curves.svg)

The dots show which checkpoints were used for prediction. For example, GRU seed 42 reached its best validation RMSE at epoch 34 and stopped at 44. LSTM seed 44 reached its best value at epoch 2 and stopped at 12. Early stopping measures time since the **last improvement**, not the absolute number of epochs each run must train.

### Aggregate performance

Each cell is the mean ± **sample standard deviation across seeds**. We calculate each metric on the engines for one seed, then summarize the three seed-level values. Lower is better. For the NASA score, overestimating remaining life is penalized more than underestimating by the same amount; the score is summed across engines. Compare NASA scores within a split, not across splits with different engine counts.

| Model | Split | RMSE (cycles) | MAE (cycles) | NASA score (sum) |
| --- | --- | ---: | ---: | ---: |
| MLP | Validation | 40.20 ± 6.83 | 32.02 ± 5.69 | 4247.62 ± 4806.33 |
| GRU | Validation | 30.00 ± 0.34 | 22.67 ± 0.57 | 733.32 ± 31.27 |
| LSTM | Validation | 34.71 ± 3.91 | 26.89 ± 3.71 | 1214.08 ± 435.03 |
| MLP | Test | 28.87 ± 12.82 | 23.22 ± 11.01 | 15425.15 ± 22407.80 |
| GRU | Test | 15.80 ± 0.55 | 12.08 ± 0.29 | 496.40 ± 65.13 |
| LSTM | Test | 19.27 ± 3.47 | 14.23 ± 2.19 | 1463.77 ± 907.71 |

### Paired comparison on the same engines

| Split | Model vs MLP | RMSE difference | 95% paired interval |
| --- | --- | ---: | ---: |
| Validation | GRU | -10.20 | [-14.09, -6.91] |
| Validation | LSTM | -5.48 | [-8.87, -2.20] |
| Test | GRU | -13.07 | [-16.60, -9.65] |
| Test | LSTM | -9.60 | [-11.95, -7.16] |

Differences are model minus MLP in RMSE cycles; negative favors the recurrent model. [The comparison script](compare_team.py) uses 5,000 paired bootstrap draws, resampling the same engine indices across models and seeds within each split. The resulting 95% percentile intervals describe engine-to-engine sampling variability **conditional on these fitted models**. They are separate from the SD across retraining seeds. The script does not report a GRU-vs-LSTM interval, so a lower GRU mean should not be presented as a tested significance claim against LSTM. LSTM was better on official test seed 42 (15.27 vs 16.42), despite GRU's better three-seed mean.

## 5. What the results support

- **GRU leads this benchmark.** It had the lowest mean RMSE in both splits with 585 parameters. Both recurrent models beat this snapshot baseline on average, but the MLP also differs in architecture and tuning space. A cleaner test of history would keep the model family fixed and vary its input window.
- **The MLP baseline is seed-sensitive.** Its seed-43 validation RMSE was 48.05, and its test RMSE was 43.67. Keep that run in the comparison. The side experiments found that longer patience helped some runs but did not remove the instability; they do not isolate the optimizer as the cause. The alternative Adam baseline was exploratory.
- **Near-failure behavior is not captured by aggregate RMSE alone.** The LSTM diagnostic reused its validation engines and examined overlapping windows at shorter horizons. For windows with 1–30 cycles left, it overestimated RUL by 5.22 cycles on average. The exploratory LSTM pooling variant reached validation RMSE 35.10 ± 4.70 vs 34.71 ± 3.91 for the original readout. Neither diagnostic is an independent held-out comparison, and the repo does not show equivalent horizon or pooling tests for all three models.
- **Validation and test differ.** Six of 20 validation targets exceed 125 cycles and none are at 30 cycles or below; the official test has 11 of 100 above 125 and 25 of 100 at 30 or below. Their different cutoffs and target distributions can help explain the lower test RMSE. That gap alone does not indicate better generalization.
- **Test and timing caveats.** The MLP notes document viewing some MLP and LSTM test scores before the final comparison. The model configurations were selected by validation RMSE and the frozen runs are retained; the test was not scored only once. Training timing was recorded in different environments and should not be used to rank speed.

## 6. Reproduce and audit

Install dependencies using the [quick start](README.md#quick-start). Verify the data and re-score the saved prediction files; these commands **do not retrain**:

```sh
python verify.py
python -m unittest -v test_comparison
python compare_team.py val
python compare_team.py test
```

The last two commands generate per-seed CSVs, summary CSVs, paired intervals, and a comparison chart in `results/`. The evaluator checks that each saved prediction matches the expected engine and endpoint before scoring. [Validation/test label loading](evaluate.py) and [metric definitions](metrics.py) document the calculation.

To repeat training, use a **separate checkout** because these commands overwrite outputs. For MLP, the verified saved results are the comparison reference: the notes report that a fresh retrain on another environment did not reproduce seed 44.

| Model | Retrain and export | Frozen config and run records |
| --- | --- | --- |
| MLP | `python mlp.py all` | [Config](results/mlp/frozen.json) · [Trial log](results/mlp/tuning.csv) · [Runs](results/mlp/) |
| GRU | `python gru.py all` | [Config](results/gru/frozen.json) · [Trial log](results/gru/tuning.csv) · [Runs](results/gru/) |
| LSTM | `python reproduce.py` (also rebuilds inputs) | [Config](results/frozen.json) · [Trial log](results/tuning.csv) · [Runs](results/final/) |

Each seed directory contains the epoch history, summary, checkpoint, and prediction CSVs for both splits. For LSTM inference without training, `python predict_lstm.py` regenerates prediction CSVs from the saved checkpoints. See [source and dataset reference](README.md#data-and-reference).

## Appendix: all 30 logged trials

The tables show each run's minimum validation RMSE, not the RMSE at its stopping epoch. All trials use seed 42. Bold marks each model's frozen configuration.

### MLP

| Trial | Hidden layers | Activation | Optimizer | LR | Parameters | Best / last epoch | Val RMSE |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 0 | 64-64 | relu | ADAM | 0.001 | 5185 | 19 / 29 | 36.94 |
| 1 | 64-64 | relu | ADAM | 0.003 | 5185 | 16 / 26 | 37.11 |
| 2 | 128-64 | relu | ADAM | 0.001 | 10241 | 11 / 21 | 37.67 |
| 3 | 128-64 | relu | ADAM | 0.003 | 10241 | 37 / 47 | 36.18 |
| 4 | 64-32 | tanh | ADAM | 0.001 | 3073 | 16 / 26 | 39.61 |
| 5 | 64-32 | tanh | ADAM | 0.003 | 3073 | 17 / 27 | 37.95 |
| 6 | 128-64-32 | relu | ADAM | 0.001 | 12289 | 17 / 27 | 36.24 |
| 7 | 32 | relu | ADAM | 0.003 | 513 | 22 / 32 | 38.01 |
| 8 | 128-128 | relu | ADAM | 0.0005 | 18561 | 21 / 31 | 37.28 |
| **9** | 64-64 | relu | SGD (momentum 0.9) | 3e-05 | 5185 | 16 / 26 | **35.69** |

### GRU

| Trial | Hidden units | LR | Parameters | Best / last epoch | Val RMSE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 8 | 0.001 | 585 | 45 / 55 | 31.52 |
| 1 | 8 | 0.002 | 585 | 34 / 44 | 31.03 |
| 2 | 8 | 0.003 | 585 | 33 / 43 | 31.24 |
| 3 | 8 | 0.005 | 585 | 11 / 21 | 32.09 |
| **4** | 8 | 0.008 | 585 | 34 / 44 | **29.79** |
| 5 | 16 | 0.001 | 1553 | 23 / 33 | 32.06 |
| 6 | 16 | 0.002 | 1553 | 11 / 21 | 31.45 |
| 7 | 16 | 0.003 | 1553 | 11 / 21 | 30.24 |
| 8 | 16 | 0.005 | 1553 | 11 / 21 | 30.45 |
| 9 | 16 | 0.008 | 1553 | 11 / 21 | 31.39 |

### LSTM

| Trial | Hidden units | LR | Parameters | Best / last epoch | Val RMSE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 8 | 0.001 | 777 | 24 / 34 | 37.37 |
| 1 | 8 | 0.002 | 777 | 8 / 18 | 37.01 |
| 2 | 8 | 0.003 | 777 | 8 / 18 | 37.01 |
| **3** | 8 | 0.005 | 777 | 46 / 56 | **30.20** |
| 4 | 8 | 0.008 | 777 | 8 / 18 | 36.84 |
| 5 | 16 | 0.001 | 2065 | 21 / 31 | 32.29 |
| 6 | 16 | 0.002 | 2065 | 21 / 31 | 31.70 |
| 7 | 16 | 0.003 | 2065 | 21 / 31 | 32.04 |
| 8 | 16 | 0.005 | 2065 | 22 / 32 | 32.40 |
| 9 | 16 | 0.008 | 2065 | 24 / 34 | 32.12 |
