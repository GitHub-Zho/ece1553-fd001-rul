# FD001 experiment review: five-cycle MLP and full-history recurrence

**Group 14 · ECE1553H Applied Deep Learning · Fall 2026**

This document records the revised engineering experiment and links its reproducible evidence. Its headline comparison uses only the new runs.

## 1. From the raw sensor record to an RUL prediction

Each engine trajectory is a simulated run under FD001's single operating condition and fault mode. Each row supplies one cycle. We use sensor indices **2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20 and 21**. Fit min–max scaling to the training engines; apply those same bounds to validation and test without clipping. Each model predicts one scalar, the number of cycles remaining at the input endpoint. It does not forecast subsequent sensor readings.

| Engine 7, cycle 56 | Observed input | True RUL |
| --- | --- | ---: |
| Either MLP training variant | Cycles 52–56 × 14 sensors, flattened chronologically | 203 |
| GRU and LSTM | Cycles 1–56 × 14 sensors | 203 |

The engine fails at cycle 259. Its actual RUL at 56 is 259 − 56, or 203. If this were a training endpoint, the loss would use min(203, 125) = 125. Validation uses 203. The model's linear output is not clipped at 125.

| Split | Engines | Scored/training endpoints | Full history length in cycles: min / median / max |
| --- | ---: | ---: | ---: |
| Dense training (MLP, GRU, LSTM) | 80 | 16,207 | 5 / 106 / 362 |
| Stride-5 MLP training | 80 | 3,273 | Five observed rows enter each MLP sample |
| Validation | 20 | 20, one saved cutoff per engine | 30 / 95 / 185 |
| NASA official test | 100 | 100, last reported cycle per engine | 31 / 133.5 / 303 |

The split is by **engine**, before any endpoint construction. The original 80/20 membership and fixed validation cutoff keys are preserved for continuity; a minimum validation cutoff of 30 is a property of those saved keys, not a restriction on the history seen by the models. For dense training, endpoints run from cycle 5 through the failure cycle. Stride-5 training instead selects 5, 10, 15, … independently per engine, with no forced extra endpoint at failure. Both MLPs use all five readings in their respective window; stride-5 does not use just one reading from every fifth cycle. All four configurations are evaluated at the same keys, not rounded to multiples of five. See the [endpoint manifest](results_full_history/endpoint_manifest.csv) and [stride training manifest](results_full_history/stride5_training_manifest.csv).

## 2. Architectures and training

- **MLP:** Flatten 5 × 14 into 70 inputs. Two fully connected hidden layers of equal width with ReLU activations, then one linear output. Dense and stride-5 runs use the same architecture and candidate grid.
- **GRU:** One unidirectional recurrent layer over 14 features per cycle. The reset and update gates control the hidden-state update. A linear readout maps the hidden state at the observed endpoint to one scalar.
- **LSTM:** One unidirectional recurrent layer, also over 14 features per cycle. Input, forget, and output gates control the cell and hidden states. A linear readout uses the hidden state at the observed endpoint.

Recurrent models start at cycle 1 with zero-initialized states for each engine. One unidirectional pass produces estimates for all endpoints: the output at cycle *t* cannot depend on *t+1* or later. A batch contains eight engines with right padding; loss masks skip positions after the end of a trajectory, and evaluation selects the last true observation. This avoids executing overlapping prefixes separately without changing what the readout at any endpoint can use.

Training uses Adam, gradient norm clipping at 5, and MSE on min(RUL, 125)/125. Predictions are scaled back into cycles; the training chart converts MSE back to cycles². Validation RMSE uses uncapped labels, in cycles. Each epoch shuffles engines, not cycles within an engine. Up to 80 epochs are allowed; save the lowest validation RMSE and stop after 10 epochs with no improvement, unless the 80-epoch limit comes first.

Each configuration has four seed-42 tuning trials: learning rates 0.003 and 0.008 crossed with two widths. MLP uses 32 and 64; GRU/LSTM use 8 and 16. Width controls each hidden layer for the MLP and the recurrent layer for the GRU/LSTM. Select the lowest validation RMSE, freeze settings, reuse the winning seed-42 fit, and fit seeds 43 and 44. The official test was scored after all selections and final checkpoints were frozen for this revision. The benchmark itself had been seen in earlier work; it is not newly collected blind data.

### Selected configurations and final scores

RMSE is measured in cycles. Each result is mean ± sample SD over the three final seeds.

| Model | Selected width | Adam learning rate | Parameters | Validation RMSE | Official test RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP (dense) | 32 | 0.008 | 3,361 | 34.03 ± 0.38 | 26.79 ± 1.00 |
| MLP (stride-5) | 32 | 0.008 | 3,361 | 34.21 ± 0.45 | 26.79 ± 1.43 |
| GRU | 16 | 0.008 | 1,553 | 28.35 ± 4.75 | 16.24 ± 5.98 |
| LSTM | 16 | 0.008 | 2,065 | 32.52 ± 4.73 | 21.47 ± 7.74 |

**Direct contrasts.** The numbers below are Δ RMSE (first model minus second), with 95% paired engine-bootstrap intervals.

| Pair | Validation | Official test |
| --- | ---: | ---: |
| LSTM − GRU | +4.17 [+1.27, +8.31] | +5.23 [+3.19, +7.22] |
| MLP stride-5 − MLP dense | +0.18 [-0.29, +0.58] | -0.01 [-0.21, +0.19] |

On official test, GRU had lower mean RMSE than LSTM, with a paired interval above zero for LSTM minus GRU. On official test, the paired interval for stride-5 MLP minus dense MLP crosses zero, so the experiment does not clearly separate their mean RMSE.

For an example of checkpoint sensitivity, the full-history LSTM picked epoch 18 for seed 42 and epoch 66 for seed 43. For seed 42, training capped MSE fell after its best checkpoint while uncapped validation RMSE rose. That is a divergence in the logged curves, not proof of a single cause.

<details>
<summary>All 16 validation-only tuning trials</summary>

| Model | Width | LR | Validation RMSE | Best / last epoch |
| --- | ---: | ---: | ---: | ---: |
| MLP (dense) | 32 | 0.003 | 34.83 | 19 / 29 |
| MLP (dense) | 32 | 0.008 | 33.84 | 19 / 29 |
| MLP (dense) | 64 | 0.003 | 34.87 | 19 / 29 |
| MLP (dense) | 64 | 0.008 | 36.82 | 2 / 12 |
| MLP (stride-5) | 32 | 0.003 | 34.85 | 19 / 29 |
| MLP (stride-5) | 32 | 0.008 | 34.15 | 19 / 29 |
| MLP (stride-5) | 64 | 0.003 | 34.79 | 19 / 29 |
| MLP (stride-5) | 64 | 0.008 | 36.87 | 2 / 12 |
| GRU | 8 | 0.003 | 33.47 | 44 / 54 |
| GRU | 8 | 0.008 | 29.21 | 55 / 65 |
| GRU | 16 | 0.003 | 27.35 | 78 / 80 |
| GRU | 16 | 0.008 | 25.61 | 57 / 67 |
| LSTM | 8 | 0.003 | 35.94 | 15 / 25 |
| LSTM | 8 | 0.008 | 35.84 | 18 / 28 |
| LSTM | 16 | 0.003 | 35.97 | 10 / 20 |
| LSTM | 16 | 0.008 | 35.11 | 18 / 28 |

</details>

## 3. Inspect the training and prediction evidence

- [Score tables and paired intervals](docs/fd001-results.md): validation and official test metrics per seed and mean ± sample SD; tests include a direct LSTM-minus-GRU contrast.
- [Training curves](docs/fd001-training-curves.svg): separate panels show capped training MSE and uncapped validation RMSE. A dot marks each chosen validation checkpoint. Their axes and targets differ, so compare trends rather than subtracting the curves.
- [Engine 7 prediction and signed error](docs/fd001-validation-engine-7.svg) ([full CSV](docs/fd001-validation-engine-7.csv)): all models evaluated every fifth cycle on the same held-out engine, plus the fixed validation cutoff (cycle 56) and final observation. Only cycle 56 contributes to the validation score; the rest is a retrospective illustration, not extra validation cases. Each line is the mean prediction across three seeds.
- [Official test predictions vs. actual RUL](docs/fd001-test-predictions.svg) ([aligned CSV](docs/fd001-test-predictions.csv)): one row per test engine, with every seed's prediction, each model's mean, and actual remaining life supplied by NASA.


Selected rows from the trajectory (three-seed mean predictions, in cycles):

| Cycle | Actual RUL | MLP dense | MLP stride-5 | GRU | LSTM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 254 | 132.33 | 131.18 | 128.48 | 125.09 |
| 10 | 249 | 126.62 | 125.89 | 129.69 | 124.98 |
| 15 | 244 | 131.39 | 130.30 | 130.16 | 127.31 |
| 56 | 203 | 131.12 | 129.62 | 125.47 | 125.06 |
| 100 | 159 | 122.93 | 122.07 | 114.16 | 120.22 |
| 200 | 59 | 84.87 | 85.66 | 60.54 | 77.06 |
| 250 | 9 | 18.01 | 18.23 | 10.13 | 13.22 |
| 259 | 0 | 12.99 | 13.97 | 0.47 | 6.12 |

![Engine 7 true and predicted RUL over the recorded life](docs/fd001-validation-engine-7.svg)

## 4. What the comparison does and does not establish

The stride comparison holds the MLP architecture, input dimensions, optimization grid, evaluation endpoints and seeds fixed, but reducing the number of training endpoints also changes the data the model sees. The MLP-to-recurrent contrast changes both architecture and history, so it does not isolate the causal benefit of longer history. The GRU-to-LSTM contrast keeps the observed history and search grid fixed, but tests only the architectures, widths and learning rates evaluated here. More parameters do not guarantee equal or better validation or test error. Training dynamics, finite data, initialization and the chosen checkpoint can all affect ranking. An interval spanning zero is inconclusive, not evidence of exact equivalence. Engine-bootstrap uncertainty is distinct from the variation across three training seeds.

## 5. Could the patience rule hold back a model?

The [matched 80-epoch ablation](docs/fd001-patience-ablation.md) tests this directly without changing the inputs or selecting new hyperparameters. It reports both the best validation checkpoint within the longer run and epoch 80 itself, and keeps this sensitivity analysis separate from the main benchmark.
