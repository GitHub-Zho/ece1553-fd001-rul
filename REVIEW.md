# FD001 experiment review: five-cycle MLP and full-history recurrence

**Group 14 · ECE1553H Applied Deep Learning · Fall 2026**

This benchmark compares the four fixed configurations using the same engine split and seeds. Each run trains for 80 epochs without early stopping, and its checkpoint is selected only by validation RMSE.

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

The split is by **engine**, before any endpoint construction. Training and validation use fixed, disjoint groups of 80 and 20 development engines. Full-history input starts at cycle 1 even for validation engines whose observation endpoint is later. For dense training, endpoints run from cycle 5 through the failure cycle. Stride-5 training instead selects 5, 10, 15, … independently per engine, with no forced extra endpoint at failure. Both MLPs use all five readings in their respective window; stride-5 does not use just one reading from every fifth cycle. All four configurations are evaluated at the same keys, not rounded to multiples of five. See the [endpoint manifest](results_full_history/endpoint_manifest.csv) and [stride training manifest](results_full_history/stride5_training_manifest.csv).

## 2. Architectures and training

- **MLP:** Flatten 5 × 14 into 70 inputs. Two fully connected hidden layers of equal width with ReLU activations, then one linear output. Dense and stride-5 runs use the same architecture and optimizer settings.
- **GRU:** One unidirectional recurrent layer over 14 features per cycle. The reset and update gates control the hidden-state update. A linear readout maps the hidden state at the observed endpoint to one scalar.
- **LSTM:** One unidirectional recurrent layer, also over 14 features per cycle. Input, forget, and output gates control the cell and hidden states. A linear readout uses the hidden state at the observed endpoint.

Recurrent models start at cycle 1 with zero-initialized states for each engine. One unidirectional pass produces estimates for all endpoints: the output at cycle *t* cannot depend on *t+1* or later. A batch contains eight engines with right padding; loss masks skip positions after the end of a trajectory, and evaluation selects the last true observation. This avoids executing overlapping prefixes separately without changing what the readout at any endpoint can use.

Training uses Adam, gradient norm clipping at 5, and MSE on min(RUL, 125)/125. Predictions are scaled back into cycles; the training chart converts MSE back to cycles². Validation RMSE uses uncapped labels, in cycles. Each epoch shuffles engines, not cycles within an engine. All runs complete exactly **80 epochs**. After each epoch, measure uncapped validation RMSE and keep the weights from the lowest value. Continue training through epoch 80 even if that value stops improving. Only the selected checkpoint is scored on the official test.

Widths and learning rate are fixed for this comparison: hidden widths of 32 in both MLP layers, recurrent width 16 for GRU and LSTM, and Adam learning rate 0.008 throughout. These settings were chosen in prior validation runs and were not retuned for the 80-epoch protocol. Run each configuration on seeds 42, 43 and 44. None of the official test scores determined a checkpoint or hyperparameter; the benchmark was used in earlier experiments and is not a newly collected blind test.

### Fixed configurations and final scores

RMSE is measured in cycles. Each result is mean ± sample SD over the three final seeds.

| Model | Fixed width | Adam learning rate | Parameters | Validation RMSE | Official test RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP (dense) | 32 | 0.008 | 3,361 | 33.77 ± 0.37 | 25.23 ± 2.30 |
| MLP (stride-5) | 32 | 0.008 | 3,361 | 33.85 ± 0.17 | 25.57 ± 1.71 |
| GRU | 16 | 0.008 | 1,553 | 25.95 ± 0.59 | 13.04 ± 0.45 |
| LSTM | 16 | 0.008 | 2,065 | 31.71 ± 4.25 | 19.45 ± 6.47 |

**Direct contrasts.** The numbers below are Δ RMSE (first model minus second), with 95% paired engine-bootstrap intervals.

| Pair | Validation | Official test |
| --- | ---: | ---: |
| LSTM − GRU | +5.76 [+2.99, +9.82] | +6.42 [+3.55, +9.26] |
| MLP stride-5 − MLP dense | +0.08 [-0.81, +0.79] | +0.34 [-0.07, +0.71] |

On official test, GRU had lower mean RMSE than LSTM, with a paired interval above zero for LSTM minus GRU. On official test, the paired interval for stride-5 MLP minus dense MLP crosses zero, so the experiment does not clearly separate their mean RMSE.

The best epoch varies across seeds. The GRU selected epochs 57, 71 and 58; the LSTM selected 30, 78 and 49. In LSTM seed 44, validation RMSE was 34.40 cycles at epoch 49 and 43.83 at epoch 80. The final epoch is therefore not a safe substitute for selecting a checkpoint by validation.

## 3. Inspect the training and prediction evidence

- [Score tables and paired intervals](docs/fd001-results.md): validation and official test metrics per seed and mean ± sample SD; tests include a direct LSTM-minus-GRU contrast.
- [Training curves](docs/fd001-training-curves.svg): separate panels show capped training MSE and uncapped validation RMSE. A dot marks each chosen validation checkpoint. Their axes and targets differ, so compare trends rather than subtracting the curves.
- [Engine 7 prediction and signed error](docs/fd001-validation-engine-7.svg) ([full CSV](docs/fd001-validation-engine-7.csv)): all models evaluated every fifth cycle on the same held-out engine, plus the fixed validation cutoff (cycle 56) and final observation. Only cycle 56 contributes to the validation score; the rest is a retrospective illustration, not extra validation cases. Each line is the mean prediction across three seeds.
- [Official test predictions vs. actual RUL](docs/fd001-test-predictions.svg) ([aligned CSV](docs/fd001-test-predictions.csv)): one row per test engine, with every seed's prediction, each model's mean, and actual remaining life supplied by NASA.


Selected rows from the trajectory (three-seed mean predictions, in cycles):

| Cycle | Actual RUL | MLP dense | MLP stride-5 | GRU | LSTM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 254 | 129.81 | 127.48 | 127.90 | 124.86 |
| 10 | 249 | 125.06 | 124.28 | 127.98 | 122.60 |
| 15 | 244 | 129.64 | 128.08 | 127.55 | 123.44 |
| 56 | 203 | 128.80 | 127.45 | 124.42 | 120.15 |
| 100 | 159 | 121.19 | 119.96 | 112.69 | 113.49 |
| 200 | 59 | 82.33 | 84.94 | 52.95 | 66.91 |
| 250 | 9 | 15.10 | 17.22 | 7.82 | 10.98 |
| 259 | 0 | 8.09 | 10.11 | -0.22 | 5.51 |

![Engine 7 true and predicted RUL over the recorded life](docs/fd001-validation-engine-7.svg)

## 4. What the comparison does and does not establish

The stride comparison holds the MLP architecture, input dimensions, optimizer settings, evaluation endpoints and seeds fixed, but reducing the number of training endpoints also changes the data the model sees. The MLP-to-recurrent contrast changes both architecture and history, so it does not isolate the causal benefit of longer history. The GRU-to-LSTM contrast keeps the observed history, hidden width and optimizer settings fixed, but tests only the architectures, widths and learning rates evaluated here. More parameters do not guarantee equal or better validation or test error. Training dynamics, finite data, initialization and the chosen checkpoint can all affect ranking. An interval spanning zero is inconclusive, not evidence of exact equivalence. Engine-bootstrap uncertainty is distinct from the variation across three training seeds.
