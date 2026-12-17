# FD001 experiment review: five-cycle MLP and full-history recurrence

**Group 14 · ECE1553H Applied Deep Learning · Fall 2026**

This benchmark compares the four fixed configurations using the same engine split and seeds. Each run trains for 80 epochs without early stopping, and its checkpoint is selected only by validation RMSE.

## 1. Dataset and how we use it

### 1.1 What NASA provides

FD001 is one subset of the [NASA turbofan engine degradation simulation benchmark](https://c3.ndc.nasa.gov/dashlink/resources/139/). It represents one simulated operating condition and one degradation mode, high-pressure compressor degradation. These are **simulated engine histories**, not measured fleet maintenance records. A cycle is the engine's integer operating-time index; RUL is measured in these cycles, not in hours.

A sensor row has 26 whitespace-separated values: **engine ID, cycle number, three operating settings, and 21 sensor readings**. The engine ID and cycle number are used to group and order observations and to locate the prediction endpoint. Neither they nor the operating settings enter the feature vector. Engine IDs start at 1 separately in the development and test files: development engine 1 and test engine 1 are different simulated engines.

| Included file | Verified contents | How this experiment uses it |
| --- | --- | --- |
| [`train_FD001.txt`](raw/train_FD001.txt) | 20,631 rows from 100 complete run-to-failure engines | Split by engine into 80 training and 20 validation engines; derive labels from the known failure cycle |
| [`test_FD001.txt`](raw/test_FD001.txt) | 13,096 rows from 100 separate engines observed only to a cutoff | Give each model the observations it needs up through the last recorded row, and produce one prediction per engine |
| [`RUL_FD001.txt`](raw/RUL_FD001.txt) | 100 values, in test engine-ID order | Ground truth **after** each test engine's cutoff; used for scoring, never fed to the model |

### 1.2 Split, features, and leakage checks

1. **Split before making samples.** A fixed seed assigns entire development engines to training or validation. This keeps overlapping samples from the same engine on the same side. The training engines contain 16,527 raw rows; the validation engines contain 4,104 raw rows before applying cutoffs. Raw rows are not the same as supervised training examples or scored predictions.
2. **Keep 14 sensor channels.** The fixed sensor indices are **2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20 and 21**. In these training rows, six omitted channels are constant and the seventh (sensor 6) varies by only 0.01 in the source scale. This describes the supplied feature set on FD001; it is not a claim that those channels are uninformative on other subsets.
3. **Scale using training rows only.** For each selected sensor, compute its minimum and maximum using all rows of the 80 training engines. Apply `(x - train_min) / (train_max - train_min)` unchanged to training, validation and test. This puts training values in [0, 1]; unseen values outside the training bounds may fall below 0 or above 1 and are not clipped. The parameters are saved in [protocol.json](results_full_history/protocol.json).

### 1.3 What one input and one label look like

At prediction time, the endpoint is the last cycle the model is allowed to see. All models predict **one number at that endpoint**: the remaining cycles before failure. They do not predict the next sensor row. For example, the [fixed validation manifest](prepared/validation_manifest.csv) sets development engine 7's endpoint to cycle 56. The simulator's complete trajectory ends at cycle 259, so its true RUL at the endpoint is **259 − 56 = 203 cycles**. Everything after cycle 56 is hidden from the model.

| Configuration at cycle 56 | Input actually used | Shape before batching |
| --- | --- | --- |
| MLP, both training variants | Cycles 52, 53, 54, 55 and 56, in chronological order | 5 × 14 readings, flattened to 70 |
| Full-history GRU or LSTM | Every observed cycle from 1 through 56 | 56 × 14 readings |

For a concrete reading, sensor 2 at engine 7's cycle 56 is **642.53**. Its training-only bounds are **641.21–644.53**, so the normalized value is about **0.398**. Both model families receive that same scaled value, but they see different amounts of history. In variable-length batches, zero padding after the last true row is not an observation: training masks it and scoring uses the last true row.

### 1.4 Where labels and sample counts come from

| Split / policy | Engines | Endpoints | Label used |
| --- | ---: | ---: | --- |
| Dense training (MLP, GRU, LSTM) | 80 | 16,207, every cycle from 5 through failure per engine | Failure cycle minus endpoint, capped at 125 |
| Stride-5 MLP training | Same 80 | 3,273, only cycles 5, 10, 15, … per engine | Same capped label at the selected endpoint |
| Validation | 20 held-out development engines | 20, one fixed cutoff per engine | Failure cycle minus cutoff, **uncapped** |
| NASA official test | 100 separate engines | 100, one last recorded cycle per engine | NASA's supplied RUL, **uncapped** |

For a complete training engine that fails at cycle 192, the endpoint at 56 has 136 cycles left, so its loss target is 125 (and the loss uses 125/125 after target scaling). At cycle 100 it has 92 cycles left, so the loss target is 92 (92/125 after scaling). The cap affects only the training target; it does not cap evaluation labels or model predictions. A stride-5 MLP would train on the cycle-100 sample but not the cycle-56 sample. **At evaluation, both MLPs predict at the same actual cutoff**, so neither model rounds a validation or test endpoint to a multiple of five.

Validation simulates a partially observed life by hiding the end of a known run. NASA's official test histories are already shortened, so failure is not visible in the test sensor file. For example, test engine 1's last observed cycle is **31**, and row 1 of NASA's label file says it has **112 cycles left**. The label is already remaining life: do not subtract 31 from it.

For the recurrent models, the full observed prefix lengths range from **5–362** cycles in dense training (median 106), **30–185** on validation (median 95), and **31–303** on test (median 133.5). The model does not require a fixed history length. The [endpoint manifest](results_full_history/endpoint_manifest.csv) and [stride-5 manifest](results_full_history/stride5_training_manifest.csv) record exactly which observation endpoints each evaluation or training policy uses.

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
