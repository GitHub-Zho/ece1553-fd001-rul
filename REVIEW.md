# FD001 experiment review: five-cycle MLP and full-history recurrence

**Group 14 · ECE1553H Applied Deep Learning · Fall 2026**

This benchmark compares the four fixed configurations using the same engine split and seeds. Each run trains for 80 epochs without early stopping, and its checkpoint is selected only by validation RMSE.

**Questions this review answers**

| Question | Evidence to inspect |
| --- | --- |
| What was observed, and where did the RUL labels come from? | Raw-file inventory and worked training, validation and test examples in §1 |
| How is a 5-cycle MLP different from a full-history GRU/LSTM? | Exact input shapes, model sizes and training steps in §2 |
| Did all seeds train through epoch 80, and which weights were scored? | Checkpoint table and per-epoch curves in §3 |
| Does a larger LSTM have to beat GRU, and what about errors near failure? | Paired comparison, seed differences and error diagnostics in §4 |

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

### Training steps and exact architecture sizes

The MLP maps **70 → 32 → 32 → 1** with ReLU after the first two layers. Its parameter count is (70 × 32 + 32) + (32 × 32 + 32) + (32 + 1) = **3,361**. GRU and LSTM both map 14 sensor inputs to a 16-dimensional hidden state and use a 16 → 1 readout. In this PyTorch implementation, with two bias vectors per gate, the recurrent parameter counts including the readout are:

| Recurrent model | State carried at each cycle | Parameter calculation |
| --- | --- | --- |
| GRU | Hidden state; reset and update gates and a candidate-state transform | 3 × 16 × (14 + 16 + 2) + 17 = **1,553** |
| LSTM | Hidden and cell states; input, forget and output gates and a candidate-cell transform | 4 × 16 × (14 + 16 + 2) + 17 = **2,065** |

For one epoch, the training loop does the following:

1. Shuffle the **80 training engines**, retaining the order of cycles within each engine. Process ten batches of eight engines.
2. Construct the output at each eligible cycle, ignoring padded positions. The stride-5 MLP also ignores positions not divisible by five. For an endpoint with true remaining life `y`, the normalized training target is `min(y, 125) / 125`.
3. Average the squared errors over eligible endpoints in the batch, backpropagate through the model, clip gradient norm to 5, and apply one Adam update. The log collects the batch errors into one endpoint-weighted training MSE in cycles².
4. Turn off training updates and evaluate one uncapped prediction per held-out engine. Save weights if its validation RMSE is the lowest so far. Complete the remaining epochs regardless of whether validation improves.
5. Once all 80 epochs and all 12 final runs are complete, reload the chosen checkpoints and evaluate the same 100 official test endpoints for every run.

This gives **800 optimizer updates per run**, including both MLP policies, but the two MLPs see different numbers of supervised endpoints per update. The fixed width is matched between GRU and LSTM, **not the parameter count**. Neither the MLP-to-recurrent comparison nor this width-matched comparison is a parameter-budget-matched ablation.

### Measurement and uncertainty

Let the signed error be `predicted RUL − actual RUL`; a positive value means the model expects the engine to last too long.

- **RMSE** is the square root of the mean squared error in cycles; it emphasizes large misses and is the checkpoint criterion. **MAE** averages absolute errors in cycles.
- The **NASA score** sums an exponential penalty over engines: `exp(-error/13) − 1` for negative errors and `exp(error/10) − 1` otherwise. This penalizes an equal-sized overestimate more heavily than an underestimate. The score depends on the number of engines, so do not compare the validation and test sums directly.
- Scores are calculated **per seed** and then averaged. The displayed ± is the sample SD of those three seed scores, not the error of a three-model ensemble or a confidence interval.
- The paired bootstrap reuses the same sampled engine indices for every model and seed. In each of 5,000 resamples it recomputes each seed's RMSE, averages across seeds, and takes the model difference. The percentile interval is conditional on these fitted checkpoints; it does not average over alternate training sets, seeds, or validation splits.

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


### What the training curves actually show

| Model | Best epochs in seed order 42 / 43 / 44 | Epoch reached in every run | Official test RMSE by seed (cycles) |
| --- | --- | ---: | --- |
| MLP dense | 19 / 77 / 66 | 80 | 27.70 / 24.86 / 23.14 |
| MLP stride-5 | 48 / 26 / 65 | 80 | 26.66 / 26.45 / 23.60 |
| GRU | 57 / 71 / 58 | 80 | 12.89 / 13.54 / 12.68 |
| LSTM | 30 / 78 / 49 | 80 | 20.78 / 12.43 / 25.15 |

The training trajectories do not support a single explanation for LSTM. In LSTM seed 42, logged capped training MSE fell from **354.46** at the best validation epoch to **308.77 cycles²** at epoch 80, but uncapped validation RMSE rose from **33.93** to **34.75 cycles**. Seed 43 reached a much lower training MSE (**77.46 cycles²** at its best validation epoch 78) and beat GRU on test for that seed. Seed 44's validation RMSE rose to **43.83** by epoch 80, from **34.40** at its selected checkpoint. This is evidence of different training trajectories and imperfect alignment between training fit and held-out error, not proof that any single optimizer setting, gate, or dataset size caused the difference.

### One engine, multiple observed endpoints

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

## 4. Answers to the main experimental questions

### Does a more complex LSTM have to match or beat GRU?

No such guarantee applies to the reported comparison. A larger model can have more trainable parameters without containing this GRU as an exact special case. Even **if** model families were nested and an optimizer reached the global minimum, that would bound the optimum of the **same training objective**, not a single Adam run or its validation/test RMSE. Here, both recurrent models see the same full history, use the same hidden width, learning rate and 80-epoch budget, and are selected on the same validation engines. GRU's lower average test RMSE is supported by the paired interval for these runs, but **LSTM was better at seed 43 (12.43 vs. 13.54)**. The evidence supports benchmarking and checkpoint selection, not a universal claim about which architecture is stronger.

### Does selecting every fifth MLP training endpoint change accuracy?

It uses **3,273 instead of 16,207** training endpoints (79.8% fewer), without changing either the shape of an input or where test predictions are made. In this experiment, the test RMSE difference was **+0.34 cycles**, with a paired interval from **−0.07 to +0.71**. The interval crosses zero, so the result does not clearly distinguish the two policies; it does not establish equivalence or guarantee the same result on other datasets. Fewer eligible targets also do not establish faster wall-clock training because the implementation still computes every candidate output and masks the unused loss terms.

### Where are the errors most important?

This descriptive check uses the same 100 official test engines, split by their **true** RUL. It is calculated from the [frozen predictions](docs/fd001-test-predictions.csv) after training. Each entry is **mean seed RMSE / mean signed error**, both in cycles. A positive signed error is late-biased; group averages can hide individual overestimates.

| Actual RUL (cycles) | Engines | MLP dense | MLP stride-5 | GRU | LSTM |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0–30 | 25 | 26.72 / +18.03 | 26.61 / +16.45 | 3.62 / −1.01 | 17.34 / +9.48 |
| 31–125 | 64 | 26.10 / +17.85 | 26.70 / +18.43 | 13.78 / +2.79 | 19.47 / +9.71 |
| Above 125 | 11 | 13.89 / −11.36 | 13.09 / −10.68 | 20.22 / −18.26 | 19.62 / −18.17 |

The near-failure band shows why signed errors matter for maintenance. The long-RUL band also illustrates a limitation of capped targets: all four models underestimated on average, although the output itself is not clipped to 125. The trajectory chart is illustrative, not an operational decision rule; the model readout is unconstrained and can also produce slightly negative predictions. These group summaries are exploratory, not separate held-out evaluations.

### Limits and the next controlled experiment

- **Data coverage:** FD001 covers one simulator operating condition and one degradation mode. There are 80 distinct training engines, not 16,207 independent ones. The validation set has only 20 cutoffs and is reused across epochs.
- **Different endpoint distributions:** Validation has **six of 20** true RUL values above 125 and **none at 30 or below**; official test has **11 of 100** above 125 and **25 at 30 or below**. A lower test than validation RMSE is not evidence by itself of stronger generalization.
- **Scope of the controls:** The MLP-to-recurrent contrast changes both architecture and input history. A cleaner follow-up would train one model family on short and full histories at matched endpoints with the same selection protocol. To investigate the GRU/LSTM gap, compare parameter-matched variants with equal validation-only tuning budgets and additional seeds, then reserve a new held-out setting if making a broader claim.

## 5. Reproduce the evidence

- Run the setup and prediction examples in [README.md](README.md). `python -m unittest -v test_experiment` checks the 80-epoch rule, chronology, 5-cycle MLP input, causal recurrence with padding, label construction and paired comparisons.
- `python render_review.py` regenerates the main score tables and charts from the saved prediction and training logs. `python visualize_trajectory.py` reloads the selected checkpoints to regenerate the worked engine trajectory.
- The [protocol metadata](results_full_history/protocol.json) records the input sensor bounds, data file hashes and training settings; each run's directory stores the full epoch log, selected checkpoint, and one aligned validation/test prediction per engine.
