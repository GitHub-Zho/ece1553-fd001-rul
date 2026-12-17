# FD001: predicting turbofan remaining useful life

**University of Toronto · ECE1553H · Fall 2026 · Group 14**

**Yuchen Zhou · Jay Soni · Justine Meriel**

We estimate **how many cycles a turbofan has left at the current observation**, not what its sensors will read next. On NASA C-MAPSS FD001, we compare five configurations: one-cycle MLP, two five-cycle MLP training policies, and full-history GRU and LSTM. Each has three frozen runs trained for 80 epochs.

![Validation and test RMSE with sample standard deviations across three seeds](docs/fd001-benchmark-overview.svg)

**Main finding.** GRU gave the lowest mean official test RMSE (**13.04 cycles**), versus **19.45** for LSTM. Among MLPs, the one-cycle model beat the dense five-cycle model on test (**23.41 vs. 25.23**), despite the five-cycle model's lower validation mean. More history or parameters did not guarantee a better score.

[1. Dataset](#1-data-from-nasa-file-to-model-input) · [2. Training](#2-models-and-training) · [3. Results and engine example](#3-results) · [4. Interpretation](#4-what-the-results-do-and-do-not-show) · [5. Reproduce](#5-reproduce-the-report)

## 1. Data: from NASA file to model input

FD001 contains simulated turbofan engines under one operating condition and one degradation mode (high-pressure compressor degradation). Each sensor row has **26 fields**: engine ID, cycle, 3 operating settings and 21 sensor measurements. We use 14 selected sensors as features; engine ID and cycle organize the inputs, and the operating settings are not fed to the models. [NASA benchmark and data notes](https://c3.ndc.nasa.gov/dashlink/resources/139/).

| NASA file | Actual contents | Use here |
| --- | --- | --- |
| [train_FD001.txt](raw/train_FD001.txt) | 100 complete engines, 20,631 cycles | Split by engine into 80 training and 20 validation units |
| [test_FD001.txt](raw/test_FD001.txt) | 100 separate truncated engines, 13,096 observed cycles | One prediction at each engine's last observed cycle |
| [RUL_FD001.txt](raw/RUL_FD001.txt) | 100 remaining-life labels, ordered by test engine ID | Score test predictions; never an input |

**Five real rows:** held-out development engine 7, cycles 52–56. This table shows four of the 21 raw sensor columns. [Download all 14 used sensor values, raw and scaled, for the observed history](docs/fd001-engine-7-input.csv).

| Engine | Cycle | S2 | S3 | S4 | S7 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 52 | 641.91 | 1585.51 | 1402.13 | 555.14 |
| 7 | 53 | 642.38 | 1582.33 | 1395.45 | 553.87 |
| 7 | 54 | 641.80 | 1590.77 | 1400.98 | 553.78 |
| 7 | 55 | 642.19 | 1585.93 | 1399.74 | 554.13 |
| 7 | 56 | 642.53 | 1584.43 | 1395.08 | 554.66 |

![Real readings and the exact input history for each architecture](docs/fd001-data-inputs.svg)

*Figure 1. Actual normalized readings from one held-out engine; the bars identify precisely which cycles each model can use.*

All configurations predict at cycle **56**, where the known failure cycle is 259, giving RUL **203**. The single-cycle MLP uses just row 56, the two five-cycle MLPs use rows 52–56, and GRU/LSTM use rows 1–56. Later rows are not seen by any model. As a scaling example, S2 at cycle 56 is 642.53; the training-only bounds 641.21–644.53 map it to 0.398. We fit one min–max transform per sensor on the 80 training engines only, reuse it without clipping, and save the [bounds and selected sensor IDs](results_full_history/protocol.json).

![Engine-level splitting, labels and overlap example](docs/fd001-data-split.svg)

*Figure 2. Split whole engines before constructing overlapping samples. Each validation and test engine contributes one scored prediction.*

**Why split by engine instead of by cycle?** The five-cycle samples at cycles 55 and 56 of the same engine share four rows. If one went to training and the other to validation, the validation input would look almost identical to a training example. We split engines **first**, so no engine crosses between training and validation. We do use multiple cycles inside the training partition. Those are correlated samples from **80** engines, not 16,207 independent engines. Keeping only one training cutoff per engine would be a different experiment and was not tested.

| Split or policy | Endpoints | Target |
| --- | ---: | --- |
| Dense training | 16,207, one per eligible cycle ≥5 | Failure cycle minus endpoint, capped at 125 for the loss |
| Stride-5 MLP training | 3,273, at cycles 5, 10, 15, … within each engine | Same training target and five-cycle lookback |
| Validation | 20, one [fixed cutoff](prepared/validation_manifest.csv) per held-out engine | Failure cycle minus cutoff, uncapped |
| Official test | 100, one last observed cycle per separate engine | NASA's directly supplied RUL, uncapped |

For example, test engine 1 ends at recorded cycle 31. NASA reports **112 cycles left**; 112 is already the label, not the failure cycle. The linear readout is not capped at 125. See the [endpoint manifest](results_full_history/endpoint_manifest.csv) and [stride-5 manifest](results_full_history/stride5_training_manifest.csv).

## 2. Models and training

| Configuration | Input and architecture | Training endpoints | Parameters |
| --- | --- | --- | ---: |
| MLP · 1 cycle | 14 → 32 → 32 → 1 | Dense from cycle 5 | 1,569 |
| MLP · 5 cycles | 70 → 32 → 32 → 1 | Dense from cycle 5 | 3,361 |
| MLP · 5 cycles, stride 5 | Same 70 → 32 → 32 → 1 | Only multiples of 5 | 3,361 |
| GRU · full history | 14 features per step, 16 hidden units, linear readout | Dense from cycle 5 | 1,553 |
| LSTM · full history | 14 features per step, 16 hidden units plus a cell state, linear readout | Dense from cycle 5 | 2,065 |

Both MLP hidden layers use ReLU. Recurrent models are unidirectional: the hidden state at cycle *t* depends only on cycles 1 through *t*, and the final true observation supplies the readout. Right padding is masked from loss. The stride-5 rule changes **training endpoint selection**, not the inference input: both five-cycle MLPs can predict at cycle 56.

| Step | What happens |
| --- | --- |
| 1. Batch | Shuffle the 80 engines, but retain chronological order inside each engine; eight engines per batch |
| 2. Fit | Adam at 0.008, clipping the gradient norm at 5. MSE is computed on targets scaled as min(RUL, 125)/125 |
| 3. Track | Run **exactly 80 epochs** for seeds 42/43/44; no early stopping. Log capped training MSE and uncapped validation RMSE (different scales) |
| 4. Freeze | Choose the epoch with minimum validation RMSE in each run, then evaluate the same 100 official endpoints for each model |

The single-cycle baseline was **retrained**, not copied from the earlier MLP benchmark. It uses the same two hidden widths, optimizer, training/evaluation endpoints and checkpoint rule as the dense five-cycle MLP. Its input layer naturally has fewer weights. The fixed configurations were not retuned against the official test set.

## 3. Results

All RMSE entries are **mean ± sample SD across three seeds**, in cycles. RMSE gives large misses more weight; MAE measures the average absolute miss. The NASA score penalizes life overestimation more than an equal underestimate. [All three metrics and per-seed results](docs/fd001-results.md).

| Configuration | Validation RMSE | Official test RMSE | Validation-selected epochs, seeds 42/43/44 |
| --- | ---: | ---: | --- |
| MLP · 1 cycle | 35.84 ± 0.24 | 23.41 ± 0.92 | 47 / 77 / 63 |
| MLP · 5 cycles | 33.77 ± 0.37 | 25.23 ± 2.30 | 19 / 77 / 66 |
| MLP · 5 cycles, stride 5 | 33.85 ± 0.17 | 25.57 ± 1.71 | 48 / 26 / 65 |
| GRU · full history | 25.95 ± 0.59 | 13.04 ± 0.45 | 57 / 71 / 58 |
| LSTM · full history | 31.71 ± 4.25 | 19.45 ± 6.47 | 30 / 78 / 49 |

![Training loss and validation RMSE over all 80 epochs, dots at selected checkpoints](docs/fd001-training-curves.svg)

*Figure 3. The upper panels show capped training MSE; the lower panels show uncapped validation RMSE. Dots mark selected checkpoints, not training stop times.*

### Worked example: engine 7, failure at cycle 259

At each row the models predict **remaining cycles at the same observation endpoint**. Ground truth is **259 − observed cycle**. Entries are the mean of the three frozen seed predictions, not RMSE.

| Observed cycle | Ground truth | 1-cycle MLP | 5-cycle input | 5-cycle MLP | 5-cycle MLP, stride-5 training | GRU | LSTM |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1* | 258 | 129.2 | — | — | — | — | — |
| 5 | 254 | 126.0 | 1–5 | 129.8 | 127.5 | 127.9 | 124.9 |
| 10 | 249 | 122.7 | 6–10 | 125.1 | 124.3 | 128.0 | 122.6 |
| 15 | 244 | 123.4 | 11–15 | 129.6 | 128.1 | 127.5 | 123.4 |
| 20 | 239 | 124.9 | 16–20 | 126.0 | 125.8 | 126.4 | 121.1 |
| 25 | 234 | 124.2 | 21–25 | 127.0 | 126.6 | 125.6 | 121.8 |
| 56† | 203 | 127.3 | 52–56 | 128.8 | 127.4 | 124.4 | 120.1 |
| 250 | 9 | 16.0 | 246–250 | 15.1 | 17.2 | 7.8 | 11.0 |

GRU and LSTM use cycle 1 through the listed endpoint (e.g., 1–10 at cycle 10). Five-cycle slices include both ends: 1–5, 6–10, 11–15. Both five-cycle models use the same input rows; stride-5 changes training, not the inference schedule.

**Notes.** Cycle 1 is shown as a one-cycle-MLP diagnostic **outside the shared training/evaluation endpoint range** (which begins at 5); dashes mean not reported under this protocol. † Cycle 56 is the **only** row used for this engine’s validation score. The other rows are a retrospective illustration.

![Engine 7: separate prediction curves and a zoom near failure](docs/fd001-validation-engine-7-curves.svg)

Each colored curve connects the **mean of the actual model predictions at consecutive cycles**; no smoothing or trend was fitted. The dashed truth is straight because each observed cycle reduces remaining life by one. At early points, the curves cluster near 125 while the true RUL is much higher. The training target cap is consistent with that pattern, but does not hard-limit predictions or prove the cause.

*Figure 4. The rightmost bottom panel zooms into the last 60 recorded cycles; it uses a different axis scale to show small errors near failure.*

[Error dot plot for the selected rows](docs/fd001-validation-engine-7.svg) · [Every cycle 1–259 and all seed predictions](docs/fd001-validation-engine-7.csv) · [100-engine test table](docs/fd001-test-predictions.csv).

## 4. What the results do and do not show

| Comparison, first minus second | Official test Δ RMSE and 95% paired interval |
| --- | ---: |
| Five-cycle dense − one-cycle dense | +1.82 [+0.60, +3.13] |
| Five-cycle stride-5 − five-cycle dense | +0.34 [-0.07, +0.71] |
| Full-history LSTM − full-history GRU | +6.42 [+3.55, +9.26] |

![Official-test RMSE by actual remaining-life band](docs/fd001-test-rul-bands.svg)

*Figure 5. Errors grouped by true RUL after evaluation. The rightmost group contains only 11 engines, so read its ranking as descriptive.*

The single engine illustrates how predictions behave; the **100-engine test set** checks whether differences show up more broadly. For the 25 engines with at most 30 cycles left, GRU's RMSE is **3.62** and LSTM's is **17.34**; the MLP variants range from **25.03 to 26.72**. For the 11 engines with true RUL above 125, the five-cycle MLP variants instead have lower RMSE than either recurrent model. These are descriptive bands formed using the true test labels, not new evaluation splits or deployable rules. [Band counts and scores](docs/fd001-test-rul-bands.csv) · [Test scatter plots](docs/fd001-test-predictions.svg).

- **Input length:** The one-cycle dense MLP had lower test RMSE than the five-cycle dense MLP on these matched engines. The longer MLP also has more input weights, so this comparison does not hold the parameter budget fixed.
- **Stride:** Sampling every fifth cycle uses about **80% fewer training targets**, but the paired interval does not clearly separate the two five-cycle MLPs. The implementation masks loss after computing outputs, so this is not a measured speedup.
- **LSTM versus GRU:** Same full history, hidden width and training budget; different recurrent mechanisms and parameter counts. Extra parameters do not guarantee lower held-out error. GRU leads on average, but LSTM won seed 43 (12.43 vs. 13.54 cycles). In LSTM seed 44, validation RMSE was 34.40 at the selected epoch and 43.83 at epoch 80. Training longer is not the same as selecting later weights.
- **Limits:** One simulator subset, one split, and three seeds. Validation has no examples at RUL ≤30, while the official test has 25; lower test error than validation error alone does not show better generalization. The paired intervals resample whole engines 5,000 times, using the same draws across models and seeds. They describe sampling uncertainty conditional on the fitted runs, not uncertainty from new training splits. An interval crossing zero does not establish equivalence.

## 5. Reproduce the report

From a fresh checkout, follow the environment setup in [README.md](README.md), then run:

```sh
python -m unittest -v test_experiment
python experiment.py demo gru --engine 7 --cycle 56
python render_review.py
python visualize_dataset.py
python visualize_trajectory.py
python plot_rul_comparison.py
```

These commands use committed predictions or checkpoints and do not retrain. [Protocol metadata](results_full_history/protocol.json) records the dataset hashes, feature scaling and training settings. The [15 final runs](results_full_history/) each include an 80-epoch training log, a validation-selected checkpoint and aligned prediction files. The test data were used in earlier project iterations, so the official results are a benchmark comparison, not a claim about an unseen deployment population.
