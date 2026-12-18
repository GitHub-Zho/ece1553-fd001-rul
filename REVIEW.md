# Turbofan remaining useful life on NASA FD001

**University of Toronto · ECE1553H Applied Deep Learning · Fall 2026 · Group 14**  
Yuchen Zhou · Jay Soni · Justine Meriel

**Does more sensor history help estimate how many cycles an engine has left?** We compare seven MLP input windows with full-history GRU and LSTM under a shared evaluation protocol. GRU leads on the official test set. A tuned LSTM narrows the gap from the original benchmark, and a 30-cycle MLP closes much of the gap to LSTM without recurrence.

| Validation-selected MLP | Full-history GRU | Full-history LSTM |
| :---: | :---: | :---: |
| **15.00 ± 0.39** | **12.21 ± 0.42** | **14.91 ± 0.69** |

*Official test RMSE in cycles, mean ± sample standard deviation over seeds 42–44. Lower is better.*

[![Two panels: dense validation RMSE for selecting the model and official test RMSE for evaluating it](docs/tuned-panels/benchmark.png)](docs/tuned-panels/benchmark.png)

*Figure 1 · Model selection (left) and test performance (right). The MLP curve varies the size of the input window; the squares use the full observed prefix. The 30-cycle MLP won on validation. The 25-cycle MLP had the lowest observed MLP test RMSE but was not selected using test performance.*

[Data](#1-from-nasa-rows-to-model-input) · [Training](#2-how-we-trained-and-tuned) · [Results](#3-official-test-results) · [Worked examples](#4-what-predictions-look-like) · [Robustness](#5-how-robust-is-the-ranking) · [Reproduce](#6-reproduce-the-comparison)

## 1. From NASA rows to model input

| NASA file | What it contains | How we use it |
| --- | --- | --- |
| [Train](raw/train_FD001.txt) | 100 complete trajectories, 20,631 rows | 80 engines for fitting and 20 different engines for validation |
| [Test](raw/test_FD001.txt) | 100 separate, truncated trajectories, 13,096 rows | One official prediction at each engine's last observed cycle |
| [Test RUL labels](raw/RUL_FD001.txt) | 100 true remaining-life values | Scoring only; never an input |

Each row has an engine ID, cycle number, three operating settings and 21 sensor readings. We retain 14 sensor channels. Min–max bounds are fitted on training engines only. We split **by engine** because nearby input windows on the same engine overlap; splitting by cycle could put almost identical observations on both sides.

<details>
<summary>See five actual sensor rows and the input diagram</summary>

**Held-out validation engine 7, cycles 52–56:** This table shows four of the 21 raw sensor columns. [Download all 14 used sensor values, raw and scaled, for the observed history](docs/fd001-engine-7-input.csv).

| Engine | Cycle | S2 | S3 | S4 | S7 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 52 | 641.91 | 1585.51 | 1402.13 | 555.14 |
| 7 | 53 | 642.38 | 1582.33 | 1395.45 | 553.87 |
| 7 | 54 | 641.80 | 1590.77 | 1400.98 | 553.78 |
| 7 | 55 | 642.19 | 1585.93 | 1399.74 | 554.13 |
| 7 | 56 | 642.53 | 1584.43 | 1395.08 | 554.66 |

![Actual scaled sensor readings, with one-cycle, five-cycle and full-history input slices](docs/fd001-data-inputs.svg)

*Data illustration · The highlighted slices at cycle 56 also apply to the tuned experiment's corresponding inputs. A 30-cycle MLP additionally sees rows 27–56. Future readings are not visible. True RUL at this endpoint is 259 − 56 = 203; the capped target is 125.*

</details>

## 2. How we trained and tuned

| Model | Readings available when predicting at cycle 56 | Selected configuration |
| --- | --- | --- |
| One-cycle MLP | Row 56 only: 14 values | 3 hidden layers, width 128, Adam LR 0.008 |
| 30-cycle MLP | Rows 27–56: 420 values | 3 hidden layers, width 64, Adam LR 0.003 |
| GRU | Rows 1–56: 14 values per step | 1 recurrent layer, width 32, Adam LR 0.003 |
| LSTM | Rows 1–56: 14 values per step | 1 recurrent layer, width 128, Adam LR 0.003 |

**Same targets, different input histories.** All models use 14,207 training endpoints starting at cycle 30, so the longest MLP window needs no invented readings. GRU and LSTM still **read from cycle 1**: cycles 1–29 can affect the recurrent state, but predictions at those cycles don't directly enter the loss. The training target is `min(failure cycle − current cycle, 125) / 125`; reported RMSE is in cycles.

**Train → validate → test.** Each model/window gets 15 candidate configurations with tuning seeds 1–3. Runs use Adam for 80 epochs, with no early stopping. Checkpoints and configurations are selected by dense validation RMSE over 3,524 capped targets on 20 engines. A secondary fixed-cutoff validation score uses uncapped RUL, as does the official test. MLPs use shuffled batches of windows; recurrent models batch whole engines. Matching the tuning budget does not mean matching the architectures, parameter counts or number of optimizer steps.

[![Training and dense-validation learning curves for the one- and 30-cycle MLP, full-history GRU and full-history LSTM](docs/tuned-panels/learning-curves.png)](docs/tuned-panels/learning-curves.png)

*Figure 2 · Gray curves show training error; colored or dark curves show dense validation. Dots mark the selected checkpoints. For seeds 42/43/44, GRU selected epochs 69/79/77 and LSTM 70/79/77. All runs still completed 80 epochs.*

## 3. Official test results

| Model | Dense validation RMSE | Fixed-cutoff validation RMSE | Official test RMSE ± SD |
| --- | ---: | ---: | ---: |
| MLP · 1 cycle | 18.04 | 36.83 | 17.92 ± 0.23 |
| MLP · 5 cycles | 17.56 | 34.58 | 18.47 ± 0.36 |
| MLP · 10 cycles | 17.74 | 36.72 | 18.67 ± 0.29 |
| MLP · 15 cycles | 16.74 | 35.59 | 17.28 ± 0.48 |
| MLP · 20 cycles | 15.08 | 35.88 | 17.27 ± 0.33 |
| MLP · 25 cycles | 14.31 | 33.95 | 14.58 ± 0.07 |
| MLP · 30 cycles | **13.36** | 31.52 | 15.00 ± 0.39 |
| GRU · full history | **8.74** | 26.71 | **12.21 ± 0.42** |
| LSTM · full history | 11.92 | 29.61 | 14.91 ± 0.69 |

Validation columns show the three-seed means. Dense validation uses capped labels and many endpoints per engine; fixed-cutoff validation and official test use uncapped labels and one endpoint per engine. They answer different questions and their absolute values should not be compared as though they came from the same task. The official test scores above were independently recalculated from the frozen predictions. [Per-seed RMSE CSV](docs/tuned-fd001-benchmark.csv) · [Full metrics and tuned settings](experiments/justine-validation/fair_comparison.ipynb).

## 4. What predictions look like

[![Seed 42 predictions versus true RUL and the capped target for test engines 49 and 93](docs/tuned-panels/test-engines.png)](docs/tuned-panels/test-engines.png)

*Figure 3 · Two official test engines at seed 42. Dashed is the true remaining life and dotted is the capped target, not a model prediction. All models use only observations through the cycle being predicted. Engine 49 ends near failure; engine 93 ends much earlier in its life.*

| Engine and final observed cycle | True RUL | MLP 1 | MLP 30 | GRU | LSTM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Engine 49, cycle 303 | **21** | 15.1 | 15.8 | 17.9 | 19.4 |
| Engine 93, cycle 244 | **85** | 48.9 | 53.5 | 57.8 | 43.5 |

LSTM came closest on engine 49, while GRU came closest on engine 93 and all four underestimated its RUL. These examples show why a single trajectory cannot establish the overall ranking.

<details>
<summary>Supplement: error by remaining-life stage</summary>

[![RMSE by true remaining life, using all eligible observed test cycles rather than only final observations](docs/tuned-panels/error-by-life.png)](docs/tuned-panels/error-by-life.png)

*Figure 4 · The notebook groups errors by true RUL across all eligible observed test cycles. Multiple cycles can come from the same engine; this is descriptive and not the 100-endpoint official score. The early-life gap also reflects training targets capped at 125.*

[Download the separate last-observation RUL-band scores for all nine models](docs/tuned-fd001-bands.csv).

</details>

## 5. How robust is the ranking?

[![Paired bootstrap intervals for differences in test RMSE between models](docs/tuned-panels/paired-effects.png)](docs/tuned-panels/paired-effects.png)

*Figure 5 · Negative favors the first-named model. Intervals resample the same test engines for both models. The LSTM–GRU difference is +2.70 cycles [1.16, 4.32]; the LSTM–30-cycle MLP interval crosses zero.*

**What changed from the original experiment?** The full-history LSTM trailed GRU by 6.41 cycles in the original fixed-settings benchmark and by 2.70 cycles in the tuned comparison. That strengthens the evidence for GRU under these conditions, but the two protocols differ in multiple ways. The experiment does not identify which change narrowed the gap, or prove that GRU is inherently better than LSTM.

<details>
<summary>Robustness panels: ten seeds, five engine folds, and parameter count</summary>

[![Official test RMSE for ten training seeds with a marked mean for each model](docs/tuned-panels/ten-seeds.png)](docs/tuned-panels/ten-seeds.png)

*Figure 6 · GRU 12.34 ± 0.28, LSTM 14.78 ± 1.08, and 30-cycle MLP 14.84 ± 0.43. For LSTM minus GRU, the engines-and-seeds bootstrap interval is [1.03, 4.02] cycles. For LSTM minus the 30-cycle MLP it includes zero.*

[![Dense-validation and official test RMSE across five development-engine folds](docs/tuned-panels/five-folds.png)](docs/tuned-panels/five-folds.png)

*Figure 7 · GRU beat the one- and 30-cycle MLPs on each held-out validation fold. LSTM was not included in this check. Fold models reuse the same official test set, so these are not five independent test sets.*

[![Official test RMSE versus parameter count for the selected models on a log scale](docs/tuned-panels/size.png)](docs/tuned-panels/size.png)

*Figure 8 · Model size does not determine test error. The selected GRU uses 4,641 parameters and the selected LSTM uses 73,857.*

</details>

## 6. Reproduce the comparison

- [Justine's analysis notebook on main](experiments/justine-validation/fair_comparison.ipynb) is the source of all eight tuned comparison panels above. The PNGs are extracted from its saved outputs, not redrawn.
- [Shared data pipeline](experiments/justine-validation/common/data.py) · [settings](experiments/justine-validation/common/settings.py) · [recurrent training and tuning](experiments/justine-validation/rnn_fair.py) · [robustness runs](experiments/justine-validation/fair_extra.py) · [frozen results](experiments/justine-validation/results/).
- The [original benchmark](REVIEW-original.md) remains available as a separate experiment. It contains the stride-5 test, early-cycle illustrations, and fixed-cutoff validation protocol; its scores do not enter the headline table above.
- Open the notebook from `experiments/justine-validation/` so paths resolve. For a fresh run, use a separate checkout to preserve the frozen results. Dependencies: NumPy, PyTorch, pandas, Matplotlib and Jupyter.
- Dataset: [NASA C-MAPSS benchmark](https://c3.ndc.nasa.gov/dashlink/resources/139/) · [original dataset notes](raw/readme.txt).
