# FD001: predicting turbofan remaining useful life

**University of Toronto · ECE1553H · Fall 2026 · Group 14**  
Yuchen Zhou (LSTM) · Jay Soni (MLP) · Justine Meriel (GRU)

We estimate the number of operating cycles remaining at the current observation. The headline experiment extends Jay's seven-window MLP sweep by retraining GRU and LSTM under the same endpoint and checkpoint-selection rules. The **full-history GRU had the lowest mean official test RMSE: 12.21 cycles**, versus 14.91 for LSTM and 15.00 for the validation-selected, 30-cycle MLP. The [original benchmark](REVIEW-original.md), including the stride-5 comparison, is a separate experiment.

[Data and protocol](#1-data-and-protocol) · [Results](#2-official-test-results) · [One engine](#3-one-engine-cycle-by-cycle) · [Robustness](#4-robustness-and-interpretation) · [Reproduction](#5-reproduce-and-inspect)

## 1. Data and protocol

FD001 contains 100 simulated run-to-failure development engines and 100 separate test engines whose measurements stop before failure. Each row records engine ID, cycle, three operating settings and 21 sensor measurements. All nine configurations use the same 14 sensors. The 80 training engines provide per-sensor min/max values, then the same scaling is applied to the 20 held-out validation engines and 100 test engines. All splits are by engine, not by row or window. See [raw-data walkthrough](REVIEW-original.md#1-data-from-nasa-file-to-model-input), [real rows and features](docs/fd001-data-inputs.svg) and [engine split](docs/fd001-data-split.svg).

| Step | Tuned comparison |
| --- | --- |
| MLP input | Last W consecutive readings (W ∈ {1, 5, 10, 15, 20, 25, 30}), flattened to 14 × W features. Every valid training endpoint is used; this is not stride-5 sampling. |
| GRU/LSTM input | Entire observed prefix from cycle 1 through endpoint t. Readout at t uses no future observations. |
| Training target | Failure cycle minus t, capped at 125, then divided by 125 for MSE training. For all nine models, only endpoints from cycle 30 through failure contribute directly to the training loss. This lets the 30-cycle MLP use real readings with no initial padding. |
| Tuning and training | 15 candidate settings per model/window, tuning seeds 1–3; architecture-specific search spaces and batch layouts. Adam, gradient clipping at 5 and 80 epochs. Final seeds: 42–44. |
| Checkpoint and configuration selection | Dense validation: 3,524 endpoints from cycle 30 onward on 20 held-out engines, using capped RUL. Choose the lowest dense validation RMSE epoch; choose the configuration by mean dense validation RMSE over tuning seeds. |
| Secondary validation | One fixed cutoff per held-out engine, scored against uncapped RUL. This does not select the checkpoint. |
| Official test | One prediction at the last recorded cycle of each of the 100 test engines, compared with NASA's uncapped RUL labels. |

**Input history is not the same as a loss endpoint.** A recurrent prediction at cycle 30 uses the sensor readings from cycles 1–30. Predictions at cycles 1–29 are not themselves supervised in this experiment. A five-cycle MLP prediction at cycle 30 only sees cycles 26–30. In the selected recurrent configurations, both models use one recurrent layer and learning rate 0.003; GRU has 32 hidden units (4,641 parameters) and LSTM has 128 (73,857). The comparison matches the tuning budget rather than parameter count.

## 2. Official test results

![Mean test RMSE with sample standard deviations for the nine tuned models](docs/tuned-fd001-benchmark.svg)

| Model | Test RMSE, mean ± sample SD (cycles) |
| --- | ---: |
| MLP · 1 cycle | 17.92 ± 0.23 |
| MLP · 5 cycles | 18.47 ± 0.36 |
| MLP · 10 cycles | 18.67 ± 0.29 |
| MLP · 15 cycles | 17.28 ± 0.48 |
| MLP · 20 cycles | 17.27 ± 0.33 |
| MLP · 25 cycles | 14.58 ± 0.07 |
| MLP · 30 cycles | 15.00 ± 0.39 |
| GRU · full history | **12.21 ± 0.42** |
| LSTM · full history | 14.91 ± 0.69 |

Numbers are recalculated from [the saved per-engine test predictions](experiments/justine-validation/results/) for seeds 42–44; all predictions align with the same 100 NASA RUL labels. [Per-seed RMSE CSV](docs/tuned-fd001-benchmark.csv). The **30-cycle MLP** had the lowest dense validation RMSE among MLPs (13.36 cycles) and is the validation-selected MLP. **25 cycles** had the lowest observed MLP *test* RMSE (14.58 cycles), but was not selected using test performance.

![Official test RMSE by true remaining-life band for four representative models](docs/tuned-fd001-bands.svg)

The GRU led these four models in the two middle RUL bands. Rankings were not uniform across bands: the 30-cycle MLP slightly led GRU in the band closest to failure, and the LSTM led these four above 125 cycles. Band sizes differ; each bar averages the three per-seed RMSEs within that band. [RUL-band CSV for all nine models](docs/tuned-fd001-bands.csv).

## 3. One engine, cycle by cycle

![Validation engine 7 with true RUL, capped training target, and four prediction trajectories](docs/tuned-fd001-engine-7.svg)

This held-out validation engine fails at cycle 259. The solid lines connect the actual saved predictions for seed 42 without smoothing. The dashed ground truth is uncapped (e.g., 203 cycles remaining at cycle 56); the dotted line shows the capped target used by the training objective. Capping a target is not the same as clipping a prediction. This example illustrates prediction behavior, not the overall model ranking.

| Observed cycle | True RUL | MLP 1 cycle | MLP 30 cycles | Full-history GRU | Full-history LSTM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 229 | 127.93 | 121.83 | 123.50 | 131.27 |
| 56 | 203 | 124.40 | 121.10 | 117.20 | 118.16 |
| 180 | 79 | 100.01 | 68.39 | 75.19 | 65.88 |
| 230 | 29 | 33.77 | 24.05 | 23.18 | 25.56 |
| 250 | 9 | 9.06 | 8.73 | 8.26 | 10.41 |
| 259 | 0 | 5.92 | 3.94 | 0.12 | 2.85 |

[All displayed cycles and predictions](docs/tuned-fd001-engine-7.csv). For a different question, see the original protocol's [early-cycle and stride-5 example](REVIEW-original.md#worked-example-engine-7-failure-at-cycle-259).

## 4. Robustness and interpretation

| Check | Result |
| --- | --- |
| Three final seeds | LSTM minus GRU: +2.70 cycles, paired engine-bootstrap 95% interval [1.16, 4.32]. |
| Ten seeds, selected configurations | GRU 12.34 ± 0.28 and LSTM 14.78 ± 1.08 cycles; difference +2.44, engines-and-seeds bootstrap interval [1.03, 4.02]. The 30-cycle MLP was 14.84 ± 0.43 cycles; the LSTM–MLP interval included zero. |
| Five engine folds | GRU beat the 1- and 30-cycle MLPs on dense validation in all five folds. All fold models were also evaluated on the same official test set. LSTM was not in this fold analysis. |

The tuned comparison **narrows the observed LSTM–GRU test gap**, from 6.41 cycles in the original protocol to 2.70 cycles here. This is not a one-change ablation: endpoints, tuning, batch layout and checkpoint-selection rules differ between experiments. The ranking does not show that LSTM is intrinsically worse, or identify why it trails here. The nine-model comparison likewise does not isolate input history from architecture. The strongest within-family comparison is the MLP window sweep under shared endpoints and an equal search budget, with independently selected configurations. All findings are specific to FD001 and the settings tested.

## 5. Reproduce and inspect

- [Analysis notebook](experiments/justine-validation/fair_comparison.ipynb): saved tables and figures, training curves, prediction examples, alert thresholds, and robustness analysis.
- [Shared data pipeline](experiments/justine-validation/common/data.py) · [settings](experiments/justine-validation/common/settings.py) · [GRU/LSTM training](experiments/justine-validation/rnn_fair.py) · [robustness runs](experiments/justine-validation/fair_extra.py) · [saved outputs](experiments/justine-validation/results/).
- [Original benchmark and figures](REVIEW-original.md): five configurations with fixed model settings and checkpoint selection on 20 uncapped validation cutoffs; includes the stride-5 experiment. Its plots and scores are not from the tuned setup.
- NASA dataset: [C-MAPSS FD001 on Dashlink](https://c3.ndc.nasa.gov/dashlink/resources/139/); [original dataset notes](raw/readme.txt).

The [original validation branch](https://github.com/GitHub-Zho/ece1553-fd001-rul/tree/4e66f1828d40f4fa37aee4d97e34f50f6e5b2ff9) is preserved under `experiments/justine-validation/`. Run commands from that directory so relative paths resolve. To re-run the notebook, install its Python dependencies (NumPy, PyTorch, Matplotlib, pandas and Jupyter) and use the committed results and checkpoints. Retraining writes to the experiment's results location by default, so use a separate checkout for new runs.
