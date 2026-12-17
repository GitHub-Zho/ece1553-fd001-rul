# FD001: What changes without early stopping?

A matched sensitivity experiment for the existing 5-cycle MLP and full-history GRU/LSTM benchmark. This is not a replacement leaderboard.

The split, input protocol, target cap, batch order, frozen widths and learning rates, and seeds 42–44 were held fixed. All 12 runs trained for 80 epochs, with no patience condition. The unchanged learning-curve prefixes reproduce through the original stopping point. No hyperparameters were re-tuned. We report three checkpoint choices: the original patience-10 checkpoint, the lowest validation RMSE over all 80 epochs, and epoch 80 regardless of validation. Test metrics are retrospective sensitivity checks on a previously used split and did not determine the checkpoint.

## Validation and official test RMSE

Means ± sample SD over three seeds; lower is better. Units are operating cycles.

| Split | Model | Patience 10: val-best | All 80: val-best | All 80: epoch 80 |
| --- | --- | ---: | ---: | ---: |
| Validation | MLP (dense) | 34.03 ± 0.38 | 33.77 ± 0.37 | 36.15 ± 4.07 |
| Validation | MLP (stride-5) | 34.21 ± 0.45 | 33.85 ± 0.17 | 36.17 ± 2.46 |
| Validation | GRU | 28.35 ± 4.75 | 25.95 ± 0.59 | 26.68 ± 0.93 |
| Validation | LSTM | 32.52 ± 4.73 | 31.71 ± 4.25 | 35.52 ± 7.95 |
| Official test | MLP (dense) | 26.79 ± 1.00 | 25.23 ± 2.30 | 22.08 ± 2.74 |
| Official test | MLP (stride-5) | 26.79 ± 1.43 | 25.57 ± 1.71 | 21.91 ± 3.31 |
| Official test | GRU | 16.24 ± 5.98 | 13.04 ± 0.45 | 13.07 ± 0.86 |
| Official test | LSTM | 21.47 ± 7.74 | 19.45 ± 6.47 | 18.51 ± 5.57 |

## GRU and LSTM seed-by-seed

| Model | Seed | Original best / stop | New best / stop | Val: old → new-best → epoch 80 | Test: old → new-best → epoch 80 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GRU | 42 | 57 / 67 | 57 / 80 | 25.61 → 25.61 → 26.98 | 12.89 → 12.89 → 14.03 |
| GRU | 43 | 12 / 22 | 71 / 80 | 33.83 → 26.63 → 27.43 | 23.15 → 13.54 → 12.34 |
| GRU | 44 | 58 / 68 | 58 / 80 | 25.61 → 25.61 → 25.64 | 12.68 → 12.68 → 12.85 |
| LSTM | 42 | 18 / 28 | 30 / 80 | 35.11 → 33.93 → 34.75 | 23.82 → 20.78 → 22.75 |
| LSTM | 43 | 66 / 76 | 78 / 80 | 27.07 → 26.82 → 27.98 | 12.83 → 12.43 → 12.20 |
| LSTM | 44 | 15 / 25 | 49 / 80 | 35.40 → 34.40 → 43.83 | 27.76 → 25.15 → 20.57 |

## Paired changes in RMSE

The differences below use the same engines in each condition and 5,000 engine bootstrap resamples. The interval is conditional on these fitted seeds.

| Pair (first minus second) | Validation Δ [95% interval] | Test Δ [95% interval] |
| --- | ---: | ---: |
| MLP (dense): full-run best − original best | -0.26 [-1.33, +0.70] | -1.56 [-2.33, -0.84] |
| MLP (stride-5): full-run best − original best | -0.36 [-1.67, +0.69] | -1.22 [-2.11, -0.40] |
| GRU: full-run best − original best | -2.40 [-4.71, -0.74] | -3.20 [-4.36, -2.12] |
| LSTM: full-run best − original best | -0.81 [-3.37, +1.20] | -2.02 [-2.98, -1.16] |
| LSTM − GRU: full-run best | +5.76 [+2.99, +9.82] | +6.42 [+3.55, +9.26] |

## Reading the curves

![Validation curves with the original stop and full-run checkpoint](fd001-patience-validation.svg)

[Training loss curves](fd001-patience-training.svg) · [Full per-seed comparison CSV](fd001-patience-by-seed.csv)

Training loss and validation RMSE measure different things. A falling training loss shows the model is fitting its capped training targets better; lower uncapped validation RMSE is separate evidence that it generalizes better on these held-out engines.

## Interpretation

- **LSTM:** A better validation checkpoint was found after the old stop for seed(s) 42, 43, 44. Full-run best minus original best was -0.81 cycles on validation and -2.02 cycles on official test.
- **GRU:** A better validation checkpoint was found after the old stop for seed(s) 43. Full-run best minus original best was -2.40 cycles on validation and -3.20 cycles on official test.

Validation-selected checkpoints can move when we extend the search over epochs. This experiment checks the effect of the stopping rule at the same hyperparameters; it does not diagnose dataset size or prove a model family is intrinsically easier to optimize.
