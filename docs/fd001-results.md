# Frozen FD001 results

Regenerated from the checked-in predictions by `python render_review.py`.
RMSE and MAE are in cycles. NASA score is summed over engines; lower is better.

## Validation
One endpoint per engine, 20 engines.

| Model | Seed | RMSE | MAE | NASA score |
| --- | ---: | ---: | ---: | ---: |
| MLP | 42 | 33.84 | 25.87 | 2563.41 |
| MLP | 43 | 33.78 | 26.38 | 1727.04 |
| MLP | 44 | 34.46 | 27.66 | 1966.58 |
| MLP_STRIDE5 | 42 | 34.15 | 26.05 | 2991.81 |
| MLP_STRIDE5 | 43 | 33.80 | 26.20 | 1779.10 |
| MLP_STRIDE5 | 44 | 34.68 | 27.92 | 1747.80 |
| GRU | 42 | 25.61 | 15.64 | 609.18 |
| GRU | 43 | 33.83 | 26.85 | 1150.53 |
| GRU | 44 | 25.61 | 16.23 | 603.96 |
| LSTM | 42 | 35.11 | 27.21 | 1462.34 |
| LSTM | 43 | 27.07 | 17.99 | 752.35 |
| LSTM | 44 | 35.40 | 27.25 | 2264.95 |

| Model | RMSE (mean ± SD) | MAE (mean ± SD) | NASA (mean ± SD) |
| --- | ---: | ---: | ---: |
| MLP | 34.03 ± 0.38 | 26.64 ± 0.92 | 2085.67 ± 430.72 |
| MLP_STRIDE5 | 34.21 ± 0.45 | 26.72 ± 1.04 | 2172.90 ± 709.37 |
| GRU | 28.35 ± 4.75 | 19.57 ± 6.30 | 787.89 ± 314.07 |
| LSTM | 32.52 ± 4.73 | 24.15 ± 5.34 | 1493.21 ± 756.77 |

| Pair (first minus second) | Δ RMSE | 95% paired bootstrap interval |
| --- | ---: | ---: |
| MLP_STRIDE5 − MLP | +0.18 | [-0.29, +0.58] |
| GRU − MLP | -5.68 | [-14.17, +0.63] |
| LSTM − MLP | -1.50 | [-6.21, +2.22] |
| LSTM − GRU | +4.17 | [+1.27, +8.31] |
| GRU − MLP_STRIDE5 | -5.86 | [-14.19, +0.19] |
| LSTM − MLP_STRIDE5 | -1.69 | [-6.19, +1.80] |

## Official test
One endpoint per engine, 100 engines.

| Model | Seed | RMSE | MAE | NASA score |
| --- | ---: | ---: | ---: | ---: |
| MLP | 42 | 27.70 | 21.66 | 9040.63 |
| MLP | 43 | 25.72 | 19.75 | 6040.05 |
| MLP | 44 | 26.95 | 21.73 | 6238.91 |
| MLP_STRIDE5 | 42 | 28.35 | 22.19 | 10263.73 |
| MLP_STRIDE5 | 43 | 26.45 | 20.45 | 8139.40 |
| MLP_STRIDE5 | 44 | 25.56 | 20.18 | 4968.80 |
| GRU | 42 | 12.89 | 9.24 | 268.02 |
| GRU | 43 | 23.15 | 18.82 | 2032.71 |
| GRU | 44 | 12.68 | 9.32 | 272.97 |
| LSTM | 42 | 23.82 | 17.91 | 4050.43 |
| LSTM | 43 | 12.83 | 9.67 | 251.33 |
| LSTM | 44 | 27.76 | 21.81 | 7897.85 |

| Model | RMSE (mean ± SD) | MAE (mean ± SD) | NASA (mean ± SD) |
| --- | ---: | ---: | ---: |
| MLP | 26.79 ± 1.00 | 21.05 ± 1.12 | 7106.53 ± 1677.93 |
| MLP_STRIDE5 | 26.79 ± 1.43 | 20.94 ± 1.09 | 7790.65 ± 2664.63 |
| GRU | 16.24 ± 5.98 | 12.46 ± 5.51 | 857.90 ± 1017.42 |
| LSTM | 21.47 ± 7.74 | 16.46 ± 6.20 | 4066.53 ± 3823.28 |

| Pair (first minus second) | Δ RMSE | 95% paired bootstrap interval |
| --- | ---: | ---: |
| MLP_STRIDE5 − MLP | -0.01 | [-0.21, +0.19] |
| GRU − MLP | -10.55 | [-13.99, -7.09] |
| LSTM − MLP | -5.32 | [-6.97, -3.67] |
| LSTM − GRU | +5.23 | [+3.19, +7.22] |
| GRU − MLP_STRIDE5 | -10.55 | [-14.05, -7.01] |
| LSTM − MLP_STRIDE5 | -5.32 | [-7.02, -3.59] |

Bootstrap uses 5,000 resamples of whole engines, pairing the engine indices across all models and seeds. It estimates uncertainty conditional on the fitted runs, not seed-to-seed or split-to-split uncertainty.

## Training and checkpoint selection

| Model | Seed | Best epoch by validation RMSE | Last epoch |
| --- | ---: | ---: | ---: |
| MLP | 42 | 19 | 29 |
| MLP | 43 | 26 | 36 |
| MLP | 44 | 15 | 25 |
| MLP_STRIDE5 | 42 | 19 | 29 |
| MLP_STRIDE5 | 43 | 26 | 36 |
| MLP_STRIDE5 | 44 | 13 | 23 |
| GRU | 42 | 57 | 67 |
| GRU | 43 | 12 | 22 |
| GRU | 44 | 58 | 68 |
| LSTM | 42 | 18 | 28 |
| LSTM | 43 | 66 | 76 |
| LSTM | 44 | 15 | 25 |
