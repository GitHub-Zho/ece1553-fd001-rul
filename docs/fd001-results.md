# Frozen FD001 results

Regenerated from the checked-in predictions by `python render_review.py`.
RMSE and MAE are in cycles. NASA score is summed over engines; lower is better.

## Validation
One endpoint per engine, 20 engines.

| Model | Seed | RMSE | MAE | NASA score |
| --- | ---: | ---: | ---: | ---: |
| MLP (1 cycle) | 42 | 35.89 | 28.19 | 1636.37 |
| MLP (1 cycle) | 43 | 35.58 | 27.67 | 1828.37 |
| MLP (1 cycle) | 44 | 36.05 | 28.33 | 1757.34 |
| MLP (5 cycles) | 42 | 33.84 | 25.87 | 2563.41 |
| MLP (5 cycles) | 43 | 33.37 | 25.44 | 1888.43 |
| MLP (5 cycles) | 44 | 34.10 | 26.80 | 1762.93 |
| MLP (5 cycles, stride 5) | 42 | 34.04 | 25.75 | 2899.97 |
| MLP (5 cycles, stride 5) | 43 | 33.80 | 26.20 | 1779.10 |
| MLP (5 cycles, stride 5) | 44 | 33.72 | 25.83 | 2101.52 |
| GRU | 42 | 25.61 | 15.64 | 609.18 |
| GRU | 43 | 26.63 | 18.02 | 588.81 |
| GRU | 44 | 25.61 | 16.23 | 603.96 |
| LSTM | 42 | 33.93 | 25.54 | 1312.90 |
| LSTM | 43 | 26.82 | 16.94 | 742.11 |
| LSTM | 44 | 34.40 | 25.59 | 1813.65 |

| Model | RMSE (mean ± SD) | MAE (mean ± SD) | NASA (mean ± SD) |
| --- | ---: | ---: | ---: |
| MLP (1 cycle) | 35.84 ± 0.24 | 28.06 ± 0.35 | 1740.69 ± 97.07 |
| MLP (5 cycles) | 33.77 ± 0.37 | 26.04 ± 0.70 | 2071.59 ± 430.53 |
| MLP (5 cycles, stride 5) | 33.85 ± 0.17 | 25.93 ± 0.24 | 2260.20 ± 577.04 |
| GRU | 25.95 ± 0.59 | 16.63 ± 1.24 | 600.65 ± 10.58 |
| LSTM | 31.71 ± 4.25 | 22.69 ± 4.98 | 1289.55 ± 536.15 |

| Pair (first minus second) | Δ RMSE | 95% paired bootstrap interval |
| --- | ---: | ---: |
| MLP (5 cycles) − MLP (1 cycle) | -2.07 | [-5.78, +0.94] |
| MLP (5 cycles, stride 5) − MLP (1 cycle) | -1.99 | [-5.55, +0.96] |
| GRU − MLP (1 cycle) | -9.89 | [-19.50, -3.03] |
| LSTM − MLP (1 cycle) | -4.13 | [-10.05, +0.43] |
| MLP (5 cycles, stride 5) − MLP (5 cycles) | +0.08 | [-0.81, +0.79] |
| GRU − MLP (5 cycles) | -7.82 | [-17.68, -0.85] |
| LSTM − MLP (5 cycles) | -2.06 | [-8.20, +2.65] |
| LSTM − GRU | +5.76 | [+2.99, +9.82] |
| GRU − MLP (5 cycles, stride 5) | -7.90 | [-17.80, -1.07] |
| LSTM − MLP (5 cycles, stride 5) | -2.14 | [-8.32, +2.48] |

## Official test
One endpoint per engine, 100 engines.

| Model | Seed | RMSE | MAE | NASA score |
| --- | ---: | ---: | ---: | ---: |
| MLP (1 cycle) | 42 | 23.85 | 18.74 | 4081.98 |
| MLP (1 cycle) | 43 | 24.02 | 18.82 | 5582.36 |
| MLP (1 cycle) | 44 | 22.35 | 16.85 | 2760.52 |
| MLP (5 cycles) | 42 | 27.70 | 21.66 | 9040.63 |
| MLP (5 cycles) | 43 | 24.86 | 19.56 | 4147.14 |
| MLP (5 cycles) | 44 | 23.14 | 17.37 | 3836.25 |
| MLP (5 cycles, stride 5) | 42 | 26.66 | 20.61 | 7940.71 |
| MLP (5 cycles, stride 5) | 43 | 26.45 | 20.45 | 8139.40 |
| MLP (5 cycles, stride 5) | 44 | 23.60 | 17.56 | 3826.16 |
| GRU | 42 | 12.89 | 9.24 | 268.02 |
| GRU | 43 | 13.54 | 9.79 | 349.95 |
| GRU | 44 | 12.68 | 9.32 | 272.97 |
| LSTM | 42 | 20.78 | 15.74 | 1547.15 |
| LSTM | 43 | 12.43 | 9.23 | 232.86 |
| LSTM | 44 | 25.15 | 18.67 | 13849.19 |

| Model | RMSE (mean ± SD) | MAE (mean ± SD) | NASA (mean ± SD) |
| --- | ---: | ---: | ---: |
| MLP (1 cycle) | 23.41 ± 0.92 | 18.14 ± 1.11 | 4141.62 ± 1411.87 |
| MLP (5 cycles) | 25.23 ± 2.30 | 19.53 ± 2.14 | 5674.67 ± 2919.15 |
| MLP (5 cycles, stride 5) | 25.57 ± 1.71 | 19.54 ± 1.71 | 6635.43 ± 2434.92 |
| GRU | 13.04 ± 0.45 | 9.45 ± 0.30 | 296.98 ± 45.94 |
| LSTM | 19.45 ± 6.47 | 14.54 ± 4.83 | 5209.74 ± 7510.79 |

| Pair (first minus second) | Δ RMSE | 95% paired bootstrap interval |
| --- | ---: | ---: |
| MLP (5 cycles) − MLP (1 cycle) | +1.82 | [+0.60, +3.13] |
| MLP (5 cycles, stride 5) − MLP (1 cycle) | +2.16 | [+0.82, +3.63] |
| GRU − MLP (1 cycle) | -10.37 | [-14.50, -6.29] |
| LSTM − MLP (1 cycle) | -3.95 | [-5.79, -1.99] |
| MLP (5 cycles, stride 5) − MLP (5 cycles) | +0.34 | [-0.07, +0.71] |
| GRU − MLP (5 cycles) | -12.20 | [-16.53, -7.79] |
| LSTM − MLP (5 cycles) | -5.78 | [-7.59, -3.88] |
| LSTM − GRU | +6.42 | [+3.55, +9.26] |
| GRU − MLP (5 cycles, stride 5) | -12.54 | [-16.99, -8.01] |
| LSTM − MLP (5 cycles, stride 5) | -6.12 | [-7.99, -4.17] |

Bootstrap uses 5,000 resamples of whole engines, pairing the engine indices across all models and seeds. It estimates uncertainty conditional on the fitted runs, not seed-to-seed or split-to-split uncertainty.

## Training and checkpoint selection

| Model | Seed | Best epoch by validation RMSE | Last epoch |
| --- | ---: | ---: | ---: |
| MLP (1 cycle) | 42 | 47 | 80 |
| MLP (1 cycle) | 43 | 77 | 80 |
| MLP (1 cycle) | 44 | 63 | 80 |
| MLP (5 cycles) | 42 | 19 | 80 |
| MLP (5 cycles) | 43 | 77 | 80 |
| MLP (5 cycles) | 44 | 66 | 80 |
| MLP (5 cycles, stride 5) | 42 | 48 | 80 |
| MLP (5 cycles, stride 5) | 43 | 26 | 80 |
| MLP (5 cycles, stride 5) | 44 | 65 | 80 |
| GRU | 42 | 57 | 80 |
| GRU | 43 | 71 | 80 |
| GRU | 44 | 58 | 80 |
| LSTM | 42 | 30 | 80 |
| LSTM | 43 | 78 | 80 |
| LSTM | 44 | 49 | 80 |
