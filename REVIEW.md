# What the LSTM learned on FD001

The original LSTM remains the team entry. Its mean validation RMSE was **34.71 cycles** across seeds 42, 43 and 44. The extra analysis below uses the same 20 development engines. Official test performance and the three-model ranking are pending the other two models.

## How much does the model miss by near failure?

The main validation sample has one saved cutoff per engine, with 35–203 cycles remaining. Six of those 20 cutoffs exceed the 125-cycle training target cap. Those six account for 76.6%, 72.9% and 70.1% of squared error for seeds 42, 43 and 44. This makes the headline number particularly sensitive to long-lived engines.

To examine shorter horizons, we applied the saved checkpoints to every complete 30-cycle window ending before failure on the same validation engines. For each band we first averaged errors within each engine, then across contributing engines. RMSE takes the square root of that engine-weighted mean squared error. The table averages the resulting statistics across three seeds, in cycles.

| Actual RUL | Engines | Windows | MAE | RMSE | Mean prediction minus actual |
|---|---:|---:|---:|---:|---:|
| 1–30 | 20 | 600 | 6.66 | 9.82 | +5.22 |
| 31–125 | 20 | 1,878 | 15.81 | 19.86 | +6.19 |
| 126+ | 18 | 1,026 | 40.31 | 49.97 | −40.25 |

![Validation RMSE and signed error by remaining life. Bars show three-seed means, and points show each seed.](results/stage_review.png)

The model overestimated remaining life by **5.22 cycles on average** in the final 30 cycles. That direction of error matters because an overly optimistic prediction can delay maintenance. At long horizons the model underestimated RUL. The training target maps every raw value above 125 to 125, which removes the incentive to distinguish 150 remaining cycles from 200.

These are descriptive results from overlapping windows of 20 validation engines. The 3,504 windows are correlated and the checkpoints were selected using these engines. Use the fixed 20 endpoints for model selection and the official 100 test endpoints for the final comparison.

## Why the runs ended at different epochs

The kickoff specifies a maximum of 100 epochs and patience 10. The best epochs were 46, 5 and 2. Training ended at 56, 15 and 12. For seed 44, the RMSE at epoch 12 was 36.767, slightly above the epoch-2 best of 36.758. The counter resets only at a new minimum. Whether these runs would improve later is unknown.

## Does pooling hidden states help?

The main experiment already used all ten tuning trials. As a separate exploratory check after tuning, we kept the selected 8 units, Adam learning rate 0.005, 777 parameters, the three seeds and the same early-stopping rule. We changed only the input to the linear output layer. The alternative gives equal weight to the final hidden state and the mean hidden state over all 30 steps. It received no hyperparameter search or test scoring.

| Readout | Seed 42 RMSE | Seed 43 RMSE | Seed 44 RMSE | Mean ± sample SD | Mean MAE | Mean NASA sum |
|---|---:|---:|---:|---:|---:|---:|
| Final hidden state | 30.20 | 37.18 | 36.76 | 34.71 ± 3.91 | 26.89 | 1,214.08 |
| Final and mean states | 29.68 | 37.60 | 38.02 | 35.10 ± 4.70 | 27.43 | 1,238.31 |

Pooling improved seed 42 by 0.52 cycles and worsened the other two. The mean difference of 0.39 cycles is small relative to seed variation. These results give little reason to change the original model. The exploratory variant lives outside the team comparison.

## Reproduce the checks

Run `python validation_review.py` with the supplied checkpoints to rebuild [endpoint metrics](results/endpoint_review.csv), [stage metrics](results/stage_review.csv) and the figure. Run `python pooled_lstm.py` first to retrain the exploratory variant. Its files are in `results/pooled/`. The main workflow and its test predictions use `results/final/`.

## Final comparison

With all nine frozen prediction files in place, run `python compare_team.py test` once. Report the per-model mean and sample SD across seeds, then the GRU and LSTM differences from MLP in cycles. Negative differences favor the recurrent model. The comparison uses 5,000 paired bootstrap samples of engines with replacement. Each draw uses the same engine indices for every seed and model. The 95% percentile interval describes variation across engines conditional on these fitted models. The separate seed SD describes training variation.

Use the same hardware and thread settings for a speed comparison. The experiment compares current-cycle MLP predictions with recurrent predictions that also see history. Architecture and access to earlier observations both change.
