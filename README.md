# Turbofan remaining useful life on FD001

**University of Toronto · ECE1553H Applied Deep Learning · Fall 2026 · Group 14**

Yuchen Zhou (LSTM), Jay Soni (MLP), and Justine Meriel (GRU). Data, evaluation, and reporting are shared across the comparison.

Given 14 simulated turbofan sensor channels, estimate the remaining operating cycles at the latest observed cycle. The one-cycle MLP reads the current observation; the five-cycle MLPs read the last five observations. GRU and LSTM read every observation from cycle 1 through the prediction endpoint. An additional MLP run compares the effect of sampling training endpoints every fifth cycle rather than every cycle.

**Start with the [final experiment report](REVIEW.md) and its [dataset walkthrough](REVIEW.md#1-data-from-nasa-file-to-model-input), then open the [results tables](docs/fd001-results.md) or [one-engine prediction comparison](REVIEW.md#worked-example-engine-7-failure-at-cycle-259).**

The report also includes a [separate tuned MLP window sweep](REVIEW.md#5-follow-up-experiment-how-much-history-helps-an-mlp) from 1 to 30 cycles. Its plot and metrics are included here; the original sweep code, run histories and checkpoints remain at [Jay's pinned commit](https://github.com/GitHub-Zho/ece1553-fd001-rul/tree/c6ea4a0b12ff25c1eee11c85e95b84117ac098e2). Its training and selection protocol differs from the shared benchmark below.

## Run a prediction

Install [the requirements](requirements.txt) in a fresh Python environment. The frozen runs used Python 3.12 and PyTorch 2.6.0 CPU; see [run metadata](results_full_history/protocol.json) for exact versions and data hashes.

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_experiment
python experiment.py demo mlp_one_cycle
python experiment.py demo mlp
python experiment.py demo mlp_stride5
python experiment.py demo gru
python experiment.py demo lstm
```

The example is held-out development engine 7 at cycle 56. Actual RUL is 203 cycles. Pass `--seed 43`, `--engine 7` or `--cycle 55` after the model to change the example. All MLPs can predict at any observed endpoint from cycle 5 onward, even though one sees only multiples of five during training.

## Evaluate and explore

```sh
python render_review.py
python visualize_trajectory.py
python visualize_dataset.py
python plot_rul_comparison.py
```

These commands read the frozen files; they do not retrain. See the [real sensor inputs](docs/fd001-data-inputs.svg), [engine split](docs/fd001-data-split.svg), [per-model RUL curves](docs/fd001-validation-engine-7-curves.svg) and [test errors by RUL band](docs/fd001-test-rul-bands.svg). The overview includes [per-seed scores and bootstrap intervals](docs/fd001-results.md), [training curves](docs/fd001-training-curves.svg), [official-test predictions vs. true RUL](docs/fd001-test-predictions.svg), and [a full-cycle worked-engine CSV](docs/fd001-validation-engine-7.csv) showing ground truth, seed predictions, means, and signed errors. The [test prediction table](docs/fd001-test-predictions.csv) has one row per official test engine.

Training runs exactly **80 epochs with no early stopping**. Each seed's benchmark checkpoint is the one with the lowest validation RMSE among those 80 epochs, not automatically the last epoch. To retrain, use a new output directory; the bundled checkpoints are the benchmark record.

```sh
for model in mlp_one_cycle mlp mlp_stride5 gru lstm; do
  python experiment.py --output runs/retrain train "$model"
done
python experiment.py --output runs/retrain score
python render_review.py --results runs/retrain --out runs/retrain/docs
python visualize_trajectory.py --results runs/retrain --out runs/retrain/docs
python plot_rul_comparison.py --docs runs/retrain/docs --aggregate runs/retrain/aggregate.json
```

`score` reloads the 15 final checkpoints, verifies validation scores and evaluates the official test data. Do not use test scores to revise the configuration.

- [experiment.py](experiment.py): preprocessing, training, checkpoint selection, prediction and scoring.
- [results_full_history/](results_full_history/): run metadata, 80-epoch training histories, final checkpoints and engine-level predictions.
- [raw/](raw/): NASA FD001 simulator data and [original dataset notes](raw/readme.txt). Citation: Saxena, Goebel, Simon and Eklund, *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*, PHM 2008. [Dataset archive](https://zenodo.org/records/15346912).
