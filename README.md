# Turbofan remaining useful life on FD001

**University of Toronto · ECE1553H Applied Deep Learning · Fall 2026 · Group 14**

Yuchen Zhou (LSTM), Jay Soni (MLP), and Justine Meriel (GRU). Data, evaluation, and reporting are shared across the comparison.

Given 14 simulated turbofan sensor channels, estimate the remaining operating cycles at the latest observed cycle. The MLP reads the last five observations. GRU and LSTM read every observation from cycle 1 through the prediction endpoint. An additional MLP run isolates the effect of sampling training endpoints every fifth cycle rather than every cycle.

**Start with the [experiment review](REVIEW.md), then open the [results tables](docs/fd001-results.md) or [engine-level trajectory](docs/fd001-validation-engine-7.svg).**

## Run a prediction

Install [the requirements](requirements.txt) in a fresh Python environment. The frozen runs used Python 3.12 and PyTorch 2.6.0 CPU; see [run metadata](results_full_history/protocol.json) for exact versions and data hashes.

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_experiment
python experiment.py demo mlp
python experiment.py demo mlp_stride5
python experiment.py demo gru
python experiment.py demo lstm
```

The example is held-out development engine 7 at cycle 56. Actual RUL is 203 cycles. Pass `--seed 43`, `--engine 7` or `--cycle 55` after the model to change the example. Both MLPs can predict at any observed endpoint from cycle 5 onward, even though one sees only multiples of five during training.

## Evaluate and explore

```sh
python render_review.py
python visualize_trajectory.py
```

These commands read the frozen files; they do not retrain. The overview includes [per-seed scores and bootstrap intervals](docs/fd001-results.md), [training curves](docs/fd001-training-curves.svg), [official-test predictions vs. true RUL](docs/fd001-test-predictions.svg), and [a worked-engine CSV](docs/fd001-validation-engine-7.csv) showing actual RUL, all seed predictions, three-seed means, and sample standard deviations. The [test prediction table](docs/fd001-test-predictions.csv) has one row per official test engine.

To retrain, use a new output directory; the bundled checkpoints are the benchmark record.

```sh
for model in mlp mlp_stride5 gru lstm; do
  python experiment.py --output runs/retrain train "$model"
done
python experiment.py --output runs/retrain score
python render_review.py --results runs/retrain --out runs/retrain/docs
python visualize_trajectory.py --results runs/retrain --out runs/retrain/docs
```

`score` reloads the 12 final checkpoints, verifies validation scores and evaluates the official test data. Do not use test scores to revise the configuration.

- [experiment.py](experiment.py): preprocessing, training, checkpoint selection, prediction and scoring.
- [results_full_history/](results_full_history/): run metadata, tuning logs, final checkpoint files and raw predictions.
- [raw/](raw/): NASA FD001 simulator data and [original dataset notes](raw/readme.txt). Citation: Saxena, Goebel, Simon and Eklund, *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*, PHM 2008. [Dataset archive](https://zenodo.org/records/15346912).

## Early-stopping sensitivity

The [80-epoch ablation](docs/fd001-patience-ablation.md) keeps the data, architectures, frozen hyperparameters and seeds unchanged and disables the patience rule. It compares the original best checkpoint, the best validation checkpoint from all 80 epochs, and the final epoch. The main benchmark above remains unchanged.

```sh
python patience_ablation.py --help          # inspect the CLI
python render_patience_ablation.py          # regenerates the ablation evidence from saved files
```

For a fresh rerun use `python patience_ablation.py --output runs/no-patience train lstm 42`; repeat for the four model names and three seeds, then run the same command with `score` instead of `train lstm 42`.
