"""FD001 latest protocol: 5-cycle MLP, causal full histories for GRU and LSTM."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from config import CAP, CUTOFF_SEED, FINAL_SEEDS, RAW, SENSORS, SPLIT_SEED
from metrics import scores

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results_full_history"
MODELS = ("mlp", "mlp_stride5", "gru", "lstm", "mlp_one_cycle")
MIN_CYCLE = 5
ENGINES_PER_BATCH = 8
TRAINING_EPOCHS = 80
THREADS = 1
FIXED_WIDTHS = {"mlp": 32, "mlp_stride5": 32, "mlp_one_cycle": 32, "gru": 16, "lstm": 16}
LEARNING_RATE = .008
VALIDATION_MANIFEST = ROOT / "prepared" / "validation_manifest.csv"


def fixed_settings(model):
    return dict(model=model, width=FIXED_WIDTHS[model], optimizer="Adam",
                learning_rate=LEARNING_RATE)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def write_csv(path, fields, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


def raw_engines(split):
    rows = np.loadtxt(RAW / f"{split}_FD001.txt")
    if rows.shape[1] != 26 or not np.isfinite(rows).all():
        raise ValueError("Unexpected raw dataset")
    if not np.array_equal(np.unique(rows[:, 0]), np.arange(1, 101)):
        raise ValueError("Expected engine IDs 1 to 100")
    out = {}
    for engine in range(1, 101):
        r = rows[rows[:, 0] == engine]
        if not np.array_equal(r[:, 1], np.arange(1, len(r) + 1)):
            raise ValueError(f"Engine {engine} has missing or disordered cycles")
        out[engine] = r[:, [4 + sensor for sensor in SENSORS]]
    return out


def development():
    dev = raw_engines("train")
    ids = np.random.default_rng(SPLIT_SEED).permutation(np.arange(1, 101))
    train, val = sorted(map(int, ids[:80])), sorted(map(int, ids[80:]))
    rows = np.concatenate([dev[i] for i in train])
    lo, hi = rows.min(axis=0), rows.max(axis=0)
    if not np.all(hi > lo):
        raise ValueError("A selected sensor has no training variation")
    with VALIDATION_MANIFEST.open(newline="") as f:
        manifest = list(csv.DictReader(f))
    cutoffs = {int(row["engine"]): int(row["cutoff_cycle"]) for row in manifest}
    if len(manifest) != len(cutoffs) or sorted(cutoffs) != val:
        raise ValueError("Validation manifest keys do not match the held-out engine split")
    for row in manifest:
        i = int(row["engine"])
        if int(row["trajectory_length"]) != len(dev[i]) or not MIN_CYCLE <= cutoffs[i] < len(dev[i]):
            raise ValueError(f"Invalid fixed cutoff for validation engine {i}")
    scale = lambda x: torch.from_numpy(((x - lo) / (hi - lo)).astype(np.float32))
    return [(i, scale(dev[i])) for i in train], [(i, scale(dev[i][:cutoffs[i]]), len(dev[i]) - cutoffs[i]) for i in val], lo, hi


class Predictor(nn.Module):
    def __init__(self, kind, width):
        super().__init__()
        self.kind = kind
        if kind.startswith("mlp"):
            self.net = nn.Sequential(nn.Linear((1 if kind == "mlp_one_cycle" else MIN_CYCLE) * len(SENSORS), width),
                                     nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                     nn.Linear(width, 1))
        else:
            recurrent = {"gru": nn.GRU, "lstm": nn.LSTM}[kind]
            self.rnn = recurrent(len(SENSORS), width, batch_first=True)
            self.head = nn.Linear(width, 1)

    def forward(self, x):
        if self.kind == "mlp_one_cycle":
            return self.net(x).squeeze(-1)
        if self.kind.startswith("mlp"):
            # Append four artificial outputs at the start for index alignment.
            # They are masked out of training and never read at evaluation.
            windows = x.unfold(1, MIN_CYCLE, 1).transpose(2, 3).flatten(2)
            z = self.net(windows).squeeze(-1)
            return nn.functional.pad(z, (MIN_CYCLE - 1, 0))
        # For unidirectional recurrence, output at t is exactly the output
        # on prefix 1:t with the same zero initial state, even if later input
        # is present/right padded. Reuse prefixes to avoid O(T^2) work.
        z, _ = self.rnn(x)
        return self.head(z).squeeze(-1)


def pad(trajectories):
    return nn.utils.rnn.pad_sequence(trajectories, batch_first=True)


def training_batch(items, stride=1):
    trajectories = [x for _, x in items]
    x = pad(trajectories)
    lengths = torch.tensor([len(xx) for xx in trajectories])
    cycle = torch.arange(1, x.shape[1] + 1)[None, :]
    y = lengths[:, None] - cycle
    mask = (cycle >= MIN_CYCLE) & (cycle <= lengths[:, None]) & (cycle % stride == 0)
    return x, y.clamp(min=0, max=CAP).float() / CAP, mask


def eval_batch(items):
    x = pad([row[1] for row in items])
    end = torch.tensor([len(row[1]) - 1 for row in items])
    return x, end


@torch.no_grad()
def predict(net, batch):
    net.eval()
    x, end = batch
    return (net(x)[torch.arange(len(end)), end] * CAP).numpy()


def fit(kind, width, lr, seed, train, val, dest):
    random.seed(seed)
    np_rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = Predictor(kind, width)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    vy = np.asarray([row[2] for row in val], dtype=np.float64)
    vb = eval_batch(val)
    stride = 5 if kind == "mlp_stride5" else 1
    history, best, best_epoch = [], float("inf"), None
    for epoch in range(1, TRAINING_EPOCHS + 1):
        net.train()
        order = np_rng.permutation(len(train))
        n, total = 0, 0.0
        for offset in range(0, len(train), ENGINES_PER_BATCH):
            xb, yb, mask = training_batch([train[i] for i in order[offset:offset + ENGINES_PER_BATCH]], stride=stride)
            opt.zero_grad(set_to_none=True)
            sq = (net(xb)[mask] - yb[mask]).square()
            sq.mean().backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
            n += sq.numel()
            total += sq.detach().sum().item()
        # Validation is uncapped with original cycle units.
        vp = predict(net, vb)
        rmse = scores(vy, vp)["RMSE"]
        history.append((epoch, total * CAP**2 / n, rmse))
        if rmse < best:
            best, best_epoch = rmse, epoch
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            best_predictions = vp
    dest.mkdir(parents=True, exist_ok=True)
    torch.save(state, dest / "best.pt")
    write_csv(dest / "history.csv", ("epoch", "train_capped_MSE_cycles_squared", "validation_RMSE_cycles"), history)
    save_predictions(dest / "val_predictions.csv", val, best_predictions)
    summary = dict(model=kind, seed=seed, width=width, learning_rate=lr,
                   optimizer="Adam", parameters=sum(p.numel() for p in net.parameters()),
                   best_epoch=best_epoch, epochs_completed=TRAINING_EPOCHS,
                   engines_per_batch=ENGINES_PER_BATCH, training_endpoint_count=n, training_stride=stride,
                   validation=scores(vy, best_predictions))
    write_json(dest / "summary.json", summary)
    print(f"{kind:4} seed={seed} width={width:2} lr={lr:.3f} val={best:6.2f} epochs={best_epoch}/{epoch}", flush=True)
    return summary


def save_predictions(path, items, predictions):
    assert len(items) == len(predictions) and np.isfinite(predictions).all()
    write_csv(path, ("engine", "cycle", "true_RUL", "pred_RUL"),
              ((i, len(x), float(y), float(p)) for (i, x, y), p in zip(items, predictions)))


def train_model(model, output, seeds=FINAL_SEEDS):
    """Train the fixed architecture through epoch 80 before selecting a checkpoint."""
    root = output / model
    settings = fixed_settings(model)
    config_path = root / "frozen.json"
    if config_path.is_file() and json.loads(config_path.read_text()) != settings:
        raise ValueError(f"Existing model configuration does not match: {config_path}")
    destinations = {seed: root / "final" / f"seed_{seed}" for seed in seeds}
    for dest in destinations.values():
        if dest.exists():
            raise FileExistsError(f"Run output already exists: {dest}")
    train, val, _, _ = development()
    root.mkdir(parents=True, exist_ok=True)
    if not config_path.exists():
        write_json(config_path, settings)
    for seed, dest in destinations.items():
        fit(model, settings["width"], settings["learning_rate"], seed, train, val, dest)


def validate_checkpoint(dest, settings, seed):
    """Refuse incomplete runs or checkpoints not selected by validation RMSE."""
    record = json.loads((dest / "summary.json").read_text())
    if (any(record[k] != settings[k] for k in settings)
            or record["seed"] != seed or record["epochs_completed"] != TRAINING_EPOCHS):
        raise ValueError(f"Checkpoint metadata is not the active 80-epoch protocol: {dest}")
    with (dest / "history.csv").open(newline="") as f:
        h = list(csv.DictReader(f))
    if [int(r["epoch"]) for r in h] != list(range(1, TRAINING_EPOCHS + 1)):
        raise ValueError(f"Expected one training record per epoch: {dest}")
    rmse = np.array([float(r["validation_RMSE_cycles"]) for r in h])
    if not np.isfinite(rmse).all():
        raise ValueError(f"Validation history contains a non-finite error: {dest}")
    idx = int(rmse.argmin())
    if idx + 1 != record["best_epoch"] or not np.isclose(rmse[idx], record["validation"]["RMSE"], atol=1e-6):
        raise ValueError(f"Checkpoint does not match the validation-selected epoch: {dest}")
    return record


def bootstrap(y, ap, bp, draws=5000, seed=1553):
    """Mean paired difference in per-seed RMSE, A minus B."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (draws, len(y)))
    a, b = (np.square(p - y) for p in (ap, bp))
    mean_rmse = lambda v: np.sqrt(v.mean(axis=-1)).mean(axis=0)
    d = mean_rmse(a) - mean_rmse(b)
    dd = mean_rmse(a[:, idx]) - mean_rmse(b[:, idx])
    return dict(delta=float(d), low=float(np.quantile(dd, .025)), high=float(np.quantile(dd, .975)), draws=draws, seed=seed)


def evaluate_all(output):
    # Official test is opened only after every configuration and checkpoint
    # exists; none of it is referenced by development()/fit().
    records = {}
    for model in MODELS:
        root = output / model
        settings = json.loads((root / "frozen.json").read_text())
        if settings != fixed_settings(model):
            raise ValueError(f"Unexpected fixed model settings: {root}")
        for seed in FINAL_SEEDS:
            dest = root / "final" / f"seed_{seed}"
            if not (dest / "best.pt").is_file():
                raise FileNotFoundError(f"Complete all {len(MODELS) * len(FINAL_SEEDS)} final checkpoints before test: {dest}")
            records[model, seed] = validate_checkpoint(dest, settings, seed)
    train, val, lo, hi = development()
    raw = raw_engines("test")
    truth = np.loadtxt(RAW / "RUL_FD001.txt")
    if truth.shape != (100,) or not np.isfinite(truth).all():
        raise ValueError("Invalid official test labels")
    test = [(i, torch.from_numpy(((raw[i] - lo) / (hi - lo)).astype(np.float32)), truth[i - 1]) for i in sorted(raw)]
    write_csv(output / "endpoint_manifest.csv",
              ("split", "engine", "first_endpoint", "last_endpoint", "count", "full_trajectory_length"),
              [("train", i, MIN_CYCLE, len(x), len(x) - MIN_CYCLE + 1, len(x)) for i, x in train]
              + [("val", i, len(x), len(x), 1, len(x) + int(y)) for i, x, y in val]
              + [("test", i, len(x), len(x), 1, "") for i, x, y in test])
    train_lengths = np.concatenate([np.arange(MIN_CYCLE, len(x)+1) for _, x in train])
    lengths = {"train": train_lengths, "val": [len(x) for _, x, _ in val], "test": [len(x) for _, x, _ in test]}
    write_csv(output / "stride5_training_manifest.csv",
              ("engine", "first_endpoint", "last_endpoint", "count"),
              ((i, MIN_CYCLE, (len(x) // 5) * 5, len(x) // 5) for i, x in train))
    write_json(output / "protocol.json", dict(
        torch=torch.__version__, numpy=np.__version__, cap=CAP, sensors=SENSORS,
        minimum=lo.tolist(), maximum=hi.tolist(), split_seed=SPLIT_SEED,
        validation_cutoff_seed=CUTOFF_SEED, final_seeds=FINAL_SEEDS,
        train_endpoints=len(train_lengths), stride5_train_endpoints=sum(len(x)//5 for _, x in train), training_epochs=TRAINING_EPOCHS,
        stopping_rule="fixed epoch count", checkpoint_selection="minimum validation RMSE",
        fixed_configurations={m: fixed_settings(m) for m in MODELS},
        engine_batch_size=ENGINES_PER_BATCH, clip_grad_norm=5.0, cpu_threads=THREADS,
        length_stats={k: dict(count=len(v), min=int(np.min(v)), median=float(np.median(v)), max=int(np.max(v))) for k,v in lengths.items()},
        raw_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(RAW.glob("*FD001.txt"))}))
    pred = {s: {m: [] for m in MODELS} for s in ("val", "test")}
    batches = {s: eval_batch(items) for s, items in (("val", val), ("test", test))}
    rows = []
    for model in MODELS:
        for seed in FINAL_SEEDS:
            dest = output / model / "final" / f"seed_{seed}"
            record = records[model, seed]
            net = Predictor(model, record["width"])
            net.load_state_dict(torch.load(dest / "best.pt", map_location="cpu", weights_only=True))
            for split, items in (("val", val), ("test", test)):
                p = predict(net, batches[split])
                score = scores([r[2] for r in items], p)
                if split == "val" and not np.isclose(score["RMSE"], record["validation"]["RMSE"], atol=1e-4):
                    raise ValueError(f"Validation mismatch on reload: {dest}")
                pred[split][model].append(p)
                save_predictions(dest / f"{split}_predictions.csv", items, p)
                rows.append(dict(model=model, seed=seed, split=split, **score))
    write_csv(output / "per_seed.csv", ("model", "seed", "split", "MAE", "RMSE", "NASA"),
              (r.values() for r in rows))
    aggregates, comparisons = {}, {}
    for split, items in (("val", val), ("test", test)):
        agg = {}
        for model in MODELS:
            rs = [r for r in rows if r["split"] == split and r["model"] == model]
            agg[model] = {metric: dict(mean=float(np.mean([r[metric] for r in rs])),
                                       sd=float(np.std([r[metric] for r in rs], ddof=1))) for metric in ("MAE", "RMSE", "NASA")}
        aggregates[split] = agg
        y = np.array([r[2] for r in items])
        comparisons[split] = {
            f"{a}_minus_{b}": bootstrap(y, np.array(pred[split][a]), np.array(pred[split][b]))
            for a, b in (("gru", "mlp"), ("lstm", "mlp"), ("lstm", "gru"), ("mlp_stride5", "mlp"),
                         *((m, "mlp_one_cycle") for m in MODELS if m != "mlp_one_cycle"))
        }
    write_json(output / "aggregate.json", dict(metrics=aggregates, paired_bootstrap_RMSE=comparisons))
    print(json.dumps(aggregates, indent=2))


def demo(output, model, seed, engine, cycle):
    _, _, lo, hi = development()
    row = raw_engines("train")[engine]
    if not MIN_CYCLE <= cycle <= len(row):
        raise ValueError(f"cycle must be between {MIN_CYCLE} and {len(row)}")
    x = torch.from_numpy(((row[:cycle] - lo) / (hi - lo)).astype(np.float32))
    root = output / model
    settings = json.loads((root / "frozen.json").read_text())
    net = Predictor(model, settings["width"])
    net.load_state_dict(torch.load(root / "final" / f"seed_{seed}" / "best.pt", map_location="cpu", weights_only=True))
    p = predict(net, eval_batch([(engine, x)]))[0]
    first = cycle if model == "mlp_one_cycle" else (cycle - MIN_CYCLE + 1 if model.startswith("mlp") else 1)
    print(f"{model} seed={seed} engine={engine} observed input cycles={first}–{cycle}; predicted RUL={p:.2f}; actual RUL={len(row)-cycle}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUTPUT)
    cmds = p.add_subparsers(dest="action", required=True)
    t = cmds.add_parser("train")
    t.add_argument("model", choices=MODELS)
    t.add_argument("--seed", type=int, choices=FINAL_SEEDS, help="retrain only one of the fixed seeds")
    cmds.add_parser("score")
    d = cmds.add_parser("demo")
    d.add_argument("model", choices=MODELS)
    d.add_argument("--seed", type=int, choices=FINAL_SEEDS, default=42)
    d.add_argument("--engine", type=int, default=7)
    d.add_argument("--cycle", type=int, default=56)
    args = p.parse_args()
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    if args.action == "train":
        train_model(args.model, args.output, (args.seed,) if args.seed is not None else FINAL_SEEDS)
    elif args.action == "score":
        evaluate_all(args.output)
    else:
        demo(args.output, args.model, args.seed, args.engine, args.cycle)


if __name__ == "__main__":
    main()
