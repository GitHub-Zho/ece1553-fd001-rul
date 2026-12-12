import csv
import hashlib
import json
import numpy as np
from config import RAW, PREPARED, WINDOW, CAP, SENSORS, SPLIT_SEED, CUTOFF_SEED
from windows import build_windows


def read_engines(split):
    rows = np.loadtxt(RAW / f"{split}_FD001.txt")
    assert rows.shape[1] == 26 and np.isfinite(rows).all()
    assert np.array_equal(np.unique(rows[:, 0]), np.arange(1, 101))
    engines = {}
    for engine in range(1, 101):
        trajectory = rows[rows[:, 0] == engine]
        assert np.array_equal(trajectory[:, 1], np.arange(1, len(trajectory) + 1))
        engines[engine] = trajectory[:, [4 + sensor for sensor in SENSORS]]
    return engines


def prepare():
    PREPARED.mkdir(exist_ok=True)
    dev, test = read_engines("train"), read_engines("test")
    ids = np.random.default_rng(SPLIT_SEED).permutation(np.arange(1, 101))
    train_ids, val_ids = sorted(map(int, ids[:80])), sorted(map(int, ids[80:]))
    rows = np.concatenate([dev[i] for i in train_ids])
    lo, hi = rows.min(axis=0), rows.max(axis=0)
    assert np.all(hi > lo)
    rng = np.random.default_rng(CUTOFF_SEED)
    audit = []
    counts = {}
    for split, engine_ids, source in (("train", train_ids, dev), ("val", val_ids, dev), ("test", sorted(test), test)):
        xs, keys, labels = [], [], []
        for i in engine_ids:
            length = len(source[i])
            scaled = ((source[i] - lo) / (hi - lo)).astype("float32")
            windows = build_windows(scaled)
            if split == "train":
                ends = np.arange(WINDOW, length + 1)
            elif split == "val":
                ends = np.array([rng.integers(WINDOW, length)])
            else:
                ends = np.array([length])
            selected = windows[ends - WINDOW]
            assert np.array_equal(selected[:, -1, :], scaled[ends - 1])
            xs.append(selected)
            keys.extend((i, int(end)) for end in ends)
            if split != "test":
                labels.extend(length - ends)
            audit.append((split, i, length, int(ends[0]), int(ends[-1]), len(ends)))
        data = dict(x=np.concatenate(xs), keys=np.asarray(keys, dtype="int32"))
        if split != "test":
            data["y_raw"] = np.asarray(labels, dtype="float32")
            data["y_cap"] = np.minimum(data["y_raw"], CAP)
        counts[split] = len(keys)
        np.savez_compressed(PREPARED / f"{split}.npz", **data)
    with (PREPARED / "engine_manifest.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split","engine","trajectory_length","first_endpoint","last_endpoint","num_examples"])
        writer.writerows(audit)
    metadata = dict(sensors=SENSORS, minimum=lo.tolist(), maximum=hi.tolist(), counts=counts,
                    train_ids=train_ids, validation_ids=val_ids,
                    source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in RAW.glob("*FD001.txt")})
    (PREPARED / "preprocessing.json").write_text(json.dumps(metadata, indent=2))
    print(counts)


if __name__ == "__main__":
    prepare()
