"""Load the raw NASA FD001 files, clean them, split by engine, scale, and build windowed examples.

CLEANING (there is very little to clean, and we say exactly what is and is not done)
  * Raw file: 26 numbers per row = engine id, cycle, 3 operating settings, 21 sensors.
  * Checked (and an error is raised otherwise): 26 columns, all values finite, engine ids 1..100, and every
    engine's cycles run 1, 2, 3 ... with no gaps. FD001 is simulated, so there are no missing values.
  * Kept: 14 sensors (see settings.SENSORS). Dropped: 3 operating settings and 7 sensors with no information
    (sensors 1, 5, 10, 16, 18, 19 are exactly constant; sensor 6 takes two values, 0.01 apart).
  * Not done: no outlier removal, no smoothing, no clipping after scaling.
  * Min-max scaling to 0..1 per sensor, with min and max taken from the 80 TRAINING engines only, then applied
    unchanged to validation and test. Validation/test values can fall slightly outside 0..1; that is correct.
  * Split: whole engines, never rows. Same permutation (seed 42) as the repo, so the same 80 / 20 engines.
"""
import csv
from functools import lru_cache

import numpy as np

from .settings import CAP, DATA, FIRST_ENDPOINT, N_SENSORS, SENSORS, SPLIT_SEED


def load_engines(split):
    rows = np.loadtxt(DATA / f"{split}_FD001.txt")
    if rows.shape[1] != 26 or not np.isfinite(rows).all():
        raise ValueError("Unexpected raw file")
    if not np.array_equal(np.unique(rows[:, 0]), np.arange(1, 101)):
        raise ValueError("Expected engine ids 1..100")
    out = {}
    for e in range(1, 101):
        r = rows[rows[:, 0] == e]
        if not np.array_equal(r[:, 1], np.arange(1, len(r) + 1)):
            raise ValueError(f"Engine {e} has missing or disordered cycles")
        out[e] = r[:, [4 + s for s in SENSORS]]  # column 5 is sensor 1, so sensor s is column 4 + s (0-based)
    return out


def split_ids():
    ids = np.random.default_rng(SPLIT_SEED).permutation(np.arange(1, 101))
    return sorted(int(i) for i in ids[:80]), sorted(int(i) for i in ids[80:])


def windows_ending_at(a, W, first, last):
    """Flattened windows of W consecutive rows of `a` (oldest row first) ending at cycles first..last (1-based, inclusive)."""
    view = np.lib.stride_tricks.sliding_window_view(a, (W, a.shape[1]))[:, 0]  # [T-W+1, W, 14]; entry i ends at cycle i+W
    return view[first - W:last - W + 1].reshape(last - first + 1, W * a.shape[1])


@lru_cache(maxsize=None)
def build(W):
    """Everything one window experiment needs. Returns a dict of numpy arrays."""
    dev, test = load_engines("train"), load_engines("test")
    train_ids, val_ids = split_ids()
    train_rows = np.concatenate([dev[i] for i in train_ids])
    lo, hi = train_rows.min(axis=0), train_rows.max(axis=0)
    if not np.all(hi > lo):
        raise ValueError("A kept sensor has no training variation")
    scale = lambda a: ((a - lo) / (hi - lo)).astype(np.float32)

    def dense(ids):
        xs, yr, keys = [], [], []
        for e in ids:
            a, T = scale(dev[e]), len(dev[e])
            xs.append(windows_ending_at(a, W, FIRST_ENDPOINT, T))
            yr.append(T - np.arange(FIRST_ENDPOINT, T + 1))
            keys += [(e, t) for t in range(FIRST_ENDPOINT, T + 1)]
        return np.concatenate(xs), np.concatenate(yr).astype(np.float32), np.array(keys)

    xtr, ytr_raw, ktr = dense(train_ids)
    xdv, ydv_raw, kdv = dense(val_ids)

    with (DATA / "validation_manifest.csv").open(newline="") as f:
        manifest = {int(r["engine"]): (int(r["cutoff_cycle"]), int(r["trajectory_length"])) for r in csv.DictReader(f)}
    if sorted(manifest) != val_ids:
        raise ValueError("Validation manifest does not match the engine split")
    xf, yf, kf = [], [], []
    for e in val_ids:
        c, T = manifest[e]
        if T != len(dev[e]) or c < FIRST_ENDPOINT:
            raise ValueError("Bad validation cutoff")
        xf.append(windows_ending_at(scale(dev[e]), W, c, c)); yf.append(T - c); kf.append((e, c))

    rul = np.loadtxt(DATA / "RUL_FD001.txt")
    xt, yt, kt = [], [], []
    for e in range(1, 101):
        L = len(test[e])
        if L < FIRST_ENDPOINT:
            raise ValueError("Test engine shorter than the largest window")
        xt.append(windows_ending_at(scale(test[e]), W, L, L)); yt.append(rul[e - 1]); kt.append((e, L))

    return dict(
        W=W, n_inputs=W * N_SENSORS, lo=lo, hi=hi, train_ids=train_ids, val_ids=val_ids,
        x_train=xtr, y_train_raw=ytr_raw, y_train=np.minimum(ytr_raw, CAP) / CAP, keys_train=ktr,
        x_dense=xdv, y_dense_raw=ydv_raw, y_dense_cap=np.minimum(ydv_raw, CAP), keys_dense=kdv,
        x_fixed=np.concatenate(xf), y_fixed=np.array(yf, dtype=np.float64), keys_fixed=np.array(kf),
        x_test=np.concatenate(xt), y_test=np.array(yt, dtype=np.float64), keys_test=np.array(kt))
