"""Metrics, error bands and bootstrap intervals shared by every window."""
import numpy as np

from .metrics import scores  # MAE, RMSE, NASA score; unchanged copy of the repo's metrics.py
from .settings import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED

# Test engines grouped by how close to failure they are (true remaining life).
BANDS = (("<=30", 0, 30), ("31-80", 31, 80), ("81-125", 81, 125), (">125", 126, 10**6))


def band_rmse(y, pred):
    out = {}
    for name, lo, hi in BANDS:
        m = (y >= lo) & (y <= hi)
        out[name] = (int(m.sum()), float(np.sqrt(np.mean((pred[m] - y[m]) ** 2))) if m.any() else float("nan"))
    return out


def paired_bootstrap(y, preds_a, preds_b, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Mean over seeds of RMSE(A) minus RMSE(B), with a 95% interval from resampling the 100 TEST ENGINES.
    preds_* have shape [n_seeds, n_engines]. The same engine draws are used for A and B (paired).
    The interval reflects which engines were drawn, not variation from retraining."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (draws, len(y)))
    a, b = (np.square(p - y) for p in (np.asarray(preds_a), np.asarray(preds_b)))
    rm = lambda v: np.sqrt(v.mean(axis=-1)).mean(axis=0)
    point = rm(a) - rm(b)
    boot = rm(a[:, idx]) - rm(b[:, idx])
    return float(point), float(np.quantile(boot, .025)), float(np.quantile(boot, .975))
