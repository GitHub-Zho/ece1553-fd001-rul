import numpy as np


def scores(truth, prediction):
    y, p = (np.asarray(a, dtype="float64") for a in (truth, prediction))
    if y.ndim != 1 or y.shape != p.shape or not len(y) or not np.isfinite([y, p]).all():
        raise ValueError("Expected aligned finite one-dimensional arrays")
    d = p - y
    penalties = np.expm1(np.where(d < 0, -d / 13, d / 10))
    return dict(MAE=float(np.abs(d).mean()), RMSE=float(np.sqrt(np.mean(d*d))), NASA=float(penalties.sum()))
