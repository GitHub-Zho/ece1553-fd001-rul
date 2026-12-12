import numpy as np
from config import WINDOW


def build_windows(values):
    """Input is one engine in chronological order. Output is [endpoint, time, sensor]."""
    if len(values) < WINDOW:
        raise ValueError("Insufficient history for a full window")
    return np.lib.stride_tricks.sliding_window_view(values, WINDOW, axis=0).swapaxes(1, 2)


def load_inputs(split, model):
    from config import PREPARED
    if model not in ("mlp", "gru", "lstm") or split not in ("train", "val", "test"):
        raise ValueError("Unknown model or split")
    with np.load(PREPARED / f"{split}.npz") as pack:
        data = dict(pack)
    if model == "mlp":
        data["x"] = data["x"][:, -1, :].copy()
    return data
