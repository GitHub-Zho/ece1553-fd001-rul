"""Verify all inputs against the raw files without opening the official test labels."""
import csv
import json
import numpy as np
from config import PREPARED, SENSORS, WINDOW, CAP
from data import read_engines
from metrics import scores
from windows import load_inputs


def verify():
    metadata = json.loads((PREPARED / "preprocessing.json").read_text())
    assert list(SENSORS) == metadata["sensors"]
    train_ids, val_ids = map(set, (metadata["train_ids"], metadata["validation_ids"]))
    assert not train_ids & val_ids and train_ids | val_ids == set(range(1, 101))
    assert (len(train_ids),len(val_ids)) == (80,20)
    dev, test = read_engines("train"), read_engines("test")
    rows = np.concatenate([dev[i] for i in train_ids])
    lo, hi = rows.min(axis=0), rows.max(axis=0)
    np.testing.assert_array_equal(lo, metadata["minimum"])
    np.testing.assert_array_equal(hi, metadata["maximum"])
    with (PREPARED / "engine_manifest.csv").open() as f:
        manifest = {(r['split'],int(r['engine'])):r for r in csv.DictReader(f)}
    for split, engines in (("train",train_ids),("val",val_ids),("test",set(test))):
        d = load_inputs(split, "lstm")
        np.testing.assert_array_equal(d["x"][:,-1], load_inputs(split, "mlp")["x"])
        np.testing.assert_array_equal(d["x"], load_inputs(split, "gru")["x"])
        assert set(d["keys"][:,0]) == engines
        for i in engines:
            mask = d["keys"][:,0] == i
            ends = d["keys"][mask,1]
            raw = (test if split == "test" else dev)[i]
            scale = ((raw - lo) / (hi-lo)).astype("float32")
            m = manifest[(split,i)]
            assert len(raw) == int(m["trajectory_length"])
            if split == "train":
                np.testing.assert_array_equal(ends, np.arange(WINDOW, len(raw)+1))
            else:
                assert len(ends) == 1
                assert ends[0] == (len(raw) if split == "test" else int(m["last_endpoint"]))
            np.testing.assert_array_equal(d["x"][mask],scale[ends[:,None]-WINDOW + np.arange(WINDOW)])
            if split != "test":
                np.testing.assert_array_equal(d["y_raw"][mask],len(raw)-ends)
                np.testing.assert_array_equal(d["y_cap"][mask],np.minimum(CAP,len(raw)-ends))
        print(split, len(engines), "engines;", len(d["keys"]), "verified windows")
    assert scores([0],[0]) == dict(MAE=0,RMSE=0,NASA=0)
    np.testing.assert_allclose(scores([10],[0])["NASA"], np.expm1(10/13))
    np.testing.assert_allclose(scores([10],[20])["NASA"], np.expm1(1))
    print("Alignment, labels, split, scaling and NASA-score checks passed.")


if __name__ == "__main__":
    verify()
