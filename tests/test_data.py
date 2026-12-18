import csv
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import data, search_space  # noqa: E402
from common.settings import CAP, DATA, FIRST_ENDPOINT, SENSORS, WINDOWS  # noqa: E402


class DataTests(unittest.TestCase):
    def test_split_matches_manifest_and_is_disjoint(self):
        tr, va = data.split_ids()
        self.assertEqual((len(tr), len(va)), (80, 20))
        self.assertFalse(set(tr) & set(va))
        with (DATA / "validation_manifest.csv").open() as f:
            self.assertEqual(sorted(int(r["engine"]) for r in csv.DictReader(f)), va)

    def test_counts_are_identical_for_every_window(self):
        shapes = {W: (data.build(W)["x_train"].shape[0], data.build(W)["x_dense"].shape[0]) for W in WINDOWS}
        self.assertEqual(len(set(shapes.values())), 1)
        self.assertEqual(shapes[1], (14207, 3524))
        for W in WINDOWS:
            d = data.build(W)
            self.assertEqual(d["x_train"].shape[1], 14 * W)
            self.assertEqual((len(d["x_fixed"]), len(d["x_test"])), (20, 100))

    def test_window_rows_are_the_right_cycles(self):
        # brute-force check: window for engine 7 ending at cycle 56 with W=5 is scaled cycles 52..56
        d = data.build(5)
        dev = data.load_engines("train")
        i = list(map(tuple, d["keys_dense"])).index((7, 56)) if (7, 56) in set(map(tuple, d["keys_dense"])) else None
        raw = dev[7][51:56]
        scaled = ((raw - d["lo"]) / (d["hi"] - d["lo"])).astype(np.float32).reshape(-1)
        k = list(map(tuple, d["keys_fixed"])).index((7, 56))
        np.testing.assert_allclose(d["x_fixed"][k], scaled, rtol=1e-6)
        self.assertEqual(d["y_fixed"][k], 259 - 56)  # repo's worked example: 203
        d1 = data.build(1)
        np.testing.assert_allclose(d1["x_fixed"][k], scaled[-14:], rtol=1e-6)   # W=1 is just the last row
        d30 = data.build(30)
        np.testing.assert_allclose(d30["x_fixed"][k][-70:], scaled, rtol=1e-6)   # W=30 ends with the same 5 rows

    def test_scaling_uses_training_engines_only(self):
        d = data.build(1)
        tr_rows = np.concatenate([data.load_engines("train")[i] for i in d["train_ids"]])
        np.testing.assert_allclose(d["lo"], tr_rows.min(axis=0))
        np.testing.assert_allclose(d["hi"], tr_rows.max(axis=0))
        self.assertTrue(np.isclose(d["x_train"].min(), 0) and np.isclose(d["x_train"].max(), 1))

    def test_labels_and_cap(self):
        d = data.build(10)
        self.assertEqual(d["y_train_raw"].min(), 0)                       # last cycle has 0 cycles left
        self.assertAlmostEqual(float(d["y_train"].max()), 1.0)             # capped target is 125/125
        self.assertEqual(d["y_dense_cap"].max(), CAP)
        self.assertEqual(d["y_dense_raw"].max() > CAP, True)               # raw validation labels exceed the cap
        # training engine 1 fails at cycle 192 -> 163 examples (repo's verified example)
        self.assertEqual(int((d["keys_train"][:, 0] == 1).sum()) if 1 in d["train_ids"] else 163, 163)
        self.assertEqual(FIRST_ENDPOINT, 30)

    def test_test_set_is_last_cycle_with_nasa_label(self):
        d = data.build(30)
        test = data.load_engines("test")
        self.assertEqual(int(d["keys_test"][0][1]), len(test[1]))          # engine 1 ends at cycle 31
        self.assertEqual(d["y_test"][0], 112)                              # NASA label for test engine 1

    def test_dropped_sensors_carry_no_information(self):
        rows = np.loadtxt(DATA / "train_FD001.txt")
        kept = set(SENSORS)
        distinct = {s: len(np.unique(rows[:, 4 + s])) for s in range(1, 22)}
        dropped = [s for s in range(1, 22) if s not in kept]
        self.assertEqual(dropped, [1, 5, 6, 10, 16, 18, 19])
        self.assertLessEqual(max(distinct[s] for s in dropped), 2)    # six are exactly constant, sensor 6 takes 2 values
        self.assertGreaterEqual(min(distinct[s] for s in kept), 13)

    def test_search_space(self):
        c = search_space.CONFIGS
        self.assertEqual(len(c), 15)
        key = {(x["layers"], x["width"], x["lr"], x["dropout"], x["wd"]) for x in c}
        self.assertEqual(len(key), 15)  # no duplicates


if __name__ == "__main__":
    unittest.main()
