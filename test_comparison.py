"""Regression checks for paired comparisons without using official test labels."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import compare_team
from config import FINAL_SEEDS
from evaluate import write_predictions
from windows import load_inputs


class ComparisonTests(unittest.TestCase):
    def test_matched_differences(self):
        val = load_inputs("val", "mlp")
        with TemporaryDirectory() as tmp, patch.object(compare_team, "RESULTS", Path(tmp)):
            for model, offset in (("mlp", 3), ("gru", 2), ("final", 4)):
                for seed in FINAL_SEEDS:
                    folder = Path(tmp) / model / f"seed_{seed}"
                    folder.mkdir(parents=True)
                    write_predictions(folder / "val_predictions.csv", val["keys"][::-1],
                                      val["y_raw"][::-1] + offset)
                    (folder / "summary.json").write_text('{"params": 10, "seconds": 6, "epochs": 3}')
            compare_team.compare("val")
            with (Path(tmp) / "comparison_val_paired.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([row["model"] for row in rows], ["GRU", "LSTM"])
            for row, expected in zip(rows, [-1, 1]):
                for key in ("delta_RMSE", "lower_95", "upper_95"):
                    self.assertAlmostEqual(float(row[key]), expected)
            with (Path(tmp) / "comparison_val_summary.csv").open() as f:
                self.assertTrue(all(float(r["seconds_per_epoch_mean"]) == 2 for r in csv.DictReader(f)))
            self.assertTrue((Path(tmp) / "comparison_val.png").is_file())

    def test_incomplete_submissions_block_label_access(self):
        with TemporaryDirectory() as tmp, patch.object(compare_team, "RESULTS", Path(tmp)):
            with patch.object(compare_team, "reference_data") as read_labels:
                with self.assertRaises(SystemExit):
                    compare_team.compare("test")
                read_labels.assert_not_called()


if __name__ == "__main__":
    unittest.main()
