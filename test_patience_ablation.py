"""Tests for the no-patience run and audit."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from experiment import fit
from patience_ablation import MAX_EPOCHS, compare_history


class PatienceAblationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_no_patience_trains_all_epochs_and_saves_last(self):
        train = [(1, torch.linspace(0, 1, 140).reshape(10, 14))]
        val = [(2, torch.zeros(5, 14), 8)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Force ties: validation has a single best epoch regardless of changing weights.
            with patch("experiment.scores", return_value={"RMSE": 9.0}):
                old = fit("gru", 2, .003, 42, train, val, root / "old", 4, patience=1)
                new = fit("gru", 2, .003, 42, train, val, root / "new", 4, patience=None, save_last=True)
            self.assertEqual((old["best_epoch"], old["stop_epoch"]), (1, 2))
            self.assertEqual((new["best_epoch"], new["stop_epoch"]), (1, 4))
            self.assertIsNone(new["patience"])
            self.assertFalse((root / "old" / "last.pt").exists())
            best = torch.load(root / "new" / "best.pt", weights_only=True)
            last = torch.load(root / "new" / "last.pt", weights_only=True)
            self.assertTrue(any(not torch.equal(best[k], last[k]) for k in best))
            read_rows = lambda p: (p / "history.csv").read_text().splitlines()
            self.assertEqual(read_rows(root / "new")[:3], read_rows(root / "old"))

    def test_audit_rejects_changed_prefix_or_short_run(self):
        with tempfile.TemporaryDirectory() as d:
            p, q = [Path(d) / f"{x}.csv" for x in ("p", "q")]
            def write(file, n, second=2):
                with file.open("w") as fp:
                    w = csv.writer(fp)
                    w.writerow(("epoch", "train_capped_MSE_cycles_squared", "validation_RMSE_cycles"))
                    for e in range(1, n + 1):
                        w.writerow((e, second if e == 2 else e, e))
            write(p, 10)
            write(q, MAX_EPOCHS)
            self.assertEqual(compare_history(p, q), 10)
            write(q, MAX_EPOCHS-1)
            with self.assertRaises(ValueError):
                compare_history(p, q)
            write(q, MAX_EPOCHS, second=10)
            with self.assertRaises(AssertionError):
                compare_history(p, q)


if __name__ == "__main__":
    unittest.main()
