"""Invariants for the active FD001 experiment."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiment import (Predictor, bootstrap, development, eval_batch, fit,
                        fixed_settings, predict, training_batch, validate_checkpoint)


class InputProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_recurrent_prefix_equivalence_with_right_padding(self):
        torch.manual_seed(44)
        for kind in ("gru", "lstm"):
            with self.subTest(kind=kind):
                net = Predictor(kind, 8)
                shorter, longer = torch.randn(7, 14), torch.randn(15, 14)
                a = predict(net, eval_batch([(1, shorter), (2, longer)]))
                b = predict(net, eval_batch([(1, shorter)]))
                np.testing.assert_allclose(a[0], b[0], atol=1e-4)
                with torch.no_grad():
                    np.testing.assert_allclose(net(longer[None, :])[0, :7].numpy(),
                                               net(longer[None, :7])[0].numpy(), atol=1e-6)

    def test_mlp_uses_exact_five_cycle_window_in_chronological_order(self):
        torch.manual_seed(42)
        net = Predictor("mlp", 32)
        x = torch.randn(1, 12, 14)
        with torch.no_grad():
            exact = net.net(x[:, 2:7].reshape(1, 70)).item()
            self.assertAlmostEqual(net(x)[0, 6].item(), exact, places=6)
            x[:, :2] += 100
            x[:, 7:] -= 200
            self.assertAlmostEqual(net(x)[0, 6].item(), exact, places=6)

    def test_one_cycle_mlp_uses_only_current_row_and_same_endpoints(self):
        torch.manual_seed(44)
        net = Predictor("mlp_one_cycle", 32)
        x = torch.randn(1, 12, 14)
        with torch.no_grad():
            expected = net.net(x[:, 6]).item()
            self.assertAlmostEqual(net(x)[0, 6].item(), expected, places=6)
            x[:, :6] += 200
            x[:, 7:] -= 200
            self.assertAlmostEqual(net(x)[0, 6].item(), expected, places=6)
        batch, _, mask = training_batch([(1, x[0])])
        self.assertEqual(net(batch).shape, mask.shape)
        self.assertEqual(mask.nonzero()[:, 1].add(1).tolist(), list(range(5, 13)))

    def test_training_mask_and_targets(self):
        _, y, eligible = training_batch([(1, torch.zeros(140, 14)), (2, torch.zeros(6, 14))])
        self.assertEqual(eligible[0].sum().item(), 136)
        self.assertEqual(eligible[1].nonzero().flatten().tolist(), [4, 5])
        self.assertEqual(y[0, 4].item(), 1.0)  # training target 135 -> 125
        self.assertEqual(y[0, 139].item(), 0.0)

    def test_stride5_changes_training_sample_membership_not_inference(self):
        trajectories = [(1, torch.randn(17, 14)), (2, torch.randn(11, 14))]
        _, _, eligible = training_batch(trajectories, stride=5)
        self.assertEqual([torch.where(row)[0].add(1).tolist() for row in eligible],
                         [[5, 10, 15], [5, 10]])
        net = Predictor("mlp_stride5", 16)
        # Non-multiple cutoffs remain valid at inference (17 and 11).
        self.assertEqual(predict(net, eval_batch(trajectories)).shape, (2,))

    def test_fd001_counts_and_validation_alignment(self):
        train, val, lo, hi = development()
        self.assertEqual((len(train), len(val)), (80, 20))
        self.assertTrue({i for i, _ in train}.isdisjoint({i for i, _, _ in val}))
        self.assertEqual(sum(len(x) - 4 for _, x in train), 16207)
        self.assertEqual(sum(len(x) // 5 for _, x in train), 3273)
        self.assertEqual([(len(x), y) for i, x, y in val if i == 7], [(56, 203)])
        self.assertTrue((hi > lo).all())

    def test_active_protocol_trains_through_80_and_keeps_best_epoch(self):
        train = [(1, torch.linspace(0, 1, 140).reshape(10, 14))]
        val = [(2, torch.zeros(5, 14), 8)]
        config = fixed_settings("mlp")
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "run"
            # Tied validation errors retain epoch 1 but must not end training.
            with patch("experiment.scores", return_value={"RMSE": 9.0}):
                result = fit("mlp", config["width"], config["learning_rate"], 42, train, val, dest)
            self.assertEqual((result["best_epoch"], result["epochs_completed"]), (1, 80))
            with (dest / "history.csv").open(newline="") as f:
                history = list(csv.DictReader(f))
            self.assertEqual([int(r["epoch"]) for r in history], list(range(1, 81)))
            self.assertLess(float(history[-1]["train_capped_MSE_cycles_squared"]),
                            float(history[0]["train_capped_MSE_cycles_squared"]))
            self.assertEqual(validate_checkpoint(dest, config, 42)["best_epoch"], 1)
            self.assertFalse((dest / "last.pt").exists())
            (dest / "history.csv").write_text("".join((dest / "history.csv").read_text().splitlines(keepends=True)[:-1]))
            with self.assertRaises(ValueError):
                validate_checkpoint(dest, config, 42)

    def test_paired_bootstrap_orientation(self):
        y = np.array([12., 13., 14.])
        a = np.array([y + 1, y + 1])
        b = np.array([y + 3, y + 3])
        exact = bootstrap(y, a, b)
        self.assertEqual([exact[k] for k in ("delta","low","high")], [-2, -2, -2])


if __name__ == "__main__":
    unittest.main()
