"""Unit tests for leakage-free chronological splitting and binary metrics."""

import unittest

from src.chronological_pipeline import (
    compute_binary_metrics,
    make_chronological_windows,
)


class TestChronologicalPipeline(unittest.TestCase):
    def test_chronological_windows_are_strictly_ordered(self) -> None:
        timestamps = [50, 10, 40, 20, 60, 30]
        windows = make_chronological_windows(timestamps, n_windows=3)
        self.assertEqual(len(windows), 3)
        self.assertEqual([timestamps[i] for i in windows[0]], [10, 20])
        self.assertEqual([timestamps[i] for i in windows[1]], [30, 40])
        self.assertEqual([timestamps[i] for i in windows[2]], [50, 60])

    def test_compute_binary_metrics_imbalanced(self) -> None:
        y_true = [1, 0, 0, 0, 1, 0]
        y_prob = [0.9, 0.2, 0.6, 0.1, 0.8, 0.3]
        m = compute_binary_metrics(y_true, y_prob, threshold=0.5)
        self.assertEqual((m.tp, m.fp, m.tn, m.fn), (2, 1, 3, 0))
        self.assertAlmostEqual(m.recall, 1.0)
        self.assertAlmostEqual(m.precision, 2.0 / 3.0)
        self.assertAlmostEqual(m.fpr, 0.25)
        self.assertGreater(m.mcc, 0.6)


if __name__ == "__main__":
    unittest.main()
