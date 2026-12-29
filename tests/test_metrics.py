import unittest

import numpy as np

from evallab.metrics import (
    bootstrap_ci,
    brier_score,
    calibration_bins,
    compute_binary_metrics,
    expected_calibration_error,
)


class MetricsTests(unittest.TestCase):
    def test_perfect_predictions(self) -> None:
        y = np.array([0, 0, 1, 1])
        p = np.array([0.01, 0.02, 0.98, 0.99])
        m = compute_binary_metrics(y, p)
        self.assertAlmostEqual(m["accuracy"], 1.0)
        self.assertAlmostEqual(m["f1"], 1.0)
        self.assertAlmostEqual(m["brier"], float(np.mean((p - y) ** 2)))
        self.assertEqual(m["confusion_matrix"], {"tn": 2, "fp": 0, "fn": 0, "tp": 2})

    def test_ece_simple(self) -> None:
        y = np.array([0, 0, 1, 1])
        p = np.array([0.2, 0.2, 0.8, 0.8])
        ece = expected_calibration_error(y, p, n_bins=5)
        # Two non-empty bins: 0.2 bin has mean 0.2, observed 0.0; 0.8 bin has mean 0.8, observed 1.0.
        self.assertAlmostEqual(ece, 0.2)

    def test_calibration_bins_counts(self) -> None:
        y = np.array([0, 1, 0, 1])
        p = np.array([0.05, 0.15, 0.55, 0.95])
        bins = calibration_bins(y, p, n_bins=5)
        self.assertEqual(sum(b.count for b in bins), 4)
        self.assertEqual([b.count for b in bins], [2, 0, 1, 0, 1])

    def test_bootstrap_ci_is_ordered(self) -> None:
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, size=80)
        p = np.clip(0.2 + 0.6 * y + rng.normal(0, 0.1, size=80), 0, 1)
        ci = bootstrap_ci(y, p, brier_score, n_boot=60, seed=1)
        self.assertLessEqual(ci["low"], ci["high"])


if __name__ == "__main__":
    unittest.main()
