import unittest

import pandas as pd

from evallab.leakage import detect_overlap, leakage_checks


class LeakageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.train = pd.DataFrame(
            {
                "a": [1, 2, 3, 4],
                "b": [10, 20, 30, 40],
                "constant": [5, 5, 5, 5],
                "target": [0, 1, 0, 1],
            }
        )
        self.test = pd.DataFrame(
            {
                "a": [3, 4, 5],
                "b": [30, 40, 50],
                "constant": [5, 5, 5],
                "target": [0, 1, 0],
            }
        )

    def test_overlap_detected(self) -> None:
        report = detect_overlap(self.train, self.test, columns=["a", "b"])
        self.assertEqual(report["overlap_count"], 2)
        self.assertEqual(report["overlap_rate"], 2 / 3)

    def test_leakage_warnings(self) -> None:
        report = leakage_checks(self.train, self.test, target_col="target")
        self.assertTrue(any("Train/test overlap" in w for w in report["warnings"]))
        self.assertIn("constant", report["constant_features"])

    def test_target_in_features_warns(self) -> None:
        report = leakage_checks(self.train, self.test, target_col="target", feature_cols=["target", "a"])
        self.assertTrue(any("Target column" in w for w in report["warnings"]))


if __name__ == "__main__":
    unittest.main()
