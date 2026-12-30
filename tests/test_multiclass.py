import unittest

import numpy as np
import pandas as pd

from evallab.evaluate import build_report_from_dataframe
from evallab.multiclass import compute_multiclass_metrics, top_label_calibration
from evallab.report import render_report_from_payload
from evallab.web import html_for_report


class MulticlassTests(unittest.TestCase):
    def setUp(self) -> None:
        self.y = np.array([0, 1, 2, 0, 1, 2])
        self.proba = np.array(
            [
                [0.8, 0.1, 0.1],
                [0.1, 0.8, 0.1],
                [0.1, 0.1, 0.8],
                [0.7, 0.2, 0.1],
                [0.2, 0.7, 0.1],
                [0.1, 0.2, 0.7],
            ]
        )

    def test_metrics(self) -> None:
        metrics = compute_multiclass_metrics(self.y, self.proba)
        self.assertEqual(metrics["n_classes"], 3)
        self.assertAlmostEqual(metrics["accuracy"], 1.0)
        self.assertAlmostEqual(metrics["macro_f1"], 1.0)
        self.assertIn("top_label_brier", metrics)
        self.assertIn("top_label_ece", metrics)
        self.assertEqual(metrics["top_label_brier"], metrics["brier"])
        self.assertEqual(len(metrics["per_class"]), 3)
        self.assertEqual(metrics["confusion_matrix"]["matrix"], [[2, 0, 0], [0, 2, 0], [0, 0, 2]])

    def test_calibration(self) -> None:
        bins = top_label_calibration(self.y, self.proba, n_bins=5)
        self.assertEqual(sum(b["count"] for b in bins), len(self.y))

    def test_report_payload_and_html(self) -> None:
        df = pd.DataFrame(self.proba, columns=["p0", "p1", "p2"])
        df["y_true"] = self.y
        payload = build_report_from_dataframe(
            df,
            target_col="y_true",
            task="multiclass",
            proba_cols=["p0", "p1", "p2"],
            metadata={"title": "Multi"},
        )
        self.assertEqual(payload["task"], "multiclass")
        self.assertEqual(len(payload["per_class"]), 3)
        html = render_report_from_payload(payload)
        self.assertIn("Per-class metrics", html)
        self.assertIn("Multi", html)
        self.assertIn("Per-class metrics", html_for_report(payload))


if __name__ == "__main__":
    unittest.main()
