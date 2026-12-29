import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from evallab.evaluate import build_report_from_dataframe, write_report_json


class EvaluateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.df = pd.DataFrame(
            {
                "y_true": [0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1],
                "y_proba": [0.1, 0.2, 0.8, 0.9, 0.4, 0.7, 0.3, 0.6, 0.15, 0.85, 0.45, 0.95],
                "seed": [42] * 6 + [43] * 6,
                "subgroup": ["a", "b"] * 6,
            }
        )

    def test_payload_has_phase1_sections(self) -> None:
        payload = build_report_from_dataframe(
            self.df,
            subgroup_col="subgroup",
            seed_col="seed",
            metadata={"title": "Test"},
        )
        self.assertEqual(payload["schema_version"], "0.1")
        self.assertEqual(payload["metadata"]["title"], "Test")
        self.assertEqual(payload["metadata"]["primary_seed"], "42")
        self.assertIn("metrics", payload)
        self.assertIn("calibration", payload)
        self.assertIsNotNone(payload["seed_stability"])
        self.assertEqual(payload["seed_stability"]["n_seeds"], 2)
        self.assertEqual(len(payload["subgroups"]), 2)
        self.assertIsInstance(payload["warnings"], list)

    def test_json_output_is_strict(self) -> None:
        payload = build_report_from_dataframe(self.df, seed_col="seed", subgroup_col="subgroup")
        with tempfile.TemporaryDirectory() as tmp:
            path = write_report_json(payload, Path(tmp) / "report.json")
            loaded = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["schema_version"], "0.1")
        self.assertIn("seed_stability", loaded)

    def test_missing_column_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_report_from_dataframe(self.df, target_col="not_a_column")


if __name__ == "__main__":
    unittest.main()
