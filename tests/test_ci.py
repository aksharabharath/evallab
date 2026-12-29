import unittest

from evallab.ci import compare_reports, format_markdown


def _report(**overrides):
    metrics = {
        "accuracy": 0.80,
        "f1": 0.60,
        "roc_auc": 0.85,
        "average_precision": 0.65,
        "brier": 0.15,
        "ece": 0.05,
    }
    metrics.update(overrides.pop("metrics", {}))
    payload = {
        "schema_version": "0.4",
        "metrics": metrics,
        "subgroups": [{"subgroup": "a", "accuracy": 0.80, "n": 100}],
        "leakage": {"warnings": []},
    }
    payload.update(overrides)
    return payload


class CITests(unittest.TestCase):
    def test_identical_reports_pass(self) -> None:
        result = compare_reports(_report(), _report())
        self.assertTrue(result["passed"])
        self.assertEqual(result["summary"]["n_failed"], 0)

    def test_accuracy_drop_fails(self) -> None:
        candidate = _report(metrics={"accuracy": 0.75})
        result = compare_reports(_report(), candidate)
        self.assertFalse(result["passed"])
        self.assertTrue(any(c["name"] == "accuracy_drop" and not c["passed"] for c in result["checks"]))

    def test_calibration_drift_fails(self) -> None:
        candidate = _report(metrics={"ece": 0.10})
        result = compare_reports(_report(), candidate)
        self.assertFalse(result["passed"])
        self.assertTrue(any(c["name"] == "ece_increase" and not c["passed"] for c in result["checks"]))

    def test_leakage_warnings_fail_by_default(self) -> None:
        candidate = _report(leakage={"warnings": ["Train/test overlap detected"]})
        result = compare_reports(_report(), candidate)
        self.assertFalse(result["passed"])
        allowed = compare_reports(_report(), candidate, allow_leakage_warnings=True)
        self.assertTrue(allowed["passed"])

    def test_markdown_contains_status_and_table(self) -> None:
        result = compare_reports(_report(), _report())
        md = format_markdown(result, "baseline.json", "candidate.json")
        self.assertIn("PASS", md)
        self.assertIn("accuracy_drop", md)


if __name__ == "__main__":
    unittest.main()
