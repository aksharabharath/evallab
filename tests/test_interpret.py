import unittest

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

from evallab.interpret import feature_ablation_report, permutation_importance_report, shap_summary


class InterpretTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        X, y = make_classification(
            n_samples=120,
            n_features=4,
            n_informative=3,
            n_redundant=0,
            random_state=7,
        )
        cls.X = pd.DataFrame(X, columns=["f0", "f1", "f2", "f3"])
        cls.y = y
        cls.model = RandomForestClassifier(n_estimators=30, max_depth=4, random_state=7).fit(cls.X, cls.y)

    def test_permutation_importance(self) -> None:
        report = permutation_importance_report(self.model, self.X, self.y, n_repeats=2, seed=7)
        self.assertEqual(len(report["features"]), 4)
        self.assertEqual({r["feature"] for r in report["features"]}, {"f0", "f1", "f2", "f3"})

    def test_feature_ablation(self) -> None:
        report = feature_ablation_report(
            lambda: RandomForestClassifier(n_estimators=20, max_depth=3, random_state=7),
            self.X,
            self.y,
            cv=2,
            seed=7,
        )
        self.assertEqual(len(report["features"]), 4)
        self.assertIn("score_drop", report["features"][0])

    def test_shap_graceful(self) -> None:
        result = shap_summary(self.model, self.X, max_samples=20, seed=7)
        self.assertIn("available", result)
        if result["available"]:
            self.assertEqual(len(result["features"]), 4)


if __name__ == "__main__":
    unittest.main()
