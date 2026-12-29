"""Phase 2 example: interpretability + leakage checks on the exoplanet data."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import joblib
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))

from evallab.interpret import (  # noqa: E402
    feature_ablation_report,
    permutation_importance_report,
    shap_summary,
)
from evallab.leakage import leakage_checks  # noqa: E402
from evallab.evaluate import write_report_json  # noqa: E402

BASE_URL = (
    "https://raw.githubusercontent.com/aksharabharath/"
    "exoplanet-classification-ml/HEAD/data/processed/"
)
FEATURES = ["st_teff", "st_rad", "st_met"]


def _load_csv(name: str) -> pd.DataFrame:
    response = requests.get(BASE_URL + name, timeout=30)
    response.raise_for_status()
    return pd.read_csv(io.StringIO(response.text))


def _factory() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=60,
        max_depth=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def main() -> None:
    X_train = _load_csv("X_train.csv")
    X_test = _load_csv("X_test.csv")
    y_train = _load_csv("y_train.csv").iloc[:, 0].to_numpy()
    y_test = _load_csv("y_test.csv").iloc[:, 0].to_numpy()

    train_df = X_train.assign(is_gas_giant=y_train)
    test_df = X_test.assign(is_gas_giant=y_test)

    model = _factory().fit(X_train, y_train)
    model_path = ROOT / "exoplanet_model.joblib"
    joblib.dump(model, model_path)

    payload = {
        "schema_version": "0.2",
        "model": str(model_path),
        "target": "is_gas_giant",
        "features": FEATURES,
        "permutation_importance": permutation_importance_report(
            model, X_train, y_train, scoring="f1", n_repeats=3, seed=42
        ),
        "feature_ablation": feature_ablation_report(
            _factory, X_train, y_train, scoring="f1", cv=3, seed=42
        ),
        "shap": shap_summary(model, X_train, max_samples=50, seed=42),
        "leakage": leakage_checks(
            train_df,
            test_df,
            target_col="is_gas_giant",
            feature_cols=FEATURES,
        ),
    }
    out = ROOT / "exoplanet_phase2.json"
    write_report_json(payload, out)
    print(f"Wrote {out}")
    print("Permutation importance:")
    for row in payload["permutation_importance"]["features"]:
        print(f"  {row['feature']}: {row['importance_mean']:.4f} ± {row['importance_std']:.4f}")
    print("Feature ablation score drop:")
    for row in payload["feature_ablation"]["features"]:
        print(f"  {row['feature']}: {row['score_drop']:.4f}")
    print("Leakage warnings:", payload["leakage"]["warnings"] or "none")
    print("SHAP:", payload["shap"].get("reason", "available"))


if __name__ == "__main__":
    main()
