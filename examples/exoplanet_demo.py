"""EvalLab flagship example: exoplanet host-star gas-giant classification.

Downloads the public train/test split from Akshara's exoplanet project, trains a
small Random Forest across three seeds, and writes an EvalLab HTML + JSON report.

This is a demonstration, not a scientific claim. The original target is a
radius-based proxy for gas-giant status (pl_rade > 6 Earth radii).
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))

from evallab.evaluate import build_report_from_dataframe, write_report_json  # noqa: E402
from evallab.report import render_report_from_payload  # noqa: E402

BASE_URL = (
    "https://raw.githubusercontent.com/aksharabharath/"
    "exoplanet-classification-ml/HEAD/data/processed/"
)
SEEDS = [42, 43, 44]


def _load_csv(name: str) -> pd.DataFrame:
    response = requests.get(BASE_URL + name, timeout=30)
    response.raise_for_status()
    return pd.read_csv(io.StringIO(response.text))


def main() -> None:
    X_train = _load_csv("X_train.csv")
    X_test = _load_csv("X_test.csv")
    y_train = _load_csv("y_train.csv").iloc[:, 0].to_numpy()
    y_test = _load_csv("y_test.csv").iloc[:, 0].to_numpy()

    # A simple, interpretable subgroup: above/below median stellar radius.
    median_radius = float(X_test["st_rad"].median())
    subgroup = np.where(
        X_test["st_rad"].to_numpy() >= median_radius,
        "high_stellar_radius",
        "low_stellar_radius",
    )

    rows = []
    for seed in SEEDS:
        model = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "rf",
                    RandomForestClassifier(
                        n_estimators=120,
                        max_depth=12,
                        class_weight="balanced",
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        rows.append(
            pd.DataFrame(
                {
                    "seed": seed,
                    "y_true": y_test,
                    "y_proba": proba,
                    "subgroup": subgroup,
                }
            )
        )

    predictions = pd.concat(rows, ignore_index=True)
    out_csv = ROOT / "exoplanet_predictions.csv"
    predictions.to_csv(out_csv, index=False)

    payload = build_report_from_dataframe(
        predictions,
        target_col="y_true",
        proba_col="y_proba",
        subgroup_col="subgroup",
        seed_col="seed",
        metadata={
            "title": "EvalLab — Exoplanet Host-Star Classifier",
            "subtitle": "Flagship example: gas-giant radius proxy (pl_rade > 6 Earth radii); demo only",
        },
    )
    out_json = ROOT / "exoplanet_report.json"
    write_report_json(payload, out_json)
    out_html = ROOT / "exoplanet_report.html"
    out_html.write_text(render_report_from_payload(payload), encoding="utf-8")

    print(f"Wrote {out_csv}")
    print(f"Wrote {out_json}")
    print(f"Wrote {out_html}")
    print(f"Primary metrics: {payload['metrics']}")
    print(f"Warnings: {payload['warnings']}")


if __name__ == "__main__":
    main()
