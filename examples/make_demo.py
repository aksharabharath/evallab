"""Generate a small synthetic predictions CSV and an EvalLab report."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))

from evallab.evaluate import build_report_from_dataframe, write_report_json  # noqa: E402
from evallab.report import render_report_from_payload  # noqa: E402


def main() -> None:
    X, y = make_classification(
        n_samples=800,
        n_features=12,
        n_informative=6,
        n_redundant=2,
        weights=[0.55, 0.45],
        class_sep=0.9,
        random_state=7,
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=7)
    model = RandomForestClassifier(n_estimators=120, max_depth=5, random_state=7)
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]

    df = pd.DataFrame({"y_true": y_test, "y_proba": proba})
    out_csv = ROOT / "demo_predictions.csv"
    df.to_csv(out_csv, index=False)

    payload = build_report_from_dataframe(
        df,
        metadata={
            "title": "EvalLab Demo Report",
            "subtitle": "Synthetic binary classification — demo only",
        },
    )
    out_html = ROOT.parent / "evallab_report.html"
    out_html.write_text(render_report_from_payload(payload), encoding="utf-8")
    out_json = ROOT.parent / "evallab_report.json"
    write_report_json(payload, out_json)
    print(f"Wrote {out_csv}")
    print(f"Wrote {out_html}")
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
