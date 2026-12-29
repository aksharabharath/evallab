"""Phase 5 multiclass demo using the Iris dataset."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))

from evallab.evaluate import build_report_from_dataframe, write_report_json  # noqa: E402
from evallab.report import render_report_from_payload  # noqa: E402


def main() -> None:
    iris = load_iris(as_frame=True)
    X = iris.data
    y = iris.target.to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=7)
    model = RandomForestClassifier(n_estimators=150, random_state=7)
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)

    df = pd.DataFrame(proba, columns=[f"proba_{i}" for i in range(proba.shape[1])])
    df["y_true"] = y_test
    out_csv = ROOT / "multiclass_predictions.csv"
    df.to_csv(out_csv, index=False)

    payload = build_report_from_dataframe(
        df,
        target_col="y_true",
        proba_cols=[f"proba_{i}" for i in range(proba.shape[1])],
        task="multiclass",
        metadata={
            "title": "EvalLab Multiclass Demo",
            "subtitle": "Iris dataset — 3-class Random Forest",
        },
    )
    out_json = ROOT / "multiclass_report.json"
    out_html = ROOT / "multiclass_report.html"
    write_report_json(payload, out_json)
    out_html.write_text(render_report_from_payload(payload), encoding="utf-8")
    print(f"Wrote {out_csv}")
    print(f"Wrote {out_json}")
    print(f"Wrote {out_html}")
    print(f"Accuracy: {payload['metrics']['accuracy']:.4f}, macro-F1: {payload['metrics']['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
