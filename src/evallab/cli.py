"""Command-line interface for EvalLab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from .evaluate import build_report_from_dataframe, write_report_json
from .interpret import permutation_importance_report, shap_summary
from .leakage import leakage_checks
from .report import render_report_from_payload


def _parse_features(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def _cmd_report(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.input)
    leakage_report = None
    if args.train_csv or args.test_csv:
        if not (args.train_csv and args.test_csv):
            raise SystemExit("Provide both --train-csv and --test-csv for leakage checks, or neither.")
        train_df = pd.read_csv(args.train_csv)
        test_df = pd.read_csv(args.test_csv)
        leakage_target = args.leakage_target or args.target
        leakage_report = leakage_checks(
            train_df,
            test_df,
            target_col=leakage_target,
            feature_cols=_parse_features(args.features),
        )
    payload = build_report_from_dataframe(
        df,
        target_col=args.target,
        proba_col=args.proba,
        subgroup_col=args.subgroup_column,
        seed_col=args.seed_column,
        metadata={"title": args.title, "subtitle": args.subtitle},
        n_bins=args.bins,
        threshold=args.threshold,
        leakage_report=leakage_report,
    )
    out = Path(args.output)
    out.write_text(render_report_from_payload(payload), encoding="utf-8")
    json_out = Path(args.json_output) if args.json_output else out.with_suffix(".json")
    write_report_json(payload, json_out)
    print(f"Wrote {out}")
    print(f"Wrote {json_out}")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    train_df = pd.read_csv(args.train_csv)
    test_df = pd.read_csv(args.test_csv)
    report = leakage_checks(
        train_df,
        test_df,
        target_col=args.target,
        feature_cols=_parse_features(args.features),
    )
    if args.output:
        write_report_json({"schema_version": "0.2", "leakage": report}, args.output)
        print(f"Wrote {args.output}")
    print(f"Overlap count: {report['overlap']['overlap_count']}")
    if report["warnings"]:
        for warning in report["warnings"]:
            print(f"WARNING: {warning}")
    else:
        print("No leakage warnings.")
    return 0


def _cmd_explain(args: argparse.Namespace) -> int:
    train_df = pd.read_csv(args.train_csv)
    feature_cols = _parse_features(args.features)
    if feature_cols is None:
        feature_cols = [c for c in train_df.columns if c != args.target]
    model = joblib.load(args.model)
    X = train_df[feature_cols]
    y = train_df[args.target]

    payload = {
        "schema_version": "0.2",
        "model": args.model,
        "target": args.target,
        "features": feature_cols,
        "permutation_importance": permutation_importance_report(
            model,
            X,
            y,
            scoring=args.scoring,
            n_repeats=args.n_repeats,
            seed=args.seed,
        ),
        "shap": {"available": False, "reason": "skipped by --skip-shap"}
        if args.skip_shap
        else shap_summary(model, X, max_samples=args.max_shap_samples, seed=args.seed),
    }
    out = Path(args.output)
    write_report_json(payload, out)
    print(f"Wrote {out}")
    top = payload["permutation_importance"]["features"][:5]
    for row in top:
        print(f"  {row['feature']}: {row['importance_mean']:.4f} ± {row['importance_std']:.4f}")
    if not payload["shap"].get("available"):
        print(f"SHAP: {payload['shap'].get('reason')}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evallab", description="Scientific ML evaluation reports.")
    sub = parser.add_subparsers(dest="command", required=True)

    report = sub.add_parser("report", help="Generate HTML and JSON evaluation reports from a predictions CSV.")
    report.add_argument("--input", required=True, help="CSV containing target and probability columns.")
    report.add_argument("--target", default="y_true", help="Target column name (default: y_true).")
    report.add_argument("--proba", default="y_proba", help="Positive-class probability column name (default: y_proba).")
    report.add_argument("--subgroup-column", default=None, help="Optional column with subgroup labels.")
    report.add_argument("--seed-column", default=None, help="Optional column with model seed identifiers.")
    report.add_argument("--train-csv", default=None, help="Optional train CSV for leakage checks.")
    report.add_argument("--test-csv", default=None, help="Optional test CSV for leakage checks.")
    report.add_argument("--leakage-target", default=None, help="Target column in train/test CSVs for leakage checks.")
    report.add_argument("--features", default=None, help="Comma-separated feature columns for leakage checks.")
    report.add_argument("--output", default="evallab_report.html", help="Output HTML path.")
    report.add_argument("--json-output", default=None, help="Output JSON path (default: HTML path with .json).")
    report.add_argument("--title", default="EvalLab Report", help="Report title.")
    report.add_argument("--subtitle", default="Binary classification evaluation", help="Report subtitle.")
    report.add_argument("--bins", type=int, default=10, help="Number of calibration bins.")
    report.add_argument("--threshold", type=float, default=0.5, help="Classification threshold.")
    report.set_defaults(func=_cmd_report)

    check = sub.add_parser("check", help="Check train/test overlap and simple leakage risks.")
    check.add_argument("--train-csv", required=True)
    check.add_argument("--test-csv", required=True)
    check.add_argument("--target", required=True)
    check.add_argument("--features", default=None, help="Comma-separated feature columns (default: all except target).")
    check.add_argument("--output", default=None, help="Optional JSON output path.")
    check.set_defaults(func=_cmd_check)

    explain = sub.add_parser("explain", help="Compute permutation importance and optional SHAP summary for a saved model.")
    explain.add_argument("--train-csv", required=True, help="CSV with features and target used to train the model.")
    explain.add_argument("--target", required=True, help="Target column name.")
    explain.add_argument("--model", required=True, help="Path to a joblib-saved fitted model.")
    explain.add_argument("--features", default=None, help="Comma-separated feature columns (default: all except target).")
    explain.add_argument("--output", default="evallab_explain.json", help="Output JSON path.")
    explain.add_argument("--scoring", default="f1", help="scikit-learn scoring string for permutation importance.")
    explain.add_argument("--n-repeats", type=int, default=5)
    explain.add_argument("--seed", type=int, default=42)
    explain.add_argument("--max-shap-samples", type=int, default=200)
    explain.add_argument("--skip-shap", action="store_true")
    explain.set_defaults(func=_cmd_explain)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
