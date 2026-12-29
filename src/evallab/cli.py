"""Command-line interface for EvalLab."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .evaluate import build_report_from_dataframe, write_report_json
from .report import render_report_from_payload


def _cmd_report(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.input)
    payload = build_report_from_dataframe(
        df,
        target_col=args.target,
        proba_col=args.proba,
        subgroup_col=args.subgroup_column,
        seed_col=args.seed_column,
        metadata={"title": args.title, "subtitle": args.subtitle},
        n_bins=args.bins,
        threshold=args.threshold,
    )
    out = Path(args.output)
    out.write_text(render_report_from_payload(payload), encoding="utf-8")
    json_out = Path(args.json_output) if args.json_output else out.with_suffix(".json")
    write_report_json(payload, json_out)
    print(f"Wrote {out}")
    print(f"Wrote {json_out}")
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
    report.add_argument("--output", default="evallab_report.html", help="Output HTML path.")
    report.add_argument("--json-output", default=None, help="Output JSON path (default: HTML path with .json).")
    report.add_argument("--title", default="EvalLab Report", help="Report title.")
    report.add_argument("--subtitle", default="Binary classification evaluation", help="Report subtitle.")
    report.add_argument("--bins", type=int, default=10, help="Number of calibration bins.")
    report.add_argument("--threshold", type=float, default=0.5, help="Classification threshold.")
    report.set_defaults(func=_cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
