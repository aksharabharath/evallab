"""Command-line interface for EvalLab."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .report import render_report


def _cmd_report(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.input)
    for col in (args.target, args.proba):
        if col not in df.columns:
            raise SystemExit(f"Column {col!r} not found in {args.input}. Columns: {list(df.columns)}")
    y_true = df[args.target].to_numpy()
    y_proba = df[args.proba].to_numpy()
    html = render_report(
        y_true,
        y_proba,
        metadata={"title": args.title, "subtitle": args.subtitle},
        n_bins=args.bins,
    )
    out = Path(args.output)
    out.write_text(html, encoding="utf-8")
    print(f"Wrote {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evallab", description="Scientific ML evaluation reports.")
    sub = parser.add_subparsers(dest="command", required=True)

    report = sub.add_parser("report", help="Generate an HTML evaluation report from a predictions CSV.")
    report.add_argument("--input", required=True, help="CSV containing target and probability columns.")
    report.add_argument("--target", default="y_true", help="Target column name (default: y_true).")
    report.add_argument("--proba", default="y_proba", help="Positive-class probability column name (default: y_proba).")
    report.add_argument("--output", default="evallab_report.html", help="Output HTML path.")
    report.add_argument("--title", default="EvalLab Report", help="Report title.")
    report.add_argument("--subtitle", default="Binary classification evaluation", help="Report subtitle.")
    report.add_argument("--bins", type=int, default=10, help="Number of calibration bins.")
    report.set_defaults(func=_cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
