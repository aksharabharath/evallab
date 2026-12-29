"""Report building for EvalLab.

This module turns a predictions table into a JSON-serializable report payload.
The payload is the stable contract between the evaluation engine, the HTML
renderer, and future CI/baseline comparison tooling.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .metrics import calibration_table, compute_binary_metrics

SCHEMA_VERSION = "0.2"


def _json_safe(value: Any) -> Any:
    """Convert numpy scalars and NaN/inf values into strict-JSON-safe values."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    return value


def _metric_summary(values: list[float]) -> dict[str, float | None]:
    vals = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if not vals:
        return {"mean": None, "std": None, "min": None, "max": None}
    arr = np.asarray(vals, dtype=float)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def seed_stability(
    df: pd.DataFrame,
    target_col: str,
    proba_col: str,
    seed_col: str,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate metrics separately for each seed and summarize variability."""
    per_seed: list[dict[str, Any]] = []
    for seed, group in df.groupby(seed_col, sort=True):
        metrics = compute_binary_metrics(group[target_col], group[proba_col], threshold=threshold)
        per_seed.append(
            {
                "seed": str(seed),
                "n": metrics["n"],
                "accuracy": metrics["accuracy"],
                "f1": metrics["f1"],
                "brier": metrics["brier"],
                "ece": metrics["ece"],
                "roc_auc": metrics["roc_auc"],
            }
        )

    summary: dict[str, Any] = {}
    for key in ("accuracy", "f1", "brier", "ece", "roc_auc"):
        summary[key] = _metric_summary([row[key] for row in per_seed])
    return {"n_seeds": len(per_seed), "per_seed": per_seed, "summary": summary}


def subgroup_metrics(
    df: pd.DataFrame,
    target_col: str,
    proba_col: str,
    subgroup_col: str,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Evaluate metrics for each subgroup present in the predictions table."""
    rows: list[dict[str, Any]] = []
    for subgroup, group in df.groupby(subgroup_col, dropna=False, sort=True):
        metrics = compute_binary_metrics(group[target_col], group[proba_col], threshold=threshold)
        rows.append(
            {
                "subgroup": str(subgroup),
                "n": metrics["n"],
                "positive_rate": metrics["positive_rate"],
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "brier": metrics["brier"],
                "ece": metrics["ece"],
                "roc_auc": metrics["roc_auc"],
            }
        )
    return sorted(rows, key=lambda row: row["n"], reverse=True)


def _warnings(payload: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    metrics = payload["metrics"]
    n = metrics["n"]
    if n < 100:
        warnings.append(f"Small sample: n={n}. Metrics have high uncertainty.")
    if metrics["positive_rate"] < 0.1 or metrics["positive_rate"] > 0.9:
        warnings.append(
            f"Class imbalance: positive_rate={metrics['positive_rate']:.3f}. Check per-class metrics and calibration."
        )
    if metrics["ece"] > 0.1:
        warnings.append(f"High calibration error: ECE={metrics['ece']:.3f}. Probabilities may be unreliable.")
    stability = payload.get("seed_stability")
    if stability:
        brier_std = stability["summary"]["brier"]["std"]
        if brier_std is not None and brier_std > 0.02:
            warnings.append(f"Seed-sensitive Brier score: std={brier_std:.3f} across seeds.")
    for row in payload.get("subgroups", []):
        if row["n"] < 30:
            warnings.append(f"Small subgroup: {row['subgroup']} has n={row['n']}.")
    leakage = payload.get("leakage")
    if leakage:
        warnings.extend(leakage.get("warnings", []))
    return warnings


def build_report_from_dataframe(
    df: pd.DataFrame,
    target_col: str = "y_true",
    proba_col: str = "y_proba",
    subgroup_col: str | None = None,
    seed_col: str | None = None,
    metadata: dict[str, Any] | None = None,
    n_bins: int = 10,
    threshold: float = 0.5,
    leakage_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a strict-JSON-serializable report payload from a predictions table.

    If ``seed_col`` is present, the first sorted seed is used for the primary
    metrics/calibration/subgroups, and all seeds are summarized in the
    ``seed_stability`` section.
    """
    for col in (target_col, proba_col):
        if col not in df.columns:
            raise ValueError(f"Column {col!r} not found. Available columns: {list(df.columns)}")
    if subgroup_col and subgroup_col not in df.columns:
        raise ValueError(f"Subgroup column {subgroup_col!r} not found. Available columns: {list(df.columns)}")
    if seed_col and seed_col not in df.columns:
        raise ValueError(f"Seed column {seed_col!r} not found. Available columns: {list(df.columns)}")

    meta = dict(metadata or {})
    primary_df = df
    primary_seed: str | None = None
    if seed_col:
        seeds = sorted(df[seed_col].dropna().unique().tolist(), key=lambda x: str(x))
        if not seeds:
            raise ValueError(f"Seed column {seed_col!r} contains no non-null values")
        primary_seed = str(seeds[0])
        primary_df = df[df[seed_col].astype(str) == primary_seed].copy()
        meta["primary_seed"] = primary_seed
        meta["seed_column"] = seed_col

    y_true = primary_df[target_col].to_numpy()
    y_proba = primary_df[proba_col].to_numpy()

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "metadata": meta,
        "metrics": compute_binary_metrics(y_true, y_proba, threshold=threshold),
        "calibration": calibration_table(y_true, y_proba, n_bins=n_bins),
        "seed_stability": seed_stability(df, target_col, proba_col, seed_col, threshold=threshold) if seed_col else None,
        "subgroups": subgroup_metrics(primary_df, target_col, proba_col, subgroup_col, threshold=threshold) if subgroup_col else [],
        "leakage": leakage_report,
        "warnings": [],
    }
    payload["warnings"] = _warnings(payload)
    return _json_safe(payload)


def build_report_from_arrays(
    y_true: Any,
    y_proba: Any,
    metadata: dict[str, Any] | None = None,
    n_bins: int = 10,
    threshold: float = 0.5,
    leakage_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    df = pd.DataFrame({"y_true": y_true, "y_proba": y_proba})
    return build_report_from_dataframe(
        df,
        metadata=metadata,
        n_bins=n_bins,
        threshold=threshold,
        leakage_report=leakage_report,
    )


def write_report_json(payload: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.write_text(json.dumps(_json_safe(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out
