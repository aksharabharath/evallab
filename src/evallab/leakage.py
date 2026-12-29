"""Leakage and train/test overlap checks for EvalLab Phase 2."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd


def _feature_columns(df: pd.DataFrame, target_col: str | None, feature_cols: Iterable[str] | None) -> list[str]:
    if feature_cols is not None:
        cols = list(feature_cols)
    else:
        cols = [c for c in df.columns if c != target_col]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Feature columns not found: {missing}")
    return cols


def detect_overlap(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    columns: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Detect exact row overlap between train and test on selected columns."""
    if columns is None:
        cols = [c for c in train_df.columns if c in test_df.columns]
    else:
        cols = list(columns)
    missing_train = [c for c in cols if c not in train_df.columns]
    missing_test = [c for c in cols if c not in test_df.columns]
    if missing_train or missing_test:
        raise ValueError(f"Missing columns. train={missing_train}, test={missing_test}")
    if not cols:
        return {"columns": [], "overlap_count": 0, "overlap_rate": 0.0, "train_duplicate_rows": 0, "test_duplicate_rows": 0, "sample_overlapping_rows": []}

    train_keys = pd.util.hash_pandas_object(train_df[cols].astype(str), index=False)
    test_keys = pd.util.hash_pandas_object(test_df[cols].astype(str), index=False)
    overlap_keys = set(train_keys.tolist()).intersection(set(test_keys.tolist()))
    overlap_mask = test_keys.isin(overlap_keys)
    overlap_count = int(overlap_mask.sum())
    sample_rows = test_df.loc[overlap_mask, cols].head(5).to_dict(orient="records")
    return {
        "columns": cols,
        "overlap_count": overlap_count,
        "overlap_rate": float(overlap_count / len(test_df)) if len(test_df) else 0.0,
        "train_duplicate_rows": int(train_df.duplicated(subset=cols).sum()),
        "test_duplicate_rows": int(test_df.duplicated(subset=cols).sum()),
        "sample_overlapping_rows": sample_rows,
    }


def leakage_checks(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
    feature_cols: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Run lightweight leakage and dataset hygiene checks."""
    if target_col not in train_df.columns:
        raise ValueError(f"Target column {target_col!r} not found in train data")
    cols = _feature_columns(train_df, target_col, feature_cols)
    warnings: list[str] = []

    if target_col in cols:
        warnings.append(f"Target column {target_col!r} is included in the feature list.")
        cols = [c for c in cols if c != target_col]

    overlap = detect_overlap(train_df, test_df, columns=cols)
    if overlap["overlap_count"] > 0:
        warnings.append(
            f"Train/test overlap detected: {overlap['overlap_count']} test rows match train rows on the feature columns."
        )
    if overlap["train_duplicate_rows"] > 0:
        warnings.append(f"Train contains {overlap['train_duplicate_rows']} duplicate rows on feature columns.")
    if overlap["test_duplicate_rows"] > 0:
        warnings.append(f"Test contains {overlap['test_duplicate_rows']} duplicate rows on feature columns.")

    constant_features = [c for c in cols if train_df[c].nunique(dropna=False) <= 1]
    if constant_features:
        warnings.append(f"Constant features: {constant_features}")

    high_cardinality = [c for c in cols if len(train_df) > 0 and train_df[c].nunique(dropna=False) == len(train_df)]
    if high_cardinality:
        warnings.append(f"ID-like high-cardinality features (nunique == n_rows): {high_cardinality}")

    high_target_corr: list[dict[str, float]] = []
    if target_col in train_df.columns:
        y = pd.to_numeric(train_df[target_col], errors="coerce")
        for c in cols:
            x = pd.to_numeric(train_df[c], errors="coerce")
            if x.notna().sum() < 3 or y.notna().sum() < 3 or x.nunique(dropna=True) <= 1 or y.nunique(dropna=True) <= 1:
                continue
            corr = x.corr(y)
            if pd.notna(corr) and abs(float(corr)) > 0.98:
                high_target_corr.append({"feature": str(c), "correlation": float(corr)})
        if high_target_corr:
            warnings.append(
                "Near-perfect target correlation (>0.98): "
                + ", ".join(f"{r['feature']}={r['correlation']:.3f}" for r in high_target_corr)
            )

    return {
        "target": target_col,
        "features": cols,
        "overlap": overlap,
        "constant_features": constant_features,
        "high_cardinality_features": high_cardinality,
        "high_target_correlation": high_target_corr,
        "warnings": warnings,
    }
