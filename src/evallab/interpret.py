"""Interpretability helpers for EvalLab Phase 2.

These functions intentionally work with fitted scikit-learn-compatible models
and pandas DataFrames. SHAP is optional and degrades gracefully when absent.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, cross_val_score


def permutation_importance_report(
    model: Any,
    X: pd.DataFrame,
    y: Any,
    scoring: str | Callable[..., float] = "f1",
    n_repeats: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute permutation importance and return a sorted, JSON-friendly report."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame so feature names are preserved")
    result = permutation_importance(
        model,
        X,
        y,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=-1,
    )
    rows = []
    for i, feature in enumerate(X.columns):
        rows.append(
            {
                "feature": str(feature),
                "importance_mean": float(result.importances_mean[i]),
                "importance_std": float(result.importances_std[i]),
            }
        )
    rows.sort(key=lambda r: r["importance_mean"], reverse=True)
    return {
        "method": "permutation_importance",
        "scoring": scoring if isinstance(scoring, str) else getattr(scoring, "__name__", "custom"),
        "n_repeats": int(n_repeats),
        "seed": int(seed),
        "features": rows,
    }


def feature_ablation_report(
    model_factory: Callable[[], Any],
    X: pd.DataFrame,
    y: Any,
    scoring: str | Callable[..., float] = "f1",
    cv: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Retrain a fresh model with each feature dropped and compare CV score.

    ``model_factory`` must return an unfitted scikit-learn-compatible estimator.
    Positive ``score_drop`` means removing the feature hurt performance.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame so feature names are preserved")
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    baseline_scores = cross_val_score(model_factory(), X, y, cv=splitter, scoring=scoring)
    baseline_mean = float(np.mean(baseline_scores))

    rows = []
    for feature in X.columns:
        ablated_X = X.drop(columns=[feature])
        ablated_scores = cross_val_score(model_factory(), ablated_X, y, cv=splitter, scoring=scoring)
        ablated_mean = float(np.mean(ablated_scores))
        rows.append(
            {
                "feature": str(feature),
                "baseline_mean": baseline_mean,
                "ablated_mean": ablated_mean,
                "score_drop": float(baseline_mean - ablated_mean),
                "ablated_std": float(np.std(ablated_scores)),
            }
        )
    rows.sort(key=lambda r: r["score_drop"], reverse=True)
    return {
        "method": "feature_ablation",
        "scoring": scoring if isinstance(scoring, str) else getattr(scoring, "__name__", "custom"),
        "cv": int(cv),
        "seed": int(seed),
        "baseline_mean": baseline_mean,
        "features": rows,
    }


def shap_summary(
    model: Any,
    X: pd.DataFrame,
    max_samples: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Optional SHAP summary. Returns an availability record if SHAP is missing."""
    try:
        import shap  # type: ignore
    except ImportError:
        return {
            "available": False,
            "reason": "shap is not installed; install the optional extra: pip install 'evallab[explain]'",
        }

    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame so feature names are preserved")
    if len(X) > max_samples:
        X_sample = X.sample(n=max_samples, random_state=seed)
    else:
        X_sample = X

    try:
        explainer = shap.Explainer(model.predict_proba, X_sample, seed=seed)
        values = explainer(X_sample)
        arr = np.asarray(values.values)
        # Binary classifiers often return shape (n, features, 2). Use positive class.
        if arr.ndim == 3 and arr.shape[-1] == 2:
            arr = arr[:, :, 1]
        elif arr.ndim == 3:
            arr = arr.mean(axis=-1)
        mean_abs = np.abs(arr).mean(axis=0)
        rows = [
            {"feature": str(feature), "mean_abs_shap": float(mean_abs[i])}
            for i, feature in enumerate(X_sample.columns)
        ]
        rows.sort(key=lambda r: r["mean_abs_shap"], reverse=True)
        return {
            "available": True,
            "method": "shap",
            "max_samples": int(max_samples),
            "seed": int(seed),
            "features": rows,
        }
    except Exception as exc:  # pragma: no cover - depends on optional package/model
        return {"available": False, "reason": f"SHAP failed for this model: {type(exc).__name__}: {exc}"}
