"""Core evaluation metrics for binary classification.

The goal is not to replace scikit-learn. It is to produce a consistent,
report-friendly bundle of metrics that makes calibration and uncertainty visible.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Callable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(frozen=True)
class CalibrationBin:
    lower: float
    upper: float
    count: int
    mean_predicted: float
    observed_positive_rate: float


def _as_binary_arrays(y_true: Any, y_proba: Any) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true).astype(int).reshape(-1)
    p = np.asarray(y_proba, dtype=float).reshape(-1)
    if y.shape != p.shape:
        raise ValueError(f"y_true and y_proba must have the same shape; got {y.shape} and {p.shape}")
    if len(y) == 0:
        raise ValueError("y_true and y_proba must not be empty")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("y_proba values must be between 0 and 1")
    if not np.all(np.isin(y, [0, 1])):
        raise ValueError("y_true must be binary (0/1) for v0")
    return y, p


def expected_calibration_error(y_true: Any, y_proba: Any, n_bins: int = 10) -> float:
    """Compute expected calibration error (ECE) with equal-width bins."""
    y, p = _as_binary_arrays(y_true, y_proba)
    bins = calibration_bins(y, p, n_bins=n_bins)
    n = len(y)
    return float(
        sum(
            (b.count / n) * abs(b.mean_predicted - b.observed_positive_rate)
            for b in bins
            if b.count > 0
        )
    )


def calibration_bins(y_true: Any, y_proba: Any, n_bins: int = 10) -> list[CalibrationBin]:
    """Return equal-width calibration bins with counts and observed rates."""
    y, p = _as_binary_arrays(y_true, y_proba)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    result: list[CalibrationBin] = []
    for i in range(n_bins):
        lower, upper = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (p >= lower) & (p <= upper)
        else:
            mask = (p >= lower) & (p < upper)
        count = int(mask.sum())
        if count == 0:
            mean_pred = float("nan")
            observed = float("nan")
        else:
            mean_pred = float(p[mask].mean())
            observed = float(y[mask].mean())
        result.append(CalibrationBin(lower, upper, count, mean_pred, observed))
    return result


def bootstrap_ci(
    y_true: Any,
    y_proba: Any,
    metric: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 200,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Percentile bootstrap confidence interval for a metric."""
    y, p = _as_binary_arrays(y_true, y_proba)
    rng = np.random.default_rng(seed)
    values: list[float] = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        values.append(float(metric(y[idx], p[idx])))
    arr = np.asarray(values, dtype=float)
    return {
        "low": float(np.quantile(arr, alpha / 2)),
        "high": float(np.quantile(arr, 1 - alpha / 2)),
        "mean": float(arr.mean()),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def brier_score(y_true: Any, y_proba: Any) -> float:
    y, p = _as_binary_arrays(y_true, y_proba)
    return float(np.mean((p - y) ** 2))


def compute_binary_metrics(y_true: Any, y_proba: Any, threshold: float = 0.5) -> dict[str, Any]:
    """Compute a report-ready bundle of binary classification metrics."""
    y, p = _as_binary_arrays(y_true, y_proba)
    y_pred = (p >= threshold).astype(int)
    cm = confusion_matrix(y, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    metrics: dict[str, Any] = {
        "n": int(len(y)),
        "positive_rate": float(y.mean()),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
        "brier": float(brier_score(y, p)),
        "ece": float(expected_calibration_error(y, p)),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(y, p))
    except ValueError:
        metrics["roc_auc"] = None
    try:
        metrics["average_precision"] = float(average_precision_score(y, p))
    except ValueError:
        metrics["average_precision"] = None
    try:
        metrics["log_loss"] = float(log_loss(y, np.clip(p, 1e-15, 1 - 1e-15), labels=[0, 1]))
    except ValueError:
        metrics["log_loss"] = None
    metrics["brier_ci"] = bootstrap_ci(y, p, brier_score)
    return metrics


def calibration_table(y_true: Any, y_proba: Any, n_bins: int = 10) -> list[dict[str, Any]]:
    return [asdict(b) for b in calibration_bins(y_true, y_proba, n_bins=n_bins)]
