"""Multi-class evaluation support for EvalLab Phase 5."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
)

from .metrics import calibration_bins, expected_calibration_error


def _as_multiclass_arrays(y_true: Any, y_proba: Any) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true).astype(int).reshape(-1)
    p = np.asarray(y_proba, dtype=float)
    if p.ndim != 2:
        raise ValueError("y_proba must have shape (N, C) for multiclass evaluation")
    if len(y) != p.shape[0]:
        raise ValueError(f"y_true and y_proba row counts differ: {len(y)} vs {p.shape[0]}")
    if len(y) == 0:
        raise ValueError("y_true and y_proba must not be empty")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("y_proba values must be between 0 and 1")
    row_sums = p.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-3):
        raise ValueError("y_proba rows must sum to approximately 1")
    return y, p


def top_label_calibration(y_true: Any, y_proba: Any, n_bins: int = 10) -> list[dict[str, Any]]:
    """Top-label calibration: confidence = max probability, outcome = correct/incorrect."""
    y, p = _as_multiclass_arrays(y_true, y_proba)
    preds = p.argmax(axis=1)
    confidence = p.max(axis=1)
    correct = (preds == y).astype(int)
    bins = calibration_bins(correct, confidence, n_bins=n_bins)
    return [
        {
            "lower": b.lower,
            "upper": b.upper,
            "count": b.count,
            "mean_predicted": b.mean_predicted,
            "observed_positive_rate": b.observed_positive_rate,
        }
        for b in bins
    ]


def compute_multiclass_metrics(y_true: Any, y_proba: Any) -> dict[str, Any]:
    y, p = _as_multiclass_arrays(y_true, y_proba)
    preds = p.argmax(axis=1)
    labels = sorted(set(y.tolist()) | set(preds.tolist()))
    precision, recall, f1, support = precision_recall_fscore_support(
        y, preds, labels=labels, average=None, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y, preds, labels=labels, average="macro", zero_division=0
    )
    weighted_f1 = precision_recall_fscore_support(
        y, preds, labels=labels, average="weighted", zero_division=0
    )[2]
    confidence = p.max(axis=1)
    correct = preds == y
    top_correct = correct.astype(int)
    cm = confusion_matrix(y, preds, labels=labels)
    try:
        ll = float(log_loss(y, np.clip(p, 1e-15, 1 - 1e-15), labels=labels))
    except ValueError:
        ll = None
    per_class = []
    for i, label in enumerate(labels):
        per_class.append(
            {
                "label": int(label),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
        )
    return {
        "n": int(len(y)),
        "n_classes": int(len(labels)),
        "labels": [int(x) for x in labels],
        "accuracy": float(accuracy_score(y, preds)),
        "precision": float(macro_p),
        "recall": float(macro_r),
        "f1": float(macro_f1),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        # Top-label calibration only: confidence = max class probability,
        # outcome = whether the argmax prediction was correct. This is NOT the
        # full multiclass Brier score summed over all class probabilities.
        "top_label_brier": float(np.mean((confidence - top_correct) ** 2)),
        "top_label_ece": float(expected_calibration_error(top_correct, confidence)),
        # Backward-compatible aliases used by existing reports and CI checks.
        "brier": float(np.mean((confidence - top_correct) ** 2)),
        "ece": float(expected_calibration_error(top_correct, confidence)),
        "log_loss": ll,
        "roc_auc": None,
        "average_precision": None,
        "mean_confidence": float(confidence.mean()),
        "mean_confidence_correct": float(confidence[correct].mean()) if np.any(correct) else None,
        "mean_confidence_wrong": float(confidence[~correct].mean()) if np.any(~correct) else None,
        "confusion_matrix": {"labels": [int(x) for x in labels], "matrix": cm.astype(int).tolist()},
        "per_class": per_class,
    }
