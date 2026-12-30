# Report schema

## Evaluation report (`schema_version: "0.2"`)

Top-level fields:

| Field | Meaning |
|---|---|
| `schema_version` | Report schema version |
| `metadata` | Title, subtitle, task, primary seed, etc. |
| `task` | `"binary"` or `"multiclass"` |
| `metrics` | Accuracy, F1, calibration metrics, confusion matrix, etc. |
| `calibration` | Calibration bins (top-label calibration for multiclass) |
| `per_class` | Per-class precision/recall/F1/support for multiclass; `null` for binary |
| `seed_stability` | Per-seed metrics and summary when `--seed-column` is used |
| `subgroups` | Subgroup metrics when `--subgroup-column` is used |
| `leakage` | Leakage/overlap report when train/test CSVs are provided |
| `warnings` | Human-readable warnings from calibration, imbalance, leakage, etc. |

Binary metrics include `accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `average_precision`, `brier`, `ece`, `brier_ci`, and a 2×2 confusion matrix.

Multiclass metrics include `accuracy`, macro precision/recall/F1, `weighted_f1`, `log_loss`, `mean_confidence`, confusion matrix with labels, and `per_class`.

Multiclass calibration is **top-label calibration only**:

- `top_label_brier` / `top_label_ece` measure the squared error and calibration error of the argmax confidence against whether the argmax prediction was correct.
- `brier` / `ece` remain as backward-compatible aliases for the same top-label metrics.
- This is **not** the full multiclass Brier score summed over all class probabilities.
- Multiclass ROC-AUC and average precision are not implemented and are returned as `null`.
- Full multiclass calibration and multiclass ROC-AUC/AP are future work.

## Image robustness report (`schema_version: "0.3"`)

Fields: `clean`, `corruptions` (one row per corruption × severity), `summary` with mean accuracy and worst condition.

## CI result (`schema_version: "0.4"`)

Fields: `passed`, `thresholds`, `checks`, `failed_checks`, `summary`, and optional baseline/candidate paths. `evallab ci` exits non-zero when `passed` is false.
