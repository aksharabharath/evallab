"""CI comparison logic for EvalLab Phase 4 (ReproLab CI mode)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_THRESHOLDS: dict[str, float] = {
    "accuracy_drop": 0.01,
    "f1_drop": 0.02,
    "roc_auc_drop": 0.02,
    "average_precision_drop": 0.02,
    "brier_increase": 0.02,
    "ece_increase": 0.02,
    "subgroup_accuracy_drop": 0.05,
}

HIGHER_IS_BETTER = {
    "accuracy": "accuracy_drop",
    "f1": "f1_drop",
    "roc_auc": "roc_auc_drop",
    "average_precision": "average_precision_drop",
}
LOWER_IS_BETTER = {
    "brier": "brier_increase",
    "ece": "ece_increase",
}


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_thresholds(path: str | Path | None = None) -> dict[str, float]:
    thresholds = dict(DEFAULT_THRESHOLDS)
    if path:
        loaded = load_json(path)
        for key, value in loaded.items():
            if key in thresholds:
                thresholds[key] = float(value)
    return thresholds


def _check(name: str, baseline: float | None, candidate: float | None, delta: float | None, threshold: float, passed: bool, message: str) -> dict[str, Any]:
    return {
        "name": name,
        "baseline": baseline,
        "candidate": candidate,
        "delta": delta,
        "threshold": threshold,
        "passed": bool(passed),
        "message": message,
    }


def compare_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    thresholds: dict[str, float] | None = None,
    allow_leakage_warnings: bool = False,
) -> dict[str, Any]:
    """Compare a candidate EvalLab report against a baseline report."""
    th = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        th.update({k: float(v) for k, v in thresholds.items() if k in th})

    base_metrics = baseline.get("metrics") or {}
    cand_metrics = candidate.get("metrics") or {}
    checks: list[dict[str, Any]] = []

    for metric, threshold_key in HIGHER_IS_BETTER.items():
        if base_metrics.get(metric) is None or cand_metrics.get(metric) is None:
            continue
        base_val = float(base_metrics[metric])
        cand_val = float(cand_metrics[metric])
        delta = cand_val - base_val
        drop = -delta
        passed = drop <= th[threshold_key]
        checks.append(
            _check(
                threshold_key,
                base_val,
                cand_val,
                delta,
                th[threshold_key],
                passed,
                f"{metric} dropped by {drop:.4f} (allowed {th[threshold_key]:.4f})" if not passed else f"{metric} within tolerance",
            )
        )

    for metric, threshold_key in LOWER_IS_BETTER.items():
        if base_metrics.get(metric) is None or cand_metrics.get(metric) is None:
            continue
        base_val = float(base_metrics[metric])
        cand_val = float(cand_metrics[metric])
        delta = cand_val - base_val
        passed = delta <= th[threshold_key]
        checks.append(
            _check(
                threshold_key,
                base_val,
                cand_val,
                delta,
                th[threshold_key],
                passed,
                f"{metric} increased by {delta:.4f} (allowed {th[threshold_key]:.4f})" if not passed else f"{metric} within tolerance",
            )
        )

    base_subgroups = {str(row.get("subgroup")): row for row in (baseline.get("subgroups") or [])}
    for row in candidate.get("subgroups") or []:
        name = str(row.get("subgroup"))
        if name not in base_subgroups:
            continue
        base_acc = base_subgroups[name].get("accuracy")
        cand_acc = row.get("accuracy")
        if base_acc is None or cand_acc is None:
            continue
        delta = float(cand_acc) - float(base_acc)
        drop = -delta
        passed = drop <= th["subgroup_accuracy_drop"]
        checks.append(
            _check(
                f"subgroup_accuracy_drop:{name}",
                float(base_acc),
                float(cand_acc),
                delta,
                th["subgroup_accuracy_drop"],
                passed,
                f"subgroup {name} accuracy dropped by {drop:.4f} (allowed {th['subgroup_accuracy_drop']:.4f})" if not passed else f"subgroup {name} within tolerance",
            )
        )

    leakage = candidate.get("leakage") or {}
    leakage_warnings = leakage.get("warnings") or []
    if leakage_warnings:
        checks.append(
            _check(
                "leakage_warnings",
                len((baseline.get("leakage") or {}).get("warnings") or []),
                len(leakage_warnings),
                None,
                0.0,
                bool(allow_leakage_warnings),
                f"{len(leakage_warnings)} leakage warning(s) found" + (" (allowed)" if allow_leakage_warnings else ""),
            )
        )

    failed = [c for c in checks if not c["passed"]]
    return {
        "schema_version": "0.4",
        "passed": len(failed) == 0,
        "thresholds": th,
        "allow_leakage_warnings": bool(allow_leakage_warnings),
        "checks": checks,
        "failed_checks": failed,
        "summary": {
            "n_checks": len(checks),
            "n_passed": len(checks) - len(failed),
            "n_failed": len(failed),
        },
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def format_markdown(result: dict[str, Any], baseline_path: str | Path | None = None, candidate_path: str | Path | None = None) -> str:
    status = "✅ PASS" if result.get("passed") else "❌ FAIL"
    lines = [f"## EvalLab CI — {status}", ""]
    if baseline_path or candidate_path:
        lines.append(f"**Baseline:** `{baseline_path or '—'}`  ")
        lines.append(f"**Candidate:** `{candidate_path or '—'}`")
        lines.append("")
    lines.append("| Check | Baseline | Candidate | Delta | Threshold | Status |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for check in result.get("checks", []):
        mark = "✅" if check["passed"] else "❌"
        lines.append(
            f"| `{check['name']}` | {_fmt(check['baseline'])} | {_fmt(check['candidate'])} | "
            f"{_fmt(check['delta'])} | {_fmt(check['threshold'])} | {mark} |"
        )
    failed = result.get("failed_checks") or []
    if failed:
        lines.append("")
        lines.append("### Failed checks")
        for check in failed:
            lines.append(f"- **{check['name']}**: {check['message']}")
    return "\n".join(lines) + "\n"


def write_github_output(result: dict[str, Any], path: str | Path | None = None) -> None:
    target = Path(path) if path else None
    if target is None:
        return
    with target.open("a", encoding="utf-8") as handle:
        handle.write(f"passed={str(result.get('passed')).lower()}\n")
        handle.write(f"failed_checks={len(result.get('failed_checks') or [])}\n")
