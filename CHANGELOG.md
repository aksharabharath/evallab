# Changelog

## 1.0.1 — Review fixes

- Added explicit `top_label_brier` / `top_label_ece` multiclass fields (with backward-compatible aliases)
- Documented multiclass ROC-AUC/AP and full multiclass calibration as future work
- Replaced the static test-count badge with the GitHub Actions workflow badge
- Clarified that image robustness is generic, not clinical stain/scanner validation
- Marked `evallab notebooks` as optional/experimental
- Added tested-environment documentation for case-study reproduction

## 1.0.0 — Clean release

- Added one-command `evallab demo`
- Added PathMNIST robustness case study + Grad-CAM asset
- Added "What I learned about model evaluation" reflection
- Added local JSON report viewer to the product site
- Published GitHub Release artifacts (wheel + sdist)
- Froze the public API and documentation for v1.0

## 0.5.0 — Product polish

- Multiclass metrics, top-label calibration, per-class tables, and confusion matrices
- Richer HTML reports: reliability diagram, subgroup accuracy chart, per-class section
- Local report server (`evallab serve`)
- Static Vercel product site
- Published docs, release workflow, test workflow, and product README

## 0.4.0 — ReproLab CI mode

- `evallab ci` baseline comparison with configurable thresholds
- Fail on metric drops, calibration drift, subgroup regressions, and leakage warnings
- Markdown + JSON summaries and GitHub Actions output
- Composite GitHub Action and example workflow
- Docker/papermill notebook runner (`evallab notebooks`)

## 0.3.0 — Image robustness

- Blur, noise, brightness, and color-shift corruption suite
- Image robustness payload + HTML report
- PyTorch classifier adapter
- Grad-CAM heatmap + overlay helper
- PathMNIST example

## 0.2.0 — Interpretability + leakage checks

- Permutation importance, optional SHAP, feature ablation
- Train/test overlap, duplicate, constant-feature, high-cardinality, and target-correlation warnings
- Reliability diagram
- `evallab check` and `evallab explain`
- Report schema `0.2`

## 0.1.0 — Core report contract

- Binary metrics, calibration, Brier score, ECE, bootstrap CI
- Seed stability and subgroup performance
- `report.json` + HTML report
- Exoplanet flagship example
