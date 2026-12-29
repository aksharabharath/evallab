# EvalLab Roadmap

EvalLab is being built in phases. Each phase should leave the repo with working code, tests, and a demo.

## Phase 0 — Scaffold (done)

- Python package + CLI
- Binary metrics, calibration, Brier score, ECE
- Bootstrap CI for Brier
- Basic HTML report
- Demo predictions + unit tests

## Phase 1 — Core report contract (done)

- `report.json` payload with `schema_version: "0.1"`
- Strict JSON output alongside HTML
- Seed stability section
- Subgroup performance section
- Warning rules for small samples, class imbalance, calibration, seed sensitivity, small subgroups
- Exoplanet flagship example (3 seeds + stellar-radius subgroup split)
- Tests for report payload and JSON serialization

## Phase 2 — Interpretability + leakage checks

- Permutation importance
- Optional SHAP integration
- Feature ablation helpers
- Train/test overlap detection
- Duplicate-row and target-leakage warnings
- Calibration improvements: reliability table + optional reliability diagram
- `report.json` schema version bump if needed

## Phase 3 — Image robustness

- Image classifier adapter
- Corruption suite: blur, noise, brightness, color shift
- Robustness report by corruption severity
- Grad-CAM hook for image models
- PathMNIST example as second flagship project

## Phase 4 — ReproLab CI mode

- GitHub Action / `evallab ci` command
- Compare a new `report.json` against a baseline
- Fail on metric regressions, calibration drift, or leakage warnings
- Notebook execution in Docker via papermill
- Baseline storage and markdown PR comments

## Phase 5 — Product polish

- Multi-class support
- Richer report UI (charts, subgroup comparisons)
- Published docs and examples
- Packaging + release workflow
- Optional Streamlit or local web UI
