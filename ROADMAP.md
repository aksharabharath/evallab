# EvalLab Roadmap

EvalLab is being built in phases. Each phase should leave the repo with working code, tests, and a demo.

## Phase 0 — Scaffold (done)

- Python package + CLI
- Binary metrics, calibration, Brier score, ECE
- Bootstrap CI for Brier
- Basic HTML report
- Demo predictions + unit tests

## Phase 1 — Core report contract (done)

- `report.json` payload with `schema_version`
- Strict JSON output alongside HTML
- Seed stability section
- Subgroup performance section
- Warning rules for small samples, class imbalance, calibration, seed sensitivity, small subgroups
- Exoplanet flagship example (3 seeds + stellar-radius subgroup split)
- Tests for report payload and JSON serialization

## Phase 2 — Interpretability + leakage checks (done)

- Permutation importance report
- Optional SHAP integration with graceful fallback
- Feature ablation via cross-validated retraining
- Train/test exact-row overlap detection
- Duplicate-row, constant-feature, high-cardinality, and near-perfect target-correlation warnings
- Reliability diagram in the HTML report
- `evallab check` and `evallab explain` CLI commands
- Exoplanet Phase 2 example
- Report schema bumped to `0.2`
- Tests for interpretability and leakage checks

## Phase 3 — Image robustness (done)

- Image classifier adapter (`TorchImageClassifierAdapter`)
- Corruption suite: blur, noise, brightness, color shift
- Robustness report by corruption severity
- Grad-CAM hook + overlay helper
- PathMNIST example as second flagship project
- Image robustness HTML report
- Tests for corruption suite, robustness payload, Torch adapter, Grad-CAM

## Phase 4 — ReproLab CI mode (done)

- `evallab ci` command
- Compare a new `report.json` against a baseline
- Fail on metric regressions, calibration drift, subgroup drops, or leakage warnings
- Configurable thresholds JSON
- Markdown summary + GitHub Actions output
- GitHub composite action (`action.yml`)
- Baseline report storage in `examples/baselines/`
- Docker/papermill notebook runner command (`evallab notebooks`)
- Example GitHub workflow in `docs/github-action-example.yml`
- Tests for CI comparison, markdown output, leakage failure, and notebook command building

## Phase 5 — Product polish

- Multi-class support
- Richer report UI (charts, subgroup comparisons)
- Published docs and examples
- Packaging + release workflow
- Optional Streamlit or local web UI
