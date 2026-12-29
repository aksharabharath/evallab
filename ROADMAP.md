# EvalLab product roadmap

## Shipped

### Core evaluation
- Binary metrics: accuracy, precision, recall, F1, ROC-AUC, average precision, log loss
- Calibration: Brier, ECE, reliability bins, reliability diagram, bootstrap CI
- Seed stability and subgroup performance
- Strict-JSON report contract + self-contained HTML report

### Interpretability + leakage
- Permutation importance, optional SHAP, feature ablation
- Train/test overlap, duplicate, constant-feature, high-cardinality, and target-correlation warnings

### Image robustness
- Blur, noise, brightness, and color-shift severity suite
- PyTorch classifier adapter
- Grad-CAM heatmap + overlay helper
- PathMNIST example

### CI mode
- `evallab ci` baseline comparison with configurable thresholds
- Markdown + JSON summaries and GitHub Actions outputs
- Composite GitHub Action
- Docker/papermill notebook runner

### Product polish
- Multiclass metrics, per-class tables, top-label calibration
- Local report server (`evallab serve`)
- Static Vercel demo with browser-side report viewer + CSV evaluator
- Docs, changelog, contributing guide, security policy, release workflow

## Next

- [ ] Report history / multi-run comparison UI
- [ ] HTML report themes and PDF export
- [ ] More image corruption types (occlusion, JPEG compression, rotation)
- [ ] Calibration methods (temperature scaling, isotonic)
- [ ] PyPI trusted publishing after first public release
- [ ] Example gallery with shareable report links
