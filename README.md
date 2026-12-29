# EvalLab

**Scientific ML evaluation reports: calibration, robustness, and interpretability beyond accuracy.**

EvalLab turns predictions from a trained classifier into a reproducible report that answers:

- Is the model accurate?
- Are its probabilities calibrated?
- How stable are the results across resamples?
- Where does it fail?
- What are the limitations of the claims we can make?

This repository is the first scaffold for the project. The v0 scope is **binary classification with tabular predictions**.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Generate a demo predictions CSV:

```bash
python examples/make_demo.py
```

Create a report:

```bash
evallab report   --input examples/demo_predictions.csv   --target y_true   --proba y_proba   --output evallab_report.html
```

Or run without installing:

```bash
PYTHONPATH=src python -m evallab report   --input examples/demo_predictions.csv   --target y_true   --proba y_proba   --output evallab_report.html
```

Run tests:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## What v0 includes

- Accuracy, precision, recall, F1
- ROC-AUC and average precision
- Brier score
- Expected calibration error (ECE)
- Calibration table
- Bootstrap confidence interval for Brier score
- HTML report with metrics and calibration table

## Roadmap

- [ ] Seed stability and repeated cross-validation
- [ ] Subgroup performance
- [ ] Permutation importance / SHAP integration
- [ ] Leakage checks
- [ ] Image corruption robustness
- [ ] `report.json` schema and baseline comparison
- [ ] GitHub Action / `evallab ci` mode (ReproLab)
- [ ] Multi-class support

## Design principle

EvalLab is **report-first and local-first**. It should make it harder to overclaim and easier to see what a model actually learned.
