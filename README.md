# EvalLab

**Scientific ML evaluation reports: calibration, robustness, and interpretability beyond accuracy.**

EvalLab turns predictions from a trained classifier into a reproducible report that answers:

- Is the model accurate?
- Are its probabilities calibrated?
- How stable are the results across seeds?
- Where does it fail across subgroups?
- What are the limitations of the claims we can make?

The v0 scope is **binary classification with tabular predictions**. See [ROADMAP.md](ROADMAP.md) for the phased plan.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Generate a demo predictions CSV and report:

```bash
python examples/make_demo.py
```

Create a report from a predictions CSV:

```bash
evallab report \
  --input examples/demo_predictions.csv \
  --target y_true \
  --proba y_proba \
  --output evallab_report.html
```

With subgroups and multiple seeds:

```bash
evallab report \
  --input examples/exoplanet_predictions.csv \
  --target y_true \
  --proba y_proba \
  --seed-column seed \
  --subgroup-column subgroup \
  --output examples/exoplanet_report.html
```

Or run without installing:

```bash
PYTHONPATH=src python -m evallab report \
  --input examples/exoplanet_predictions.csv \
  --target y_true \
  --proba y_proba \
  --seed-column seed \
  --subgroup-column subgroup \
  --output examples/exoplanet_report.html
```

Run tests:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Flagship example: exoplanets

```bash
python examples/exoplanet_demo.py
```

This downloads the public train/test split from the exoplanet project, trains a small Random Forest across three seeds, splits the test set by median stellar radius, and writes:

- `examples/exoplanet_predictions.csv` (ignored by git)
- `examples/exoplanet_report.html` (ignored by git)
- `examples/exoplanet_report.json` (ignored by git)

## What Phase 1 includes

- Accuracy, precision, recall, F1
- ROC-AUC and average precision
- Brier score
- Expected calibration error (ECE)
- Calibration table
- Bootstrap confidence interval for Brier score
- Strict-JSON `report.json` with `schema_version`
- Seed stability summary
- Subgroup performance table
- Warning rules for small samples, class imbalance, calibration error, seed sensitivity, and small subgroups

## Design principle

EvalLab is **report-first and local-first**. It should make it harder to overclaim and easier to see what a model actually learned.
