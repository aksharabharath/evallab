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

Optional interpretability extra (SHAP):

```bash
pip install -e ".[explain]"
```

Optional image extra (PyTorch + Pillow):

```bash
pip install -e ".[image]"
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

## Phase 2: interpretability + leakage checks

Check train/test overlap and simple leakage risks:

```bash
evallab check   --train-csv train.csv   --test-csv test.csv   --target is_gas_giant   --features st_teff,st_rad,st_met   --output leakage_report.json
```

Compute permutation importance and optional SHAP summary for a saved model:

```bash
evallab explain   --train-csv train.csv   --target is_gas_giant   --model model.joblib   --features st_teff,st_rad,st_met   --output explain_report.json
```

Run the full Phase 2 exoplanet example:

```bash
python examples/exoplanet_phase2.py
```

It writes `examples/exoplanet_phase2.json` and `examples/exoplanet_model.joblib` (both ignored by git). The example computes permutation importance, feature ablation, SHAP (or a clear unavailable message), and leakage checks.

You can also attach leakage checks to a report:

```bash
evallab report   --input examples/exoplanet_predictions.csv   --target y_true   --proba y_proba   --seed-column seed   --subgroup-column subgroup   --train-csv train.csv   --test-csv test.csv   --leakage-target is_gas_giant   --features st_teff,st_rad,st_met   --output examples/exoplanet_report.html
```

## Phase 3: image robustness

Run the PathMNIST example:

```bash
python examples/pathmnist_robustness.py
```

The script downloads `pathmnist.npz` if needed, trains a small CNN on a subset for speed, evaluates **blur, noise, brightness, and color shift** at five severities, writes HTML + JSON reports, and saves a Grad-CAM overlay.

Core API:

```python
from evallab.image_robustness import (
    TorchImageClassifierAdapter,
    evaluate_image_robustness,
    grad_cam_heatmap,
    overlay_grad_cam,
)

adapter = TorchImageClassifierAdapter(model)
payload = evaluate_image_robustness(adapter.predict_proba, images, labels)
heatmap, target_class = grad_cam_heatmap(model, image_tensor, model.conv3)
```

Generated files are ignored by git:

- `examples/pathmnist_robustness.html`
- `examples/pathmnist_robustness.json`
- `examples/pathmnist_gradcam.png`

## Phase 4: ReproLab CI mode

Compare a candidate report against a baseline:

```bash
evallab ci \
  --baseline examples/baselines/exoplanet_report.json \
  --candidate examples/exoplanet_report.json \
  --markdown evallab_ci.md \
  --output evallab_ci.json
```

It exits non-zero on:

- accuracy/F1/ROC-AUC/average-precision drops
- Brier or ECE increases
- subgroup accuracy drops
- leakage warnings (unless `--allow-leakage-warnings`)

Threshold overrides use a JSON file:

```json
{
  "accuracy_drop": 0.01,
  "f1_drop": 0.02,
  "brier_increase": 0.02,
  "ece_increase": 0.02,
  "subgroup_accuracy_drop": 0.05
}
```

Run notebooks in Docker via papermill:

```bash
evallab notebooks \
  --notebook-dir notebooks \
  --output-dir executed \
  --image quay.io/jupyter/scipy-notebook:latest
```

Use `--dry-run` to print the Docker commands without executing them.

GitHub Action usage is documented in [`docs/github-action-example.yml`](docs/github-action-example.yml). Baseline reports live in [`examples/baselines/`](examples/baselines/).

## Phase 5: multiclass + local UI + docs

Multiclass report from a predictions CSV with one probability column per class:

```bash
evallab report \
  --input examples/multiclass_predictions.csv \
  --target y_true \
  --task multiclass \
  --proba-cols proba_0,proba_1,proba_2 \
  --output examples/multiclass_report.html
```

Run the Iris demo:

```bash
python examples/multiclass_demo.py
```

Serve a saved report locally:

```bash
evallab serve --report examples/multiclass_report.json --port 8765
```

Open `http://127.0.0.1:8765/` for the HTML view or `/report.json` for raw JSON.

Docs:

- [CLI reference](docs/cli.md)
- [Report schema](docs/report-schema.md)
- [GitHub Action example](docs/github-action-example.yml)
- [Release process](docs/release.md)

## What Phase 1 + Phase 2 + Phase 3 + Phase 4 + Phase 5 include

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
- Permutation importance
- Optional SHAP integration
- Feature ablation helpers
- Train/test overlap + duplicate/constant/high-cardinality/target-correlation warnings
- Reliability diagram in the HTML report
- Report schema `0.2`
- Image corruption suite (blur, noise, brightness, color shift)
- Image robustness payload + HTML report
- PyTorch image classifier adapter
- Grad-CAM heatmap + overlay helper
- PathMNIST flagship example
- CI baseline comparison with configurable thresholds
- Markdown + JSON CI summaries
- GitHub composite action
- Docker/papermill notebook runner
- Baseline report fixtures
- Multiclass metrics + top-label calibration + per-class table
- Subgroup accuracy chart
- Local report server (`evallab serve`)
- Docs, release workflow, and test workflow
- Package version `0.5.0`

## Design principle

EvalLab is **report-first and local-first**. It should make it harder to overclaim and easier to see what a model actually learned.
