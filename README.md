# EvalLab

**Evaluation reports you can actually defend.**

EvalLab turns model predictions into a clear, reproducible report: calibration, seed stability, subgroup performance, leakage checks, interpretability, image robustness, and CI-ready baseline comparisons.

[**Product site →**](https://evallab-tau.vercel.app/) · [CLI docs](docs/cli.md) · [Report schema](docs/report-schema.md) · [GitHub Action](docs/github-action-example.yml)

![version](https://img.shields.io/badge/version-1.0.1-7dd3fc)
![python](https://img.shields.io/badge/python-3.10%2B-3776ab)
[![tests](https://github.com/aksharabharath/evallab/actions/workflows/tests.yml/badge.svg)](https://github.com/aksharabharath/evallab/actions/workflows/tests.yml)
![license](https://img.shields.io/badge/license-MIT-94a3b8)

## Why EvalLab

Most ML projects stop at accuracy. EvalLab asks the harder questions:

- Are the predicted probabilities actually calibrated?
- Does the result hold across seeds?
- Which subgroups break?
- Is there train/test overlap or target leakage?
- What do permutation importance, SHAP, and feature ablation say?
- Does the image classifier survive blur, noise, brightness, and color shift?
- Did a new model change regress against the baseline?

EvalLab packages those checks into one consistent `report.json` contract plus a shareable HTML report.

## Product site

Open **[evallab-tau.vercel.app](https://evallab-tau.vercel.app/)** for the product overview, feature summary, CLI quickstart, CI workflow, and example gallery. The **Inspect report** modal lets visitors upload an EvalLab JSON report and view it locally in the browser — nothing is uploaded to a server.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install git+https://github.com/aksharabharath/evallab.git
```

Or clone for development:

```bash
git clone https://github.com/aksharabharath/evallab.git
cd evallab
pip install -e .
```

Optional extras:

```bash
pip install -e ".[explain]"   # SHAP
pip install -e ".[image]"     # PyTorch + Pillow
```

Generate a complete sample report in one command:

```bash
evallab demo
```

This writes:

- `evallab_demo_predictions.csv`
- `evallab_demo_report.html`
- `evallab_demo_report.json`

Open the HTML file in a browser, or load the JSON file into the **Inspect report** modal on the product site.

To generate a report from your own predictions:

```bash
evallab report \
  --input predictions.csv \
  --target y_true \
  --proba y_proba \
  --output evallab_report.html
```

## What you get

| Area | Checks |
|---|---|
| **Binary metrics** | accuracy, precision, recall, F1, ROC-AUC, average precision, log loss, confusion matrix |
| **Calibration** | Brier score, ECE, calibration bins, reliability diagram, bootstrap CI |
| **Stability** | per-seed metrics and mean/std/min/max summary |
| **Subgroups** | subgroup performance table + accuracy chart |
| **Leakage** | train/test overlap, duplicates, constant features, ID-like columns, near-perfect target correlation |
| **Interpretability** | permutation importance, optional SHAP, feature ablation |
| **Image robustness** | blur, noise, brightness, color shift at 5 severities + Grad-CAM hooks |
| **Multiclass** | macro/weighted F1, per-class metrics, top-label calibration, confusion matrix |
| **CI mode** | baseline comparison, threshold config, markdown summary, GitHub Action |
| **Local UI** | `evallab serve` serves HTML + raw JSON with the standard library |

## CLI

### Binary report with seeds and subgroups

```bash
evallab report \
  --input examples/exoplanet_predictions.csv \
  --target y_true \
  --proba y_proba \
  --seed-column seed \
  --subgroup-column subgroup \
  --output examples/exoplanet_report.html
```

### Multiclass report

```bash
evallab report \
  --input examples/multiclass_predictions.csv \
  --target y_true \
  --task multiclass \
  --proba-cols proba_0,proba_1,proba_2 \
  --output examples/multiclass_report.html
```

### Leakage checks

```bash
evallab check \
  --train-csv train.csv \
  --test-csv test.csv \
  --target is_gas_giant \
  --features st_teff,st_rad,st_met
```

### Interpretability

```bash
evallab explain \
  --train-csv train.csv \
  --target is_gas_giant \
  --model model.joblib \
  --output explain_report.json
```

### CI baseline comparison

```bash
evallab ci \
  --baseline examples/baselines/exoplanet_report.json \
  --candidate examples/exoplanet_report.json \
  --markdown evallab_ci.md \
  --output evallab_ci.json
```

Exits non-zero on metric drops, calibration drift, subgroup drops, or leakage warnings. Use `--config thresholds.json` to override thresholds and `--allow-leakage-warnings` to allow leakage warnings.

### Local report server

```bash
evallab serve --report examples/multiclass_report.json --port 8765
```

Open `http://127.0.0.1:8765/` for the HTML view or `/report.json` for raw JSON.

### Notebooks in Docker via papermill

```bash
evallab notebooks \
  --notebook-dir notebooks \
  --output-dir executed \
  --image quay.io/jupyter/scipy-notebook:latest
```

Use `--dry-run` to print the Docker commands without executing them.

## GitHub Action

The repo ships a composite action in [`action.yml`](action.yml). Example workflow: [`docs/github-action-example.yml`](docs/github-action-example.yml).

```yaml
- uses: aksharabharath/evallab@main
  with:
    baseline: baselines/report.json
    candidate: reports/report.json
    markdown: evallab_ci.md
    output: evallab_ci.json
```

## Examples

| Example | What it demonstrates |
|---|---|
| [`examples/exoplanet_demo.py`](examples/exoplanet_demo.py) | binary report, 3 seeds, stellar-radius subgroups, calibration warning |
| [`examples/exoplanet_phase2.py`](examples/exoplanet_phase2.py) | permutation importance, feature ablation, SHAP fallback, leakage checks |
| [`examples/pathmnist_robustness.py`](examples/pathmnist_robustness.py) | CNN training, corruption robustness, Grad-CAM overlay |
| [`examples/multiclass_demo.py`](examples/multiclass_demo.py) | 3-class Iris report with per-class metrics |
| [`web/`](web/) | static Vercel product site |

## Case study

See the [PathMNIST robustness case study](docs/case-study-pathmnist.md) for a concrete example: a small histology CNN that was blur-tolerant but collapsed under brightness and color shift.

![PathMNIST Grad-CAM overlay](docs/assets/pathmnist-gradcam.png)

Read the short reflection: [What I learned about model evaluation](docs/what-i-learned.md).

## Docs

- [Quick demo](docs/demo.md)
- [CLI reference](docs/cli.md)
- [Report schema](docs/report-schema.md)
- [GitHub Action example](docs/github-action-example.yml)
- [Release process](docs/release.md)
- [Roadmap](ROADMAP.md)
- [Changelog](CHANGELOG.md)

## Project layout

```text
evallab/
├── src/evallab/        # Python package: metrics, reports, robustness, CI, web server
├── tests/              # unit tests
├── examples/           # runnable examples + baseline reports
├── docs/               # product documentation
├── web/                # static Vercel product site (HTML/CSS)
├── action.yml          # GitHub composite action
└── .github/workflows/  # tests + release workflows
```

## Development

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

Current suite: **26 tests**. See the [tests workflow](https://github.com/aksharabharath/evallab/actions/workflows/tests.yml).

## Scope and limitations

- **Multiclass calibration is top-label only.** `top_label_brier` / `top_label_ece` (and backward-compatible `brier` / `ece` aliases) measure confidence on the argmax prediction, not the full multiclass Brier score over all class probabilities.
- **Multiclass ROC-AUC / average precision are not implemented yet** and are returned as `null`.
- **Image robustness is generic.** The suite covers blur, noise, brightness, and channel color shift. It is not a validated histology stain-shift or scanner-shift tool and should not be described as clinical validation.
- **`evallab notebooks` is optional/experimental.** Command construction and `--dry-run` are tested; full Docker execution is not validated in CI.
- Dependency ranges are intentionally broad for a library. See [docs/tested-environment.md](docs/tested-environment.md) for the versions used in the case study.

## Design principle

EvalLab is **report-first and local-first**. It should make it harder to overclaim and easier to see what a model actually learned.

## License

MIT © Akshara Bharath
