# EvalLab CLI reference

## `evallab report`

Generate an HTML + JSON report from a predictions CSV.

Binary:

```bash
evallab report --input predictions.csv --target y_true --proba y_proba --output report.html
```

Multiclass:

```bash
evallab report \
  --input predictions.csv \
  --target y_true \
  --task multiclass \
  --proba-cols proba_0,proba_1,proba_2 \
  --output report.html
```

Useful flags:

- `--seed-column` — multiple model seeds
- `--subgroup-column` — subgroup performance table/chart
- `--train-csv` / `--test-csv` / `--leakage-target` — leakage checks
- `--json-output` — explicit JSON path
- `--bins` — calibration bins
- `--threshold` — binary classification threshold

## `evallab check`

Check train/test overlap and simple leakage risks.

```bash
evallab check --train-csv train.csv --test-csv test.csv --target is_gas_giant
```

## `evallab explain`

Compute permutation importance and optional SHAP summary for a joblib-saved model.

```bash
evallab explain --train-csv train.csv --target y --model model.joblib
```

Install SHAP support with `pip install -e ".[explain]"`.

## `evallab ci`

Compare a candidate report against a baseline and fail on regressions.

```bash
evallab ci --baseline baselines/report.json --candidate reports/report.json \
  --markdown evallab_ci.md --output evallab_ci.json
```

## `evallab notebooks` (optional / experimental)

Run notebooks in Docker via papermill. Command construction and `--dry-run` are tested; full Docker execution is not validated in CI.

```bash
evallab notebooks --notebook-dir notebooks --output-dir executed
```

Use `--dry-run` to print commands without running Docker.

## `evallab serve`

Serve a saved report as a local HTML page.

```bash
evallab serve --report report.json --port 8765
```

Open `http://127.0.0.1:8765/` for HTML or `/report.json` for the raw payload.
