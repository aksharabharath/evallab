# Contributing

Thanks for improving EvalLab.

## Development setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[image,explain]"
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Pull requests

- Keep changes focused and include tests for new behavior.
- Update `README.md` or `docs/` when user-facing commands or report fields change.
- Preserve the strict-JSON report contract; bump `schema_version` when adding required fields.
- Run the full test suite before opening a PR.

## Good first areas

- More calibration diagnostics
- Additional image corruption types
- Better CI threshold presets
- Report UI improvements in `web/`
- Documentation examples for new datasets
