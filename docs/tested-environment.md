# Tested environment

EvalLab uses library-style version ranges in `pyproject.toml` for compatibility. The v1.0.0/v1.0.1 case study and test suite were exercised with:

| Component | Tested version |
|---|---|
| Python | 3.14.6 |
| NumPy | 2.5.1 |
| pandas | 3.0.3 |
| scikit-learn | 1.9.0 |
| SciPy | 1.18.0 |
| PyTorch | 2.16.0 |
| Pillow | 12.3.0 |
| joblib | 1.5.3 |
| Jinja2 | 3.1.6 |

For exact reproduction of the PathMNIST demo, pin these versions or build a lockfile from a working environment. The package itself keeps broader ranges so it can be installed in standard ML environments.
