# Release process

EvalLab publishes GitHub Releases immediately and also supports optional **PyPI trusted publishing** through GitHub Actions OIDC. No PyPI API token is stored in the repository.

## One-time PyPI setup

On PyPI, open [Account → Publishing](https://pypi.org/manage/account/publishing/) and add a **pending trusted publisher** for the `evallab` project:

| Field | Value |
|---|---|
| PyPI project name | `evallab` |
| Owner | `aksharabharath` |
| Repository name | `evallab` |
| Workflow name | `release.yml` |
| Environment name | *(leave blank)* |

The workflow must be named `release.yml` and live at `.github/workflows/release.yml` on the default branch.

## Release

1. Update the version in `pyproject.toml`.
2. Update `CHANGELOG.md`.
3. Run tests locally:

   ```bash
   PYTHONPATH=src python -m unittest discover -s tests -v
   ```

4. Commit and push to `main`.
5. Tag the release:

   ```bash
   git tag v0.5.0
   git push origin v0.5.0
   ```

The `release` workflow builds the sdist/wheel, attaches them to the GitHub Release, and then attempts PyPI trusted publishing. The GitHub Release works even if PyPI trusted publishing has not been configured yet.
