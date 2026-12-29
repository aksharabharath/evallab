# Release process

1. Update the version in `pyproject.toml`.
2. Run the test suite locally:

   ```bash
   PYTHONPATH=src python -m unittest discover -s tests -v
   ```

3. Commit and push to `main`.
4. Tag a release:

   ```bash
   git tag v0.5.0
   git push origin v0.5.0
   ```

The `release` GitHub Actions workflow builds the sdist/wheel and uploads them as artifacts. On `v*` tags it publishes to PyPI via trusted publishing (configure the PyPI trusted publisher for this repository first).
