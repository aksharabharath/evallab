# Security

EvalLab is local-first and does not require a hosted account.

## Reporting a vulnerability

Please open a private security advisory on GitHub or contact the maintainer directly rather than filing a public issue.

## Data handling

- `evallab report`, `evallab check`, `evallab explain`, and `evallab serve` run locally.
- The static web demo in `web/` parses uploaded files in the browser; it does not upload them to a server.
- Example datasets and baselines are synthetic or public benchmark data.
- Do not commit secrets, private datasets, API keys, or student records.
