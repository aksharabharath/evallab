"""HTML report rendering for EvalLab."""

from __future__ import annotations

import html
from typing import Any

from .metrics import calibration_table


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        if value != value:  # NaN
            return "—"
        return f"{value:.{digits}f}"
    return html.escape(str(value))


def render_report(
    y_true: Any,
    y_proba: Any,
    metadata: dict[str, Any] | None = None,
    n_bins: int = 10,
) -> str:
    """Render a self-contained HTML evaluation report."""
    from .metrics import compute_binary_metrics

    metrics = compute_binary_metrics(y_true, y_proba)
    table = calibration_table(y_true, y_proba, n_bins=n_bins)
    meta = metadata or {}
    title = html.escape(str(meta.get("title", "EvalLab Report")))
    subtitle = html.escape(str(meta.get("subtitle", "Binary classification evaluation")))

    rows = []
    for b in table:
        rows.append(
            "<tr>"
            f"<td>{b['lower']:.1f}–{b['upper']:.1f}</td>"
            f"<td>{b['count']}</td>"
            f"<td>{_fmt(b['mean_predicted'])}</td>"
            f"<td>{_fmt(b['observed_positive_rate'])}</td>"
            "</tr>"
        )
    rows_html = "\n".join(rows)

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <style>
    :root {{ color-scheme: light dark; --bg: #0b1020; --card: #141a2e; --muted: #9aa4c0; --text: #eef2ff; --accent: #8ab4f8; --border: #27304a; }}
    @media (prefers-color-scheme: light) {{ :root {{ --bg: #f5f7fb; --card: #ffffff; --muted: #5b647a; --text: #121826; --accent: #2457c5; --border: #dfe4ef; }} }}
    body {{ margin: 0; padding: 32px; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif; background: var(--bg); color: var(--text); }}
    main {{ max-width: 980px; margin: 0 auto; }}
    h1 {{ margin: 0 0 4px; font-size: 30px; }}
    p.sub {{ margin: 0 0 24px; color: var(--muted); }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-bottom: 24px; }}
    .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }}
    .label {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .06em; }}
    .value {{ font-size: 24px; font-weight: 650; margin-top: 6px; }}
    table {{ width: 100%; border-collapse: collapse; background: var(--card); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: right; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: .06em; }}
    tr:last-child td {{ border-bottom: none; }}
    .note {{ margin-top: 18px; color: var(--muted); font-size: 13px; line-height: 1.5; }}
    code {{ background: rgba(127,127,127,.18); padding: 2px 5px; border-radius: 5px; }}
  </style>
</head>
<body>
<main>
  <h1>{title}</h1>
  <p class="sub">{subtitle}</p>

  <section class="grid">
    <div class="card"><div class="label">Accuracy</div><div class="value">{_fmt(metrics['accuracy'])}</div></div>
    <div class="card"><div class="label">F1</div><div class="value">{_fmt(metrics['f1'])}</div></div>
    <div class="card"><div class="label">ROC-AUC</div><div class="value">{_fmt(metrics['roc_auc'])}</div></div>
    <div class="card"><div class="label">Brier</div><div class="value">{_fmt(metrics['brier'])}</div></div>
    <div class="card"><div class="label">ECE</div><div class="value">{_fmt(metrics['ece'])}</div></div>
    <div class="card"><div class="label">N</div><div class="value">{metrics['n']}</div></div>
  </section>

  <h2>Calibration</h2>
  <table>
    <thead><tr><th>Probability bin</th><th>Count</th><th>Mean predicted</th><th>Observed positive rate</th></tr></thead>
    <tbody>
{rows_html}
    </tbody>
  </table>

  <p class="note">
    Brier score 95% bootstrap CI: <code>{_fmt(metrics['brier_ci']['low'])} – {_fmt(metrics['brier_ci']['high'])}</code>.
    Confusion matrix: TN={metrics['confusion_matrix']['tn']}, FP={metrics['confusion_matrix']['fp']},
    FN={metrics['confusion_matrix']['fn']}, TP={metrics['confusion_matrix']['tp']}.
    Calibration and uncertainty should be interpreted alongside subgroup performance and robustness checks.
  </p>
</main>
</body>
</html>
"""
