"""HTML report rendering for EvalLab."""

from __future__ import annotations

import html
from typing import Any

from .evaluate import build_report_from_arrays, build_report_from_dataframe


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        if value != value:  # NaN
            return "—"
        return f"{value:.{digits}f}"
    return html.escape(str(value))


def _metric_card(label: str, value: Any) -> str:
    return (
        '<div class="card">'
        f'<div class="label">{html.escape(label)}</div>'
        f'<div class="value">{_fmt(value)}</div>'
        "</div>"
    )


def _seed_section(payload: dict[str, Any]) -> str:
    stability = payload.get("seed_stability")
    if not stability:
        return ""
    rows = []
    for row in stability["per_seed"]:
        rows.append(
            "<tr>"
            f"<td>{html.escape(row['seed'])}</td>"
            f"<td>{row['n']}</td>"
            f"<td>{_fmt(row['accuracy'])}</td>"
            f"<td>{_fmt(row['f1'])}</td>"
            f"<td>{_fmt(row['brier'])}</td>"
            f"<td>{_fmt(row['ece'])}</td>"
            f"<td>{_fmt(row['roc_auc'])}</td>"
            "</tr>"
        )
    summary_rows = []
    for key in ("accuracy", "f1", "brier", "ece", "roc_auc"):
        s = stability["summary"][key]
        summary_rows.append(
            "<tr>"
            f"<td>{html.escape(key)}</td>"
            f"<td>{_fmt(s['mean'])}</td>"
            f"<td>{_fmt(s['std'])}</td>"
            f"<td>{_fmt(s['min'])}</td>"
            f"<td>{_fmt(s['max'])}</td>"
            "</tr>"
        )
    return f"""
  <h2>Seed stability</h2>
  <p class="note">Primary metrics use seed <code>{html.escape(str(payload.get('metadata', {}).get('primary_seed', '—')))}</code>. The table below shows every seed separately.</p>
  <table>
    <thead><tr><th>Seed</th><th>N</th><th>Accuracy</th><th>F1</th><th>Brier</th><th>ECE</th><th>ROC-AUC</th></tr></thead>
    <tbody>
{''.join(rows)}
    </tbody>
  </table>
  <table style="margin-top: 14px;">
    <thead><tr><th>Metric</th><th>Mean</th><th>Std</th><th>Min</th><th>Max</th></tr></thead>
    <tbody>
{''.join(summary_rows)}
    </tbody>
  </table>
"""


def _subgroup_section(payload: dict[str, Any]) -> str:
    subgroups = payload.get("subgroups") or []
    if not subgroups:
        return ""
    rows = []
    for row in subgroups:
        rows.append(
            "<tr>"
            f"<td>{html.escape(row['subgroup'])}</td>"
            f"<td>{row['n']}</td>"
            f"<td>{_fmt(row['positive_rate'])}</td>"
            f"<td>{_fmt(row['accuracy'])}</td>"
            f"<td>{_fmt(row['f1'])}</td>"
            f"<td>{_fmt(row['brier'])}</td>"
            f"<td>{_fmt(row['ece'])}</td>"
            f"<td>{_fmt(row['roc_auc'])}</td>"
            "</tr>"
        )
    return f"""
  <h2>Subgroup performance</h2>
  {_subgroup_chart(payload)}
  <table>
    <thead><tr><th>Subgroup</th><th>N</th><th>Positive rate</th><th>Accuracy</th><th>F1</th><th>Brier</th><th>ECE</th><th>ROC-AUC</th></tr></thead>
    <tbody>
{''.join(rows)}
    </tbody>
  </table>
"""


def _per_class_section(payload: dict[str, Any]) -> str:
    rows = payload.get("per_class") or []
    if not rows:
        return ""
    body = "".join(
        "<tr>"
        f"<td>{html.escape(str(r['label']))}</td>"
        f"<td>{_fmt(r['precision'])}</td>"
        f"<td>{_fmt(r['recall'])}</td>"
        f"<td>{_fmt(r['f1'])}</td>"
        f"<td>{r['support']}</td>"
        "</tr>"
        for r in rows
    )
    return f"""
  <h2>Per-class metrics</h2>
  <table>
    <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead>
    <tbody>{body}</tbody>
  </table>
"""


def _subgroup_chart(payload: dict[str, Any]) -> str:
    subgroups = payload.get("subgroups") or []
    if not subgroups:
        return ""
    width, height, pad = 520, 240, 44
    plot_h = height - 2 * pad
    n = len(subgroups)
    gap = 10
    bar_w = max(12, (width - 2 * pad - gap * (n - 1)) / max(n, 1))
    bars = []
    for i, row in enumerate(subgroups):
        acc = max(0.0, min(1.0, float(row.get("accuracy") or 0.0)))
        h = acc * plot_h
        x = pad + i * (bar_w + gap)
        y = height - pad - h
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" rx="4" fill="var(--accent)" />')
        label = html.escape(str(row.get("subgroup")))[:16]
        bars.append(f'<text x="{x + bar_w / 2:.1f}" y="{height - pad + 16}" text-anchor="middle" fill="var(--muted)" font-size="10">{label}</text>')
        bars.append(f'<text x="{x + bar_w / 2:.1f}" y="{max(12, y - 5):.1f}" text-anchor="middle" fill="var(--text)" font-size="10">{acc:.2f}</text>')
    return f"""
  <div class="chart">
    <svg viewBox="0 0 {width} {height}" role="img" aria-label="Subgroup accuracy chart">
      <line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{height - pad}" stroke="var(--border)" stroke-width="1" />
      <line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height - pad}" stroke="var(--border)" stroke-width="1" />
      {''.join(bars)}
      <text x="12" y="{height / 2:.1f}" text-anchor="middle" fill="var(--muted)" font-size="11" transform="rotate(-90 12 {height / 2:.1f})">Accuracy</text>
    </svg>
  </div>
"""


def _warnings_section(payload: dict[str, Any]) -> str:
    warnings = payload.get("warnings") or []
    if not warnings:
        return ""
    items = "".join(f"<li>{html.escape(w)}</li>" for w in warnings)
    return f"""
  <h2>Warnings</h2>
  <ul class="warnings">
{items}
  </ul>
"""


def _leakage_section(payload: dict[str, Any]) -> str:
    leakage = payload.get("leakage")
    if not leakage:
        return ""
    overlap = leakage.get("overlap") or {}
    warnings = leakage.get("warnings") or []
    warning_html = "".join(f"<li>{html.escape(w)}</li>" for w in warnings)
    return f"""
  <h2>Leakage &amp; dataset hygiene</h2>
  <section class="grid">
    <div class="card"><div class="label">Train/test overlap</div><div class="value">{overlap.get('overlap_count', 0)}</div></div>
    <div class="card"><div class="label">Overlap rate</div><div class="value">{_fmt(overlap.get('overlap_rate', 0.0))}</div></div>
    <div class="card"><div class="label">Train duplicates</div><div class="value">{overlap.get('train_duplicate_rows', 0)}</div></div>
    <div class="card"><div class="label">Test duplicates</div><div class="value">{overlap.get('test_duplicate_rows', 0)}</div></div>
  </section>
  <ul class="warnings">
{warning_html or '<li>No leakage warnings.</li>'}
  </ul>
"""


def _reliability_svg(payload: dict[str, Any]) -> str:
    calibration = [
        b for b in (payload.get("calibration") or [])
        if b.get("count", 0) > 0 and b.get("mean_predicted") is not None and b.get("observed_positive_rate") is not None
    ]
    if not calibration:
        return ""
    width, height, pad = 420, 240, 38
    plot_w, plot_h = width - 2 * pad, height - 2 * pad

    def sx(x: float) -> float:
        return pad + float(x) * plot_w

    def sy(y: float) -> float:
        return height - pad - float(y) * plot_h

    points = " ".join(
        f"{sx(b['mean_predicted']):.1f},{sy(b['observed_positive_rate']):.1f}"
        for b in calibration
    )
    circles = "".join(
        f'<circle cx="{sx(b["mean_predicted"]):.1f}" cy="{sy(b["observed_positive_rate"]):.1f}" r="4" fill="var(--accent)" />'
        for b in calibration
    )
    return f"""
  <div class="chart">
    <svg viewBox="0 0 {width} {height}" role="img" aria-label="Reliability diagram">
      <line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{pad}" stroke="var(--muted)" stroke-dasharray="4 4" stroke-width="1" />
      <line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{height - pad}" stroke="var(--border)" stroke-width="1" />
      <line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height - pad}" stroke="var(--border)" stroke-width="1" />
      <polyline points="{points}" fill="none" stroke="var(--accent)" stroke-width="2.5" />
      {circles}
      <text x="{width / 2:.1f}" y="{height - 8}" text-anchor="middle" fill="var(--muted)" font-size="11">Mean predicted probability</text>
      <text x="12" y="{height / 2:.1f}" text-anchor="middle" fill="var(--muted)" font-size="11" transform="rotate(-90 12 {height / 2:.1f})">Observed positive rate</text>
    </svg>
  </div>
"""


def render_report_from_payload(payload: dict[str, Any]) -> str:
    """Render a self-contained HTML report from an EvalLab report payload."""
    metrics = payload["metrics"]
    meta = payload.get("metadata") or {}
    title = html.escape(str(meta.get("title", "EvalLab Report")))
    subtitle = html.escape(str(meta.get("subtitle", "Binary classification evaluation")))
    calibration = payload.get("calibration") or []

    rows = []
    for b in calibration:
        rows.append(
            "<tr>"
            f"<td>{b['lower']:.1f}–{b['upper']:.1f}</td>"
            f"<td>{b['count']}</td>"
            f"<td>{_fmt(b['mean_predicted'])}</td>"
            f"<td>{_fmt(b['observed_positive_rate'])}</td>"
            "</tr>"
        )
    rows_html = "\n".join(rows)
    brier_ci = metrics.get("brier_ci") or {}
    cm = metrics.get("confusion_matrix") or {}
    is_multiclass = payload.get("task") == "multiclass"
    brier_label = "Top-label Brier" if is_multiclass else "Brier"
    ece_label = "Top-label ECE" if is_multiclass else "ECE"
    brier_value = metrics.get("top_label_brier", metrics.get("brier")) if is_multiclass else metrics.get("brier")
    ece_value = metrics.get("top_label_ece", metrics.get("ece")) if is_multiclass else metrics.get("ece")
    cards = "".join(
        [
            _metric_card("Accuracy", metrics.get("accuracy")),
            _metric_card("F1", metrics.get("f1")),
            _metric_card("ROC-AUC", metrics.get("roc_auc")),
            _metric_card(brier_label, brier_value),
            _metric_card(ece_label, ece_value),
            _metric_card("N", metrics.get("n")),
        ]
    )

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
    main {{ max-width: 1080px; margin: 0 auto; }}
    h1 {{ margin: 0 0 4px; font-size: 30px; }}
    h2 {{ margin-top: 28px; }}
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
    .warnings {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 18px 14px 34px; }}
    .warnings li {{ margin: 6px 0; }}
    code {{ background: rgba(127,127,127,.18); padding: 2px 5px; border-radius: 5px; }}
    .chart {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 12px; margin-top: 14px; }}
    .chart svg {{ width: 100%; max-width: 520px; display: block; margin: 0 auto; }}
  </style>
</head>
<body>
<main>
  <h1>{title}</h1>
  <p class="sub">{subtitle}</p>

  <section class="grid">
    {cards}
  </section>

  {_warnings_section(payload)}

  <h2>Calibration</h2>
  <table>
    <thead><tr><th>Probability bin</th><th>Count</th><th>Mean predicted</th><th>Observed positive rate</th></tr></thead>
    <tbody>
{rows_html}
    </tbody>
  </table>
  {_reliability_svg(payload)}
  {_per_class_section(payload)}

  <p class="note">
    Brier score 95% bootstrap CI: <code>{_fmt(brier_ci.get('low'))} – {_fmt(brier_ci.get('high'))}</code>.
    {('Confusion matrix: TN=' + str(cm.get('tn')) + ', FP=' + str(cm.get('fp')) + ', FN=' + str(cm.get('fn')) + ', TP=' + str(cm.get('tp')) + '.') if 'tn' in cm else 'Confusion matrix: see per-class metrics above.'}
    Calibration and uncertainty should be interpreted alongside subgroup performance and robustness checks.
    Report schema: <code>{html.escape(str(payload.get('schema_version', '—')))}</code>.
  </p>

  {_seed_section(payload)}
  {_subgroup_section(payload)}
  {_leakage_section(payload)}
</main>
</body>
</html>
"""


def render_report(
    y_true: Any,
    y_proba: Any,
    metadata: dict[str, Any] | None = None,
    n_bins: int = 10,
    threshold: float = 0.5,
) -> str:
    """Render an HTML evaluation report from raw arrays."""
    payload = build_report_from_arrays(y_true, y_proba, metadata=metadata, n_bins=n_bins, threshold=threshold)
    return render_report_from_payload(payload)


def render_image_robustness_report(payload: dict[str, Any]) -> str:
    """Render a simple HTML report for an image robustness payload."""
    clean = payload.get("clean") or {}
    rows = payload.get("corruptions") or []
    summary = payload.get("summary") or {}
    table_rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(r['corruption']))}</td>"
        f"<td>{r['severity']}</td>"
        f"<td>{_fmt(r['accuracy'])}</td>"
        f"<td>{_fmt(r['macro_f1'])}</td>"
        f"<td>{_fmt(r['accuracy_delta'])}</td>"
        f"<td>{_fmt(r['mean_confidence'])}</td>"
        "</tr>"
        for r in rows
    )
    worst = summary.get("worst_condition")
    worst_text = "—" if not worst else f"{worst['corruption']} @ severity {worst['severity']} (accuracy {_fmt(worst['accuracy'])})"
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>EvalLab Image Robustness Report</title>
  <style>
    body {{ margin: 0; padding: 32px; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif; background: #0b1020; color: #eef2ff; }}
    main {{ max-width: 980px; margin: 0 auto; }}
    h1 {{ margin: 0 0 6px; }}
    p {{ color: #9aa4c0; }}
    table {{ width: 100%; border-collapse: collapse; background: #141a2e; border: 1px solid #27304a; border-radius: 12px; overflow: hidden; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #27304a; text-align: right; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ color: #9aa4c0; font-size: 12px; text-transform: uppercase; letter-spacing: .06em; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin: 18px 0; }}
    .card {{ background: #141a2e; border: 1px solid #27304a; border-radius: 12px; padding: 14px 16px; }}
    .label {{ color: #9aa4c0; font-size: 12px; text-transform: uppercase; letter-spacing: .06em; }}
    .value {{ font-size: 22px; font-weight: 650; margin-top: 6px; }}
  </style>
</head>
<body>
<main>
  <h1>Image Robustness Report</h1>
  <p>Schema {html.escape(str(payload.get('schema_version', '—')))} · corruption suite: blur, noise, brightness, color shift</p>
  <section class="grid">
    <div class="card"><div class="label">Clean accuracy</div><div class="value">{_fmt(clean.get('accuracy'))}</div></div>
    <div class="card"><div class="label">Clean macro-F1</div><div class="value">{_fmt(clean.get('macro_f1'))}</div></div>
    <div class="card"><div class="label">Mean corrupted accuracy</div><div class="value">{_fmt(summary.get('mean_accuracy'))}</div></div>
    <div class="card"><div class="label">Mean accuracy delta</div><div class="value">{_fmt(summary.get('mean_accuracy_delta'))}</div></div>
  </section>
  <p>Worst condition: {html.escape(worst_text)}</p>
  <table>
    <thead><tr><th>Corruption</th><th>Severity</th><th>Accuracy</th><th>Macro-F1</th><th>Accuracy Δ</th><th>Mean confidence</th></tr></thead>
    <tbody>{table_rows}</tbody>
  </table>
</main>
</body>
</html>
"""
