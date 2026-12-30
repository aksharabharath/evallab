const state = { report: null, filename: '' };
const modal = document.getElementById('viewerModal');
const output = document.getElementById('viewerOutput');
const fileInput = document.getElementById('viewerFile');
const drop = document.getElementById('viewerDrop');

function esc(value) {
  return String(value ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function fmt(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
  return Number(value).toFixed(digits);
}
function pct(value, digits = 1) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
  return `${(Number(value) * 100).toFixed(digits)}%`;
}
function badge(text, cls = '') { return `<span class="badge ${cls}">${esc(text)}</span>`; }
function metricCard(label, value, formatter = fmt) {
  return `<div class="metric-card"><div class="label">${esc(label)}</div><div class="value">${formatter(value)}</div></div>`;
}
function table(headers, rows) {
  const head = headers.map((h) => `<th>${esc(h)}</th>`).join('');
  const body = rows.map((row) => `<tr>${row.map((cell) => `<td>${cell}</td>`).join('')}</tr>`).join('');
  return `<div class="table-wrap"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}
function warningsBlock(warnings) {
  if (!warnings || !warnings.length) return '';
  return `<div class="panel-block"><h4>Warnings</h4><ul class="warnings">${warnings.map((w) => `<li>${esc(w)}</li>`).join('')}</ul></div>`;
}
function reliabilitySvg(calibration) {
  const pts = (calibration || []).filter((b) => b.count > 0 && b.mean_predicted != null && b.observed_positive_rate != null);
  if (!pts.length) return '';
  const W = 460, H = 250, pad = 42, pw = W - 2 * pad, ph = H - 2 * pad;
  const sx = (x) => pad + Number(x) * pw;
  const sy = (y) => H - pad - Number(y) * ph;
  const poly = pts.map((b) => `${sx(b.mean_predicted).toFixed(1)},${sy(b.observed_positive_rate).toFixed(1)}`).join(' ');
  const circles = pts.map((b) => `<circle cx="${sx(b.mean_predicted).toFixed(1)}" cy="${sy(b.observed_positive_rate).toFixed(1)}" r="4" fill="#7dd3fc"/>`).join('');
  return `<div class="chart"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Reliability diagram">
    <line x1="${pad}" y1="${H - pad}" x2="${W - pad}" y2="${pad}" stroke="#64748b" stroke-dasharray="4 4" stroke-width="1"/>
    <line x1="${pad}" y1="${H - pad}" x2="${W - pad}" y2="${H - pad}" stroke="#334155" stroke-width="1"/>
    <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${H - pad}" stroke="#334155" stroke-width="1"/>
    <polyline points="${poly}" fill="none" stroke="#7dd3fc" stroke-width="2.5"/>
    ${circles}
    <text x="${W / 2}" y="${H - 10}" text-anchor="middle" fill="#94a3b8" font-size="11">Mean predicted probability</text>
    <text x="12" y="${H / 2}" text-anchor="middle" fill="#94a3b8" font-size="11" transform="rotate(-90 12 ${H / 2})">Observed positive rate</text>
  </svg></div>`;
}
function subgroupChart(subgroups) {
  if (!subgroups || !subgroups.length) return '';
  const W = 560, H = 250, pad = 46, ph = H - 2 * pad;
  const n = subgroups.length, gap = 12, bw = Math.max(14, (W - 2 * pad - gap * (n - 1)) / n);
  let bars = '';
  subgroups.forEach((row, i) => {
    const acc = Math.max(0, Math.min(1, Number(row.accuracy) || 0));
    const h = acc * ph, x = pad + i * (bw + gap), y = H - pad - h;
    const label = esc(String(row.subgroup)).slice(0, 14);
    bars += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${h.toFixed(1)}" rx="4" fill="#7dd3fc"/>`;
    bars += `<text x="${(x + bw / 2).toFixed(1)}" y="${H - pad + 16}" text-anchor="middle" fill="#94a3b8" font-size="10">${label}</text>`;
    bars += `<text x="${(x + bw / 2).toFixed(1)}" y="${Math.max(12, y - 5).toFixed(1)}" text-anchor="middle" fill="#eef4ff" font-size="10">${acc.toFixed(2)}</text>`;
  });
  return `<div class="chart"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Subgroup accuracy chart">
    <line x1="${pad}" y1="${H - pad}" x2="${W - pad}" y2="${H - pad}" stroke="#334155"/>
    <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${H - pad}" stroke="#334155"/>
    ${bars}
    <text x="12" y="${H / 2}" text-anchor="middle" fill="#94a3b8" font-size="11" transform="rotate(-90 12 ${H / 2})">Accuracy</text>
  </svg></div>`;
}
function seedSection(stability) {
  if (!stability) return '';
  const per = stability.per_seed || [];
  const rows = per.map((r) => [esc(r.seed), r.n, fmt(r.accuracy), fmt(r.f1), fmt(r.brier), fmt(r.ece), fmt(r.roc_auc)]);
  const summary = stability.summary || {};
  const srows = ['accuracy', 'f1', 'brier', 'ece', 'roc_auc'].map((k) => {
    const s = summary[k] || {};
    return [esc(k), fmt(s.mean), fmt(s.std), fmt(s.min), fmt(s.max)];
  });
  return `<div class="panel-block"><h4>Seed stability</h4>${table(['Seed', 'N', 'Accuracy', 'F1', 'Brier', 'ECE', 'ROC-AUC'], rows)}${table(['Metric', 'Mean', 'Std', 'Min', 'Max'], srows)}</div>`;
}
function perClassSection(perClass) {
  if (!perClass || !perClass.length) return '';
  const rows = perClass.map((r) => [esc(r.label), fmt(r.precision), fmt(r.recall), fmt(r.f1), r.support]);
  return `<div class="panel-block"><h4>Per-class metrics</h4>${table(['Class', 'Precision', 'Recall', 'F1', 'Support'], rows)}</div>`;
}
function subgroupSection(subgroups) {
  if (!subgroups || !subgroups.length) return '';
  const rows = subgroups.map((r) => [esc(r.subgroup), r.n, fmt(r.accuracy), fmt(r.f1), fmt(r.brier), fmt(r.ece), fmt(r.roc_auc)]);
  return `<div class="panel-block"><h4>Subgroup performance</h4>${subgroupChart(subgroups)}${table(['Subgroup', 'N', 'Accuracy', 'F1', 'Brier', 'ECE', 'ROC-AUC'], rows)}</div>`;
}
function leakageSection(leakage) {
  if (!leakage) return '';
  const overlap = leakage.overlap || {};
  const cards = [
    metricCard('Train/test overlap', overlap.overlap_count ?? 0, (v) => String(v)),
    metricCard('Overlap rate', overlap.overlap_rate ?? 0, pct),
    metricCard('Train duplicates', overlap.train_duplicate_rows ?? 0, (v) => String(v)),
    metricCard('Test duplicates', overlap.test_duplicate_rows ?? 0, (v) => String(v)),
  ].join('');
  const warnings = leakage.warnings || [];
  return `<div class="panel-block"><h4>Leakage & dataset hygiene</h4><div class="metric-grid">${cards}</div>${warnings.length ? `<ul class="warnings">${warnings.map((w) => `<li>${esc(w)}</li>`).join('')}</ul>` : '<p class="small-muted">No leakage warnings.</p>'}</div>`;
}

function renderEvaluation(payload) {
  const m = payload.metrics || {};
  const meta = payload.metadata || {};
  const title = meta.title || 'EvalLab Report';
  const subtitle = meta.subtitle || `${payload.task || 'binary'} classification evaluation`;
  const cards = [
    metricCard('Accuracy', m.accuracy),
    metricCard('F1', m.f1),
    metricCard('ROC-AUC', m.roc_auc),
    metricCard(payload.task === 'multiclass' ? 'Top-label Brier' : 'Brier', payload.task === 'multiclass' ? (m.top_label_brier ?? m.brier) : m.brier),
    metricCard(payload.task === 'multiclass' ? 'Top-label ECE' : 'ECE', payload.task === 'multiclass' ? (m.top_label_ece ?? m.ece) : m.ece),
    metricCard('N', m.n, (v) => String(v ?? '—')),
  ].join('');
  const calRows = (payload.calibration || []).map((b) => [`${fmt(b.lower, 1)}–${fmt(b.upper, 1)}`, b.count, fmt(b.mean_predicted), fmt(b.observed_positive_rate)]);
  const cal = calRows.length ? table(['Probability bin', 'Count', 'Mean predicted', 'Observed positive rate'], calRows) : '';
  const badges = [badge(`schema ${payload.schema_version || '—'}`), badge(payload.task || 'binary'), badge(`n=${m.n ?? '—'}`)];
  if (payload.warnings && payload.warnings.length) badges.push(badge(`${payload.warnings.length} warning${payload.warnings.length === 1 ? '' : 's'}`, 'warn'));
  return `<div class="report-head"><div><h3>${esc(title)}</h3><p>${esc(subtitle)}</p><div class="badges">${badges.join('')}</div></div><button class="btn btn-secondary btn-small" type="button" id="downloadReport">Download JSON</button></div>
    <div class="metric-grid">${cards}</div>
    ${warningsBlock(payload.warnings)}
    ${cal ? `<div class="panel-block"><h4>Calibration</h4>${cal}${reliabilitySvg(payload.calibration)}</div>` : ''}
    ${perClassSection(payload.per_class)}
    ${seedSection(payload.seed_stability)}
    ${subgroupSection(payload.subgroups)}
    ${leakageSection(payload.leakage)}`;
}

function renderRobustness(payload) {
  const clean = payload.clean || {};
  const summary = payload.summary || {};
  const cards = [
    metricCard('Clean accuracy', clean.accuracy),
    metricCard('Clean macro-F1', clean.macro_f1),
    metricCard('Mean corrupted accuracy', summary.mean_accuracy),
    metricCard('Mean accuracy delta', summary.mean_accuracy_delta),
  ].join('');
  const rows = (payload.corruptions || []).map((r) => [esc(r.corruption), r.severity, fmt(r.accuracy), fmt(r.macro_f1), fmt(r.accuracy_delta), fmt(r.mean_confidence)]);
  const worst = summary.worst_condition ? `${summary.worst_condition.corruption} @ severity ${summary.worst_condition.severity} (accuracy ${fmt(summary.worst_condition.accuracy)})` : '—';
  return `<div class="report-head"><div><h3>Image Robustness Report</h3><p>Corruption suite: blur, noise, brightness, color shift</p><div class="badges">${badge(`schema ${payload.schema_version || '—'}`)}${badge(`${summary.n_conditions || 0} conditions`)}</div></div><button class="btn btn-secondary btn-small" type="button" id="downloadReport">Download JSON</button></div>
    <div class="metric-grid">${cards}</div>
    <div class="panel-block"><h4>Worst condition</h4><p class="small-muted">${esc(worst)}</p></div>
    <div class="panel-block"><h4>Corruption results</h4>${table(['Corruption', 'Severity', 'Accuracy', 'Macro-F1', 'Accuracy Δ', 'Mean confidence'], rows)}</div>`;
}

function renderCI(payload) {
  const pass = Boolean(payload.passed);
  const rows = (payload.checks || []).map((c) => [esc(c.name), fmt(c.baseline), fmt(c.candidate), fmt(c.delta), fmt(c.threshold), c.passed ? '✅' : '❌']);
  return `<div class="report-head"><div><h3>EvalLab CI — ${pass ? 'PASS' : 'FAIL'}</h3><p>${payload.summary ? `${payload.summary.n_passed}/${payload.summary.n_checks} checks passed` : ''}</p><div class="badges">${badge(pass ? 'passed' : 'failed', pass ? 'good' : 'bad')}</div></div><button class="btn btn-secondary btn-small" type="button" id="downloadReport">Download JSON</button></div>
    <div class="panel-block"><h4>Checks</h4>${table(['Check', 'Baseline', 'Candidate', 'Delta', 'Threshold', 'Status'], rows)}</div>`;
}

function renderReport(payload) {
  state.report = payload;
  if (payload.corruptions && payload.clean) {
    output.innerHTML = renderRobustness(payload);
  } else if (payload.checks && Object.prototype.hasOwnProperty.call(payload, 'passed')) {
    output.innerHTML = renderCI(payload);
  } else if (payload.metrics) {
    output.innerHTML = renderEvaluation(payload);
  } else {
    output.innerHTML = `<div class="error">Unrecognized report shape. Expected an EvalLab evaluation report, image robustness report, or CI result.</div>`;
  }
  const button = document.getElementById('downloadReport');
  if (button) button.addEventListener('click', downloadReport);
}

function downloadReport() {
  if (!state.report) return;
  const blob = new Blob([JSON.stringify(state.report, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = state.filename || 'evallab_report.json';
  a.click();
  URL.revokeObjectURL(url);
}

function openViewer() {
  modal.classList.add('open');
  modal.setAttribute('aria-hidden', 'false');
  document.body.style.overflow = 'hidden';
}
function closeViewer() {
  modal.classList.remove('open');
  modal.setAttribute('aria-hidden', 'true');
  document.body.style.overflow = '';
}

async function handleFile(file) {
  if (!file) return;
  state.filename = file.name;
  if (!file.name.toLowerCase().endsWith('.json')) {
    output.innerHTML = `<div class="error">Upload a .json report file generated by EvalLab.</div>`;
    return;
  }
  try {
    const text = await file.text();
    renderReport(JSON.parse(text));
  } catch (err) {
    output.innerHTML = `<div class="error">Could not parse JSON: ${esc(err.message)}</div>`;
  }
}

document.getElementById('openViewer').addEventListener('click', openViewer);
document.getElementById('openViewerHero').addEventListener('click', openViewer);
document.getElementById('closeViewer').addEventListener('click', closeViewer);
document.querySelectorAll('[data-close-viewer]').forEach((el) => el.addEventListener('click', closeViewer));
document.getElementById('chooseReport').addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', (event) => handleFile(event.target.files[0]));
['dragenter', 'dragover'].forEach((evt) => drop.addEventListener(evt, (event) => { event.preventDefault(); drop.classList.add('dragover'); }));
['dragleave', 'drop'].forEach((evt) => drop.addEventListener(evt, (event) => { event.preventDefault(); drop.classList.remove('dragover'); }));
drop.addEventListener('drop', (event) => {
  const file = event.dataTransfer.files && event.dataTransfer.files[0];
  if (file) handleFile(file);
});
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && modal.classList.contains('open')) closeViewer();
});
