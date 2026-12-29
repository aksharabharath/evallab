const state = { report: null, filename: '' };
const reportPanel = document.getElementById('reportPanel');
const fileInput = document.getElementById('fileInput');
const dropzone = document.getElementById('dropzone');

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
    metricCard('Brier', m.brier),
    metricCard('ECE', m.ece),
    metricCard('N', m.n, (v) => String(v ?? '—')),
  ].join('');
  const calRows = (payload.calibration || []).map((b) => [`${fmt(b.lower, 1)}–${fmt(b.upper, 1)}`, b.count, fmt(b.mean_predicted), fmt(b.observed_positive_rate)]);
  const cal = calRows.length ? table(['Probability bin', 'Count', 'Mean predicted', 'Observed positive rate'], calRows) : '';
  const badges = [badge(`schema ${payload.schema_version || '—'}`), badge(payload.task || 'binary'), badge(`n=${m.n ?? '—'}`)];
  if (payload.warnings && payload.warnings.length) badges.push(badge(`${payload.warnings.length} warning${payload.warnings.length === 1 ? '' : 's'}`, 'warn'));
  return `<div class="report-head"><div><h3>${esc(title)}</h3><p>${esc(subtitle)}</p><div class="badges">${badges.join('')}</div></div><button class="btn btn-secondary btn-small" onclick="downloadReport()">Download JSON</button></div>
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
  return `<div class="report-head"><div><h3>Image Robustness Report</h3><p>Corruption suite: blur, noise, brightness, color shift</p><div class="badges">${badge(`schema ${payload.schema_version || '—'}`)}${badge(`${summary.n_conditions || 0} conditions`)}</div></div><button class="btn btn-secondary btn-small" onclick="downloadReport()">Download JSON</button></div>
    <div class="metric-grid">${cards}</div>
    <div class="panel-block"><h4>Worst condition</h4><p class="small-muted">${esc(worst)}</p></div>
    <div class="panel-block"><h4>Corruption results</h4>${table(['Corruption', 'Severity', 'Accuracy', 'Macro-F1', 'Accuracy Δ', 'Mean confidence'], rows)}</div>`;
}

function renderCI(payload) {
  const pass = Boolean(payload.passed);
  const rows = (payload.checks || []).map((c) => [esc(c.name), fmt(c.baseline), fmt(c.candidate), fmt(c.delta), fmt(c.threshold), c.passed ? '✅' : '❌']);
  return `<div class="report-head"><div><h3>EvalLab CI — ${pass ? 'PASS' : 'FAIL'}</h3><p>${payload.summary ? `${payload.summary.n_passed}/${payload.summary.n_checks} checks passed` : ''}</p><div class="badges">${badge(pass ? 'passed' : 'failed', pass ? 'good' : 'bad')}</div></div><button class="btn btn-secondary btn-small" onclick="downloadReport()">Download JSON</button></div>
    <div class="panel-block"><h4>Checks</h4>${table(['Check', 'Baseline', 'Candidate', 'Delta', 'Threshold', 'Status'], rows)}</div>`;
}

function renderReport(payload) {
  state.report = payload;
  window.__lastReport = payload;
  if (payload.corruptions && payload.clean) {
    reportPanel.innerHTML = renderRobustness(payload);
  } else if (payload.checks && Object.prototype.hasOwnProperty.call(payload, 'passed')) {
    reportPanel.innerHTML = renderCI(payload);
  } else if (payload.metrics) {
    reportPanel.innerHTML = renderEvaluation(payload);
  } else {
    reportPanel.innerHTML = `<div class="error">Unrecognized report shape. Expected an EvalLab evaluation report, image robustness report, or CI result.</div>`;
  }
}

window.downloadReport = function () {
  if (!state.report) return;
  const blob = new Blob([JSON.stringify(state.report, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = state.filename || 'evallab_report.json';
  a.click();
  URL.revokeObjectURL(url);
};

async function loadSample(name) {
  try {
    const response = await fetch(`data/${name}`);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const payload = await response.json();
    state.filename = name;
    renderReport(payload);
    document.getElementById('demo').scrollIntoView({ behavior: 'smooth', block: 'start' });
  } catch (err) {
    reportPanel.innerHTML = `<div class="error">Could not load ${esc(name)}: ${esc(err.message)}</div>`;
  }
}

function parseCSV(text) {
  const lines = text.trim().split(/\r?\n/).filter((l) => l.trim().length);
  if (!lines.length) return [];
  return lines.map((line) => {
    const out = [];
    let cur = '', inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        if (inQuotes && line[i + 1] === '"') { cur += '"'; i++; }
        else inQuotes = !inQuotes;
      } else if (ch === ',' && !inQuotes) { out.push(cur.trim()); cur = ''; }
      else cur += ch;
    }
    out.push(cur.trim());
    return out;
  });
}

function calibrationBins(y, p, nBins = 10) {
  const bins = Array.from({ length: nBins }, (_, i) => ({
    lower: i / nBins, upper: (i + 1) / nBins, count: 0, sumP: 0, sumY: 0,
  }));
  for (let i = 0; i < y.length; i++) {
    const idx = Math.min(nBins - 1, Math.max(0, Math.floor(p[i] * nBins)));
    bins[idx].count += 1; bins[idx].sumP += p[i]; bins[idx].sumY += y[i];
  }
  return bins.map((b) => ({
    lower: b.lower, upper: b.upper, count: b.count,
    mean_predicted: b.count ? b.sumP / b.count : null,
    observed_positive_rate: b.count ? b.sumY / b.count : null,
  }));
}

function binaryMetrics(y, p, threshold = 0.5) {
  const n = y.length;
  let tp = 0, fp = 0, fn = 0, tn = 0, brier = 0;
  for (let i = 0; i < n; i++) {
    const pred = p[i] >= threshold ? 1 : 0;
    if (pred === 1 && y[i] === 1) tp++;
    else if (pred === 1 && y[i] === 0) fp++;
    else if (pred === 0 && y[i] === 1) fn++;
    else tn++;
    brier += (p[i] - y[i]) ** 2;
  }
  const precision = tp + fp ? tp / (tp + fp) : 0;
  const recall = tp + fn ? tp / (tp + fn) : 0;
  const f1 = precision + recall ? 2 * precision * recall / (precision + recall) : 0;
  const accuracy = n ? (tp + tn) / n : 0;
  const calibration = calibrationBins(y, p, 10);
  const ece = calibration.reduce((acc, b) => b.count ? acc + (b.count / n) * Math.abs((b.mean_predicted ?? 0) - (b.observed_positive_rate ?? 0)) : acc, 0);
  const pos = p.filter((_, i) => y[i] === 1);
  const neg = p.filter((_, i) => y[i] === 0);
  let auc = null;
  if (pos.length && neg.length) {
    let wins = 0;
    for (const a of pos) for (const b of neg) wins += a > b ? 1 : a === b ? 0.5 : 0;
    auc = wins / (pos.length * neg.length);
  }
  const positiveRate = n ? y.reduce((a, b) => a + b, 0) / n : 0;
  const warnings = [];
  if (n < 100) warnings.push(`Small sample: n=${n}. Metrics have high uncertainty.`);
  if (positiveRate < 0.1 || positiveRate > 0.9) warnings.push(`Class imbalance: positive_rate=${positiveRate.toFixed(3)}. Check per-class metrics and calibration.`);
  if (ece > 0.1) warnings.push(`High calibration error: ECE=${ece.toFixed(3)}. Probabilities may be unreliable.`);
  return {
    schema_version: '0.2',
    metadata: { title: 'Browser CSV Report', subtitle: 'Binary classification — evaluated locally in your browser' },
    task: 'binary',
    metrics: { n, positive_rate: positiveRate, threshold, accuracy, precision, recall, f1, roc_auc: auc, average_precision: null, brier: n ? brier / n : 0, ece, confusion_matrix: { tn, fp, fn, tp } },
    calibration, per_class: null, seed_stability: null, subgroups: [], leakage: null, warnings,
  };
}

function multiclassMetrics(y, proba) {
  const n = y.length;
  const labels = [...new Set([...y, ...proba.map((row) => row.indexOf(Math.max(...row)))])].sort((a, b) => a - b);
  const preds = proba.map((row) => row.indexOf(Math.max(...row)));
  const cm = labels.map(() => labels.map(() => 0));
  const labelIndex = new Map(labels.map((l, i) => [l, i]));
  for (let i = 0; i < n; i++) cm[labelIndex.get(y[i])][labelIndex.get(preds[i])]++;
  let correct = 0, brier = 0, confidenceSum = 0;
  const conf = [], correctArr = [];
  for (let i = 0; i < n; i++) {
    if (preds[i] === y[i]) correct++;
    const c = Math.max(...proba[i]);
    conf.push(c); correctArr.push(preds[i] === y[i] ? 1 : 0);
    brier += (c - (preds[i] === y[i] ? 1 : 0)) ** 2;
    confidenceSum += c;
  }
  const perClass = labels.map((label) => {
    const idx = labelIndex.get(label);
    const tp = cm[idx][idx];
    const fp = cm.reduce((acc, row) => acc + row[idx], 0) - tp;
    const fn = cm[idx].reduce((acc, v) => acc + v, 0) - tp;
    const support = cm[idx].reduce((acc, v) => acc + v, 0);
    const precision = tp + fp ? tp / (tp + fp) : 0;
    const recall = tp + fn ? tp / (tp + fn) : 0;
    const f1 = precision + recall ? 2 * precision * recall / (precision + recall) : 0;
    return { label, precision, recall, f1, support };
  });
  const macroF1 = perClass.reduce((a, r) => a + r.f1, 0) / perClass.length;
  const weightedF1 = n ? perClass.reduce((a, r) => a + r.f1 * r.support, 0) / n : 0;
  const calibration = calibrationBins(correctArr, conf, 10);
  const ece = calibration.reduce((acc, b) => b.count ? acc + (b.count / n) * Math.abs((b.mean_predicted ?? 0) - (b.observed_positive_rate ?? 0)) : acc, 0);
  const warnings = [];
  if (n < 100) warnings.push(`Small sample: n=${n}. Metrics have high uncertainty.`);
  if (ece > 0.1) warnings.push(`High calibration error: ECE=${ece.toFixed(3)}. Probabilities may be unreliable.`);
  return {
    schema_version: '0.2',
    metadata: { title: 'Browser CSV Report', subtitle: 'Multiclass classification — evaluated locally in your browser' },
    task: 'multiclass',
    metrics: { n, n_classes: labels.length, labels, accuracy: n ? correct / n : 0, precision: perClass.reduce((a, r) => a + r.precision, 0) / perClass.length, recall: perClass.reduce((a, r) => a + r.recall, 0) / perClass.length, f1: macroF1, macro_f1: macroF1, weighted_f1: weightedF1, brier: n ? brier / n : 0, ece, roc_auc: null, average_precision: null, mean_confidence: n ? confidenceSum / n : 0, confusion_matrix: { labels, matrix: cm }, per_class: perClass },
    calibration, per_class: perClass, seed_stability: null, subgroups: [], leakage: null, warnings,
  };
}

function evaluateCSV(text) {
  const rows = parseCSV(text);
  if (rows.length < 3) throw new Error('CSV needs a header and at least two data rows.');
  const headers = rows[0];
  const data = rows.slice(1).filter((r) => r.length === headers.length && r.some((v) => v !== ''));
  const targetIdx = headers.findIndex((h) => ['y_true', 'target', 'label', 'actual'].includes(h.toLowerCase()));
  if (targetIdx < 0) throw new Error('Could not find target column (y_true, target, label, actual).');
  const y = data.map((r) => Number(r[targetIdx]));
  if (y.some((v) => Number.isNaN(v))) throw new Error('Target column contains non-numeric values.');

  const probaCols = headers.map((h, i) => ({ h, i })).filter(({ h }) => /^(proba_|p_|prob_|class_)/i.test(h));
  if (probaCols.length >= 2) {
    const proba = data.map((r) => probaCols.map(({ i }) => Number(r[i])));
    if (proba.some((row) => row.some((v) => Number.isNaN(v)))) throw new Error('Probability columns contain non-numeric values.');
    return multiclassMetrics(y, proba);
  }

  const probaIdx = headers.findIndex((h) => ['y_proba', 'proba', 'probability', 'score', 'pred_proba'].includes(h.toLowerCase()));
  if (probaIdx < 0) throw new Error('Could not find probability column (y_proba, proba, probability, score) or multiclass proba_* columns.');
  const p = data.map((r) => Number(r[probaIdx]));
  if (p.some((v) => Number.isNaN(v) || v < 0 || v > 1)) throw new Error('Probability column must contain numbers between 0 and 1.');
  return binaryMetrics(y, p);
}

async function handleFile(file) {
  if (!file) return;
  state.filename = file.name;
  const text = await file.text();
  try {
    if (file.name.toLowerCase().endsWith('.json')) {
      const payload = JSON.parse(text);
      renderReport(payload);
    } else if (file.name.toLowerCase().endsWith('.csv')) {
      renderReport(evaluateCSV(text));
    } else {
      throw new Error('Upload a .json report or .csv predictions file.');
    }
  } catch (err) {
    reportPanel.innerHTML = `<div class="error">${esc(err.message)}</div>`;
  }
}

document.querySelectorAll('[data-sample]').forEach((button) => {
  button.addEventListener('click', () => loadSample(button.dataset.sample));
});
document.getElementById('chooseFile').addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', (event) => handleFile(event.target.files[0]));
['dragenter', 'dragover'].forEach((evt) => dropzone.addEventListener(evt, (event) => { event.preventDefault(); dropzone.classList.add('dragover'); }));
['dragleave', 'drop'].forEach((evt) => dropzone.addEventListener(evt, (event) => { event.preventDefault(); dropzone.classList.remove('dragover'); }));
dropzone.addEventListener('drop', (event) => {
  const file = event.dataTransfer.files && event.dataTransfer.files[0];
  if (file) handleFile(file);
});

loadSample('exoplanet_report.json');
