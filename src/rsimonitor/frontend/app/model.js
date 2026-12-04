/** Turn one public snapshot into what the views draw. Pure functions; older snapshots without
 *  `actor`, `controller_decisions` or `budget` still work, with those facts marked as derived. */

const rows = value => Array.isArray(value) ? value.filter(row => row && typeof row === 'object') : [];
const time = iso => { const value = Date.parse(iso); return Number.isFinite(value) ? value : null; };
const LIVE = new Set(['running', 'starting', 'waiting', 'pending']);
export const SEALED_PHASE = 'host_finish';

export function operationsOf(snap) {
  let round = null;
  // Older producers recorded a Controller wait (e.g. on its own inference) as an operation named `waiting`
  // that never closes; it is a decision, already shown in the Controller lane, not an operation.
  return rows(snap.decisions).filter(row => typeof row.operation === 'string' && !(row.operation === 'waiting' && !row.call_id && !row.actor))
    .map((row, order) => ({row, order}))
    .sort((a, b) => (time(a.row.started_at) ?? 0) - (time(b.row.started_at) ?? 0) || a.order - b.order)
    .map(({row}, index) => {
      const alias = row.operation.includes('.') ? row.operation.split('.')[0] : row.operation;
      const host = row.actor ? row.actor === 'host' : row.phase === SEALED_PHASE || alias === 'host';
      const lab = row.lab || (alias !== 'host' ? alias : null);
      if (Number.isFinite(row.round)) round = row.round;
      return {...row, phaseRound: round, id: row.call_id || row.decision_id, index, alias, lab, actor: host ? 'host' : 'lab',
        lane: host ? 'host' : 'lab:' + lab, name: row.operation.slice(row.operation.indexOf('.') + 1),
        sealed: row.phase === SEALED_PHASE, live: LIVE.has(row.status),
        start: time(row.started_at), end: time(row.finished_at)};
    });
}

/** Controller decisions: reported by the Host when present, else rebuilt from operation rows. */
export function decisionsOf(snap, ops) {
  const reported = rows(snap.controller_decisions).filter(row => typeof row.decision_id === 'string');
  if (reported.length) return {derived: false, list: reported.map(row => ({...row, at: time(row.timestamp)}))};
  const map = new Map();
  for (const op of ops) {
    if (op.actor === 'host' && op.sealed) continue;
    const known = map.get(op.decision_id);
    if (known) known.call_ids.push(op.id);
    else map.set(op.decision_id, {decision_id: op.decision_id, kind: 'invoke', reason: op.reason, call_ids: [op.id], at: op.start});
  }
  return {derived: true, list: [...map.values()]};
}

function primaryOf(snap, evals) {
  const facts = rows(snap.observation_events).filter(event => event.kind === 'host.evaluated');
  const declared = facts.map(event => event.fields?.primary_metric).find(name => typeof name === 'string');
  const direction = facts.map(event => event.fields?.direction).find(Boolean);
  const keys = evals.flatMap(ev => Object.keys(ev.metrics || {}));
  const name = declared && keys.includes(declared) ? declared : keys.includes('accuracy') ? 'accuracy'
    : keys.find(key => /accuracy|score|pass/.test(key)) || keys[0] || null;
  return {name, lower: direction === 'minimize' || direction === 'lower'};
}

export function evaluationsOf(snap, ops) {
  const byId = new Map(ops.map(op => [op.id, op]));
  const versionOf = new Map(), actions = new Map();
  for (const version of rows(snap.versions)) for (const id of version.evaluation_ids || []) versionOf.set(id, version);
  for (const selection of rows(snap.version_selections)) actions.set(selection.version_id, selection.action);
  const scorer = new Map(rows(snap.observation_events).filter(event => event.kind === 'host.evaluated')
    .map(event => [event.call_id, event.fields || {}]));
  const evals = rows(snap.evaluations).map((ev, order) => {
    const id = ev.call_id || ev.evaluation_id, op = byId.get(id), metrics = ev.metrics || {};
    const version = versionOf.get(ev.evaluation_id);
    return {...ev, id, order, op, metrics, sealed: op ? op.sealed : false, split: ev.split || op?.split || null,
      version, action: version ? actions.get(version.version_id) || null : null, fact: scorer.get(ev.call_id) || null};
  });
  const primary = primaryOf(snap, evals);
  const pick = (metrics, suffix) => metrics[suffix] ?? metrics[Object.keys(metrics).find(key => key.endsWith('_' + suffix))];
  for (const ev of evals) {
    ev.value = primary.name ? ev.metrics[primary.name] : undefined;
    ev.correct = pick(ev.metrics, 'correct');
    ev.count = pick(ev.metrics, 'count');
  }
  return {evals, primary};
}

export function budgetOf(snap, decisions) {
  const steps = snap.budget?.decision_steps;
  const calls = snap.budget?.model_calls || (Number.isInteger(snap.resources?.model_calls_attempted)
    ? {attempted: snap.resources.model_calls_attempted, limit: snap.resources.model_call_limit ?? null} : null);
  return {
    steps: steps ? {...steps, derived: false} : {used: decisions.list.length, limit: snap.config?.max_decision_steps ?? null, derived: true},
    calls,
  };
}

/** Lanes in a fixed order: Controller, then the Host only when it ran something, then each Lab. */
export function lanesOf(ops) {
  return ['controller', ...(ops.some(op => op.actor === 'host') ? ['host'] : []),
    ...new Set(ops.filter(op => op.actor === 'lab').map(op => op.lane))];
}

export function derive(snap) {
  const ops = operationsOf(snap);
  const decisions = decisionsOf(snap, ops);
  const {evals, primary} = evaluationsOf(snap, ops);
  const start = time(snap.started_at);
  const ends = [time(snap.updated_at), ...ops.map(op => op.end ?? op.start)].filter(Number.isFinite);
  return {snap, ops, byId: new Map(ops.map(op => [op.id, op])), decisions, evals, primary,
    budget: budgetOf(snap, decisions), lanes: lanesOf(ops), start, end: Math.max(start ?? 0, ...ends),
    failed: ops.filter(op => op.status === 'failed').length, live: LIVE.has(snap.status)};
}

/** Best, first and latest scores on one split; sealed (Host-run) evaluations are separate. */
export function resultSummary(view, split = 'dev') {
  const list = view.evals.filter(ev => !ev.sealed && ev.split === split && Number.isFinite(ev.value));
  const better = (a, b) => view.primary.lower ? b.value < a.value : b.value > a.value;
  return {
    first: list[0] || null, last: list.at(-1) || null,
    best: list.reduce((best, ev) => !best || better(best, ev) ? ev : best, null),
    sealed: view.evals.filter(ev => ev.sealed && Number.isFinite(ev.value)),
    count: list.length,
  };
}

/** Running best on one split, as a step series: the score the run could stand on after each evaluation. */
export function bestSoFar(view, split) {
  let best = null;
  return view.evals.filter(ev => !ev.sealed && Number.isFinite(ev.value)).map((ev, i) => {
    if (ev.split === split && (best === null || (view.primary.lower ? ev.value < best : ev.value > best))) best = ev.value;
    return best === null ? null : {x: i + 1, y: best};
  }).filter(Boolean);
}

/** Operations that failed, newest first. */
export function failures(view) {
  return view.ops.filter(op => op.status === 'failed').reverse();
}

/** The split used for selection: dev when present, else whichever split has most evaluations. */
export function selectionSplit(view) {
  const counts = new Map();
  for (const ev of view.evals) if (!ev.sealed && Number.isFinite(ev.value)) counts.set(ev.split, (counts.get(ev.split) || 0) + 1);
  if (counts.has('dev')) return 'dev';
  return [...counts].sort((a, b) => b[1] - a[1])[0]?.[0] ?? null;
}

/** Metric points grouped by name, then by reported series (GPU, worker, ...). */
export function metricGroups(snap) {
  const byName = new Map();
  rows(snap.metric_points).forEach((point, order) => {
    if (typeof point.metric !== 'string' || !Number.isFinite(point.value)) return;
    if (!byName.has(point.metric)) byName.set(point.metric, []);
    byName.get(point.metric).push({...point, order});
  });
  return byName;
}
export function namespaceOf(metric) {
  return metric.includes('/') ? metric.slice(0, metric.lastIndexOf('/')) : '';
}

/** Producer log lines are machine text ("<op> · started"); views translate the known suffixes. */
export function logText(message, t) {
  const match = /^(.*) · (started|completed|failed|cancelled|unknown)$/.exec(message || '');
  if (match) return `${match[1]} · ${t({started: '开始', completed: '完成', failed: '失败', cancelled: '已取消', unknown: '未知'}[match[2]])}`;
  const old = /^(.*) · 开始$/.exec(message || '');
  return old ? `${old[1]} · ${t('开始')}` : message;
}

/** The latest Controller reason that names what the run is doing. */
export function latestReason(view) {
  for (let i = view.decisions.list.length - 1; i >= 0; i--) {
    const reason = view.decisions.list[i].reason;
    if (typeof reason === 'string' && reason.trim()) return reason.trim();
  }
  const op = view.ops.findLast(item => typeof item.reason === 'string' && item.reason.trim());
  return op ? op.reason.trim() : '';
}

/** A metric name with its round-like segment folded: "train/round-2/loss" becomes family "train/round-STAR/loss" (STAR is a literal asterisk), member "round-2".
 *  Rounds of one method then share a chart with one line each. */
const ROUND_SEGMENT = /(^|\/)((?:round|iter|iteration|epoch|term|generation|gen)[-_]?)(\d+)(?=\/|$)/i;
export function metricFamily(name) {
  const match = ROUND_SEGMENT.exec(name);
  if (!match) return {family: name, member: ''};
  return {family: name.slice(0, match.index) + match[1] + match[2] + '*' + name.slice(match.index + match[0].length),
    member: match[2] + match[3], order: Number(match[3])};
}

/** Short name of a Host-run sealed evaluation from its label: initial vs selected, else the label itself. */
export function sealedName(ev, index, t) {
  const label = String(ev.label || ev.op?.label || '');
  if (/initial|baseline|seed/i.test(label)) return t('初始');
  if (/selected|final|best|chosen/i.test(label)) return t('选中');
  return label || String(index + 1);
}

/** GPU telemetry of the run's own devices: samples are [elapsed_seconds, utilization %, memory used MiB, power W]. */
export function devicesOf(snap) {
  const block = snap.devices;
  const gpus = (Array.isArray(block?.gpus) ? block.gpus : []).filter(gpu => Array.isArray(gpu.samples) && gpu.samples.length);
  return gpus.length ? {interval: block.interval_seconds || 30, source: block.source, gpus} : null;
}

/** Utilization and memory over a window of the run clock (seconds); null bounds mean open. Averages over samples. */
export function deviceWindow(devices, from = null, to = null) {
  if (!devices) return null;
  let util = 0, n = 0, used = 0, total = 0, peak = 0;
  for (const gpu of devices.gpus) {
    const inside = gpu.samples.filter(([t]) => (from === null || t >= from) && (to === null || t <= to));
    for (const [, u, m] of inside) { util += u; n += 1; peak = Math.max(peak, m); }
    const last = inside.at(-1);
    if (last) { used += last[2]; total += gpu.memory_total_mib || 0; }
  }
  return n ? {util: util / n, samples: n, usedMiB: used, totalMiB: total, peakMiB: peak, gpus: devices.gpus.length} : null;
}

/** A live run deserves a look when nothing changed for this long, or when its GPUs stayed idle this long. */
export const ALERT_MS = 10 * 60 * 1000, IDLE_PERCENT = 5;

/** Seconds every GPU of the run has stayed below IDLE_PERCENT up to its latest reading (0 when any is busy). */
export function idleSeconds(devices) {
  if (!devices) return 0;
  let since = -Infinity, latest = -Infinity;
  for (const gpu of devices.gpus) {
    const samples = gpu.samples;
    let i = samples.length - 1;
    if (!(samples[i][1] < IDLE_PERCENT)) return 0;
    while (i > 0 && samples[i - 1][1] < IDLE_PERCENT) i -= 1;
    since = Math.max(since, samples[i][0]);
    latest = Math.max(latest, samples.at(-1)[0]);
  }
  return Math.max(0, latest - since);
}

/** The window of one operation on the run clock. */
export function operationWindow(view, op) {
  if (!op?.start || !view.start) return null;
  const end = op.end ?? (view.live ? Date.now() : view.end);
  return [(op.start - view.start) / 1000, (end - view.start) / 1000];
}
