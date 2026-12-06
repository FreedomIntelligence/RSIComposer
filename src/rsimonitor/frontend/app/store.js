/** Client state and the sync loop. Every view reads from here; nothing here writes to the server. */
import {reactive, shallowRef} from 'vue';
import {t} from './i18n.js';
import {ago} from './format.js';
import {ALERT_MS, IDLE_PERCENT} from './model.js';

export const VIEWS = ['board', 'metrics', 'logs', 'compare'];
// A nested run is addressed as <parent>~<job>, one ~<job> per level (see rsimonitor.server.run_path).
const RUN_ID = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}(~[0-9a-f]{32}){0,3}$/;
const POLL_MS = 2500, TIMEOUT_MS = 8000, MAX_COMPARE = 6;

export const store = reactive({
  view: 'board',
  runs: [],
  runId: '',
  error: null,          // {key, params}, translated at render time
  syncedAt: 0,          // Date.now() of the last successful sync
  now: Date.now(),      // ticks every second for live timers
  selectedId: '',       // operation shown in the receipt panel; empty follows the newest
  compareIds: [],
  theme: 'auto',
  hoverId: '',          // operation under the pointer, shared by the lanes and the feed
  notify: false,        // desktop notification when a live run ends
  help: false,          // keyboard shortcut sheet
});
/** Snapshots are large and replaced wholesale, so they stay out of deep reactivity. */
export const snapshot = shallowRef(null);
export const compared = shallowRef(new Map());

const cache = new Map();  // url -> {etag, data}; the server answers 304 for unchanged snapshots
let controller = null, timer = null, revision = 0;

async function request(path, signal) {
  const known = cache.get(path);
  const response = await fetch(path, {signal, cache: 'no-store', headers: known ? {'If-None-Match': known.etag} : {}});
  if (response.status === 304 && known) return known.data;
  if (!response.ok) throw Object.assign(new Error('同步失败（HTTP {p0}）'), {params: {p0: response.status}});
  const data = await response.json(), etag = response.headers.get('ETag');
  if (etag) cache.set(path, {etag, data}); else cache.delete(path);
  return data;
}
const runUrl = id => `/api/runs/${encodeURIComponent(id)}`;
const valid = (value, id) => value?.schema_version === 1 && value.run_id === id;
const LIVE = new Set(['running', 'starting', 'waiting']);
const started = row => Date.parse(row.started_at) || 0;

/** The run a nested run belongs to, or '' for a top-level run. */
export const parentId = id => id.includes('~') ? id.slice(0, id.lastIndexOf('~')) : '';
/** The nested runs directly under a run, in the order they started. */
export function childrenOf(runs, id) {
  return runs.filter(row => parentId(row.run_id) === id).sort((a, b) => started(a) - started(b) || a.run_id.localeCompare(b.run_id));
}
/** A nested run's objective is its method's generic one, so it is named by its place under its parent. */
export function runName(runs, run) {
  if (!run) return '';
  const parent = parentId(run.run_id);
  if (!parent) return run.experiment_name || run.run_id;
  return t('子运行 {p0}', {p0: childrenOf(runs, parent).findIndex(row => row.run_id === run.run_id) + 1});
}
/** Live runs first, then the most recently started. */
export function orderedRuns(runs) {
  return [...runs].sort((a, b) => (LIVE.has(b.status) - LIVE.has(a.status)) || started(b) - started(a) || a.run_id.localeCompare(b.run_id));
}

export async function refresh() {
  clearTimeout(timer);
  controller?.abort();
  const own = controller = new AbortController(), current = ++revision;
  const timeout = setTimeout(() => own.abort(), TIMEOUT_MS);
  const active = () => controller === own && current === revision;
  try {
    const list = await request('/api/runs', own.signal);
    if (!active()) return;
    if (!Array.isArray(list.runs)) throw new Error('实验清单格式无效');
    store.runs = list.runs.filter(row => row && RUN_ID.test(row.run_id));
    announce(store.runs);
    if (!store.runs.some(row => row.run_id === store.runId)) {
      store.runId = orderedRuns(store.runs.filter(row => !parentId(row.run_id)))[0]?.run_id || '';
      store.selectedId = '';
    }
    const id = store.runId;
    const next = id ? await request(runUrl(id), own.signal) : null;
    if (!active()) return;
    if (next && !valid(next, id)) throw new Error('快照与当前实验 ID 不匹配');
    if (snapshot.value !== next) snapshot.value = next;
    store.compareIds = store.compareIds.filter(other => store.runs.some(row => row.run_id === other));
    if (store.view === 'compare') {
      const ids = store.compareIds;
      const results = await Promise.allSettled(ids.map(other => request(runUrl(other), own.signal)));
      if (!active()) return;
      compared.value = new Map(results.flatMap((result, i) =>
        result.status === 'fulfilled' && valid(result.value, ids[i]) ? [[ids[i], result.value]] : []));
    }
    store.error = null;
    store.syncedAt = Date.now();
  } catch (error) {
    if (active()) store.error = own.signal.aborted ? {key: '同步超时，正在重试'} : {key: error.message, params: error.params};
  } finally {
    clearTimeout(timeout);
    if (controller === own) {
      controller = null;
      if (!document.hidden) timer = setTimeout(refresh, POLL_MS);
    }
  }
}

// Remember each run's last status so a live run that ends is announced once; a live run that stops
// changing, or whose GPUs stay idle, is announced once per episode (the run list carries the latest GPU reading).
const lastStatus = new Map(), idleSince = new Map(), told = new Set();
const STALLED = '没有新事件', IDLE = 'GPU 空闲';
const tag = (run, kind) => run.run_id + '\u0000' + kind;
function notify(run, kind, body) {
  const key = tag(run, kind);
  if (told.has(key)) return;
  told.add(key);
  try { new Notification(`${run.experiment_name || run.run_id} · ${t(kind)}`, {body, tag: key}); } catch { /* Notifications are optional. */ }
}
function announce(runs) {
  const now = Date.now();
  for (const run of runs) {
    if (parentId(run.run_id)) continue;  // nested runs end as part of their parent; one alert per experiment
    const before = lastStatus.get(run.run_id), live = LIVE.has(run.status);
    lastStatus.set(run.run_id, run.status);
    if (store.notify && before && LIVE.has(before) && !live) {
      try {
        new Notification(`${run.experiment_name || run.run_id} · ${run.status}`,
          {body: run.summary?.trend?.length ? `${run.summary.primary_metric}: ${Number(run.summary.trend.at(-1).toFixed(3))}` : '', tag: run.run_id});
      } catch { /* Notifications are optional. */ }
    }
    const quiet = now - Date.parse(run.updated_at);
    if (!(live && quiet > ALERT_MS)) told.delete(tag(run, STALLED));
    else if (store.notify) notify(run, STALLED, t('{p0} 没有新事件', {p0: ago(quiet)}));
    const gpus = run.summary?.devices || [];
    if (live && gpus.length && gpus.every(gpu => gpu.utilization_percent < IDLE_PERCENT)) {
      if (!idleSince.has(run.run_id)) idleSince.set(run.run_id, now);
      if (store.notify && now - idleSince.get(run.run_id) >= ALERT_MS) notify(run, IDLE, t('GPU 已空闲 {p0}', {p0: ago(now - idleSince.get(run.run_id))}));
    } else {
      idleSince.delete(run.run_id);
      told.delete(tag(run, IDLE));
    }
  }
}
export async function toggleNotify() {
  if (store.notify) { store.notify = false; return; }
  if (!('Notification' in window)) return;
  const permission = Notification.permission === 'granted' ? 'granted' : await Notification.requestPermission();
  store.notify = permission === 'granted';
  try { localStorage.setItem('rsimonitor.notify', String(store.notify)); } catch { /* optional */ }
}

function writeLocation() {
  const url = new URL(location.href);
  if (store.runId) url.searchParams.set('run', store.runId); else url.searchParams.delete('run');
  if (store.compareIds.length) url.searchParams.set('compare', store.compareIds.join(',')); else url.searchParams.delete('compare');
  url.hash = store.view;
  history.replaceState(null, '', url);
}
export function selectRun(id) {
  if (!store.runs.some(row => row.run_id === id) || id === store.runId) return;
  store.runId = id;
  store.selectedId = '';
  snapshot.value = null;
  if (store.view === 'compare') store.view = 'board';
  writeLocation();
  refresh();
}
export function setView(view) {
  if (!VIEWS.includes(view) || view === store.view) return;
  store.view = view;
  writeLocation();
  window.scrollTo(0, 0);
  if (view === 'compare') refresh();
}
export function toggleCompare(id) {
  const has = store.compareIds.includes(id);
  if (!has && store.compareIds.length >= MAX_COMPARE) return false;
  store.compareIds = has ? store.compareIds.filter(other => other !== id) : [...store.compareIds, id];
  writeLocation();
  if (store.view === 'compare') refresh();
  return true;
}
/** Open one operation on the board, e.g. from a log line. */
export function openOperation(id) {
  store.selectedId = id;
  setView('board');
}
export function setTheme(theme) {
  store.theme = theme;
  if (theme === 'auto') delete document.documentElement.dataset.theme; else document.documentElement.dataset.theme = theme;
  try { localStorage.setItem('rsimonitor.theme', theme); } catch { /* Storage is optional. */ }
}

export function start() {
  const params = new URLSearchParams(location.search);
  const requested = params.get('run');
  if (requested && RUN_ID.test(requested)) store.runId = requested;
  store.compareIds = [...new Set((params.get('compare') || '').split(',').filter(id => RUN_ID.test(id)))].slice(0, MAX_COMPARE);
  const hash = location.hash.slice(1);
  if (VIEWS.includes(hash)) store.view = hash;
  try { const saved = localStorage.getItem('rsimonitor.theme'); if (['light', 'dark'].includes(saved)) setTheme(saved); } catch { /* optional */ }
  try { store.notify = localStorage.getItem('rsimonitor.notify') === 'true' && Notification.permission === 'granted'; } catch { /* optional */ }
  addEventListener('hashchange', () => {
    const view = location.hash.slice(1);
    if (VIEWS.includes(view) && view !== store.view) { store.view = view; if (view === 'compare') refresh(); }
  });
  document.addEventListener('visibilitychange', () => { if (document.hidden) clearTimeout(timer); else refresh(); });
  setInterval(() => { store.now = Date.now(); }, 1000);
  refresh();
}
