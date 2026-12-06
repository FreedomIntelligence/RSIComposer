<template>
  <aside v-if="op" ref="panel" :class="['card', 'receipt', {flash}]" :aria-label="t('回执详情')" tabindex="-1">
    <header>
      <h2>{{ op.operation }}</h2><StatusPill :status="op.status" />
      <span class="space"></span>
      <span class="note num">#{{ op.index + 1 }} · {{ elapsed }}</span>
      <button v-if="pinned" type="button" class="link" @click="emit('select', '')">{{ t('跟随最新') }}</button>
    </header>
    <div class="body">
      <ol class="flow">
        <li :class="op.actor === 'host' ? 'host' : 'ctrl'">
          <h3>{{ op.actor === 'host' ? t('发起方') : t('决策') }}</h3>
          <template v-if="op.sealed">
            <span class="who host">Host</span>{{ t('封存集终评') }}<Tip :text="t('Controller 结束后，Host 按 Lab 声明的终评计划运行封存集评测。结果只进入报告，不回到 Controller。')" />
          </template>
          <template v-else>
            <span class="who ctrl">Controller</span><span v-if="decision?.kind" class="mono faint">{{ decision.kind }}</span>
            <span v-if="decision?.controller_version" class="mono faint version" :title="decision.controller_version"> · {{ decision.controller_version }}</span>
            <p v-if="reason" class="prose">{{ reason }}</p>
            <p v-else class="gap">{{ t('这个 Controller 没有上报决策理由') }}</p>
            <div v-if="siblings.length" class="siblings">
              <span class="faint small">{{ t('同一决策还发起了') }}</span>
              <button v-for="other in siblings" :key="other.id" type="button" class="chip" @click="emit('select', other.id)">#{{ other.index + 1 }} {{ other.operation }}</button>
            </div>
          </template>
        </li>
        <li class="host">
          <h3>{{ t('调用') }}<Tip :text="t('Controller 的调用先经 Host 授权、记账和路由，再交给 Lab 执行。这里只显示公开参数。')" /></h3>
          <dl v-if="args.length" class="kv"><template v-for="[key, value] in args" :key="key"><dt>{{ key }}</dt><dd>{{ value }}</dd></template></dl>
          <p v-else class="faint small">{{ t('没有公开参数') }}</p>
        </li>
        <li class="lab">
          <h3>{{ op.actor === 'host' && !op.lab ? t('结果') : t('回执 · {p0} Lab', {p0: op.lab}) }}</h3>
          <p v-if="op.error" class="prose bad">{{ op.error }}</p>
          <p v-else-if="op.feedback_summary" class="prose">{{ op.feedback_summary }}</p>
          <p v-else class="faint small">{{ op.live ? t('运行中，还没有回执') : t('回执没有摘要') }}</p>
          <p v-if="ev?.fact?.scorer" class="mono faint">scorer {{ ev.fact.scorer }}</p>
          <button v-if="child" type="button" class="link open-child" @click="selectRun(child.run_id)">{{ t('打开{p0}', {p0: runName(store.runs, child)}) }} ›</button>
        </li>
      </ol>
      <section v-if="op.live && Number.isFinite(op.total_steps)" class="progress">
        <h3>{{ t('进度') }}</h3>
        <div class="meter"><i :style="{width: Math.min(100, (op.step || 0) / op.total_steps * 100) + '%'}"></i></div>
        <span class="num small">{{ op.step || 0 }} / {{ op.total_steps }}</span>
      </section>
      <section v-if="devices" class="gpu">
        <h3>{{ t('GPU（此操作期间）') }}</h3>
        <p v-if="during" class="num">{{ t('平均利用率 {p0}% · 显存峰值 {p1} GB · {p2} 个采样', {p0: Math.round(during.util), p1: Math.round(during.peakMiB / 1024), p2: during.samples}) }}</p>
        <p v-else class="faint small">{{ t('操作太短，期间没有采样') }}</p>
      </section>
      <section v-if="curves.length" class="curves">
        <h3>{{ op.live ? t('进度') : t('过程曲线') }}</h3>
        <div v-for="curve in curves" :key="curve.name" class="curve">
          <div class="curve-head"><span class="mono">{{ curve.short }}</span><b class="num">{{ metricText(curve.name, curve.last) }}</b>
            <span v-if="Number.isFinite(curve.step)" class="faint small">{{ t('第 {p0} 步', {p0: curve.step}) }}</span></div>
          <LineChart :series="curve.series" :height="96" :direct-labels="false" :zoomable="false" :y-format="metricFormat(curve.name)"
            :x-title="x => curve.stepped ? t('第 {p0} 步', {p0: x}) : t('第 {p0} 个观测', {p0: x})" :label="curve.name" integer-x />
        </div>
      </section>
      <section v-if="metrics.length">
        <h3>{{ t('指标') }}</h3>
        <dl class="kv"><template v-for="[key, value] in metrics" :key="key"><dt class="mono">{{ key }}</dt><dd>{{ metricText(key, value) }}</dd></template></dl>
      </section>
      <section v-if="events.length">
        <h3>{{ t('方法事件') }}</h3>
        <ul class="events">
          <li v-for="event in events" :key="event.event_id"><span class="mono">{{ event.kind }}</span>
            <span v-for="[key, value] in fieldsOf(event)" :key="key" class="field"><span class="faint">{{ key }}</span> {{ value }}</span></li>
        </ul>
      </section>
      <section v-if="samples.length">
        <h3>{{ t('样本') }} <span class="faint">{{ samples.length > SHOWN ? t('前 {p0} / 共 {p1} 条', {p0: SHOWN, p1: samples.length}) : samples.length }}</span></h3>
        <table class="samples">
          <thead><tr><th>id</th><th>{{ t('结果') }}</th><th>{{ t('预测') }}</th><th>{{ t('答案') }}</th></tr></thead>
          <tbody><tr v-for="sample in samples.slice(0, SHOWN)" :key="sample.id">
            <td class="mono">{{ sample.id }}</td>
            <td :class="sample.correct ? 'good' : sample.correct === false ? 'bad' : 'faint'">{{ sample.correct ? t('✓ 对') : sample.correct === false ? t('✗ 错') : '—' }}</td>
            <td class="mono">{{ sample.predicted ?? '' }}</td><td class="mono">{{ sample.expected ?? '' }}</td></tr></tbody>
        </table>
      </section>
      <section v-if="artifacts.length">
        <h3>{{ t('产物') }}</h3>
        <div class="tagset"><span v-for="artifact in artifacts" :key="artifact.artifact_id" :title="artifact.artifact_id">{{ artifact.kind }}</span></div>
      </section>
      <section v-if="logs.length">
        <h3>{{ t('日志') }}</h3>
        <pre class="loglines">{{ logs.map(line => clock(line.timestamp) + '  ' + logText(line.message, t)).join('\n') }}</pre>
      </section>
      <details class="ids"><summary>{{ t('技术标识') }}</summary>
        <dl class="kv"><dt>call_id</dt><dd>{{ op.call_id || '—' }}</dd><dt>decision_id</dt><dd>{{ op.decision_id }}</dd>
          <template v-if="op.job_id"><dt>job_id</dt><dd>{{ op.job_id }}</dd></template></dl>
      </details>
    </div>
  </aside>
</template>
<script setup>
import {computed, ref} from 'vue';
import StatusPill from './StatusPill.vue';
import LineChart from './LineChart.vue';
import Tip from './Tip.vue';
import {t} from '../app/i18n.js';
import {clock, duration, metricFormat, metricText} from '../app/format.js';
import {deviceWindow, devicesOf, logText, operationWindow} from '../app/model.js';
import {runName, selectRun, store} from '../app/store.js';
const props = defineProps({view: {type: Object, required: true}, selected: {type: String, default: ''}});
const emit = defineEmits(['select']);
const SHOWN = 12;
const panel = ref(null), flash = ref(false);
let flashTimer;
function reveal() {
  const el = panel.value;
  if (!el) return;
  const rect = el.getBoundingClientRect(), top = 52 + 8;
  if (rect.top < top || rect.top > innerHeight - 120) el.scrollIntoView({behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start'});
  el.focus({preventScroll: true});
  flash.value = false;
  requestAnimationFrame(() => { flash.value = true; clearTimeout(flashTimer); flashTimer = setTimeout(() => { flash.value = false; }, 1200); });
}
defineExpose({reveal});
const pinned = computed(() => Boolean(props.selected && props.view.byId.has(props.selected)));
const op = computed(() => props.view.byId.get(props.selected) || props.view.ops.at(-1) || null);
const ev = computed(() => props.view.evals.find(item => item.id === op.value?.id));
const decision = computed(() => props.view.decisions.list.find(item => item.decision_id === op.value?.decision_id));
const reason = computed(() => [decision.value?.reason, op.value?.reason].find(text => typeof text === 'string' && text.trim())?.trim() || '');
const siblings = computed(() => props.view.ops.filter(other => other.decision_id === op.value?.decision_id && other.id !== op.value?.id));
const args = computed(() => ['split', 'model', 'round', 'label'].filter(key => op.value?.[key] !== undefined && op.value?.[key] !== null).map(key => [key, op.value[key]]));
/** Metrics this operation logged over time (e.g. training loss by step): its live progress. Loss first, at most four. */
const curves = computed(() => {
  const id = op.value?.call_id;
  if (!id) return [];
  const byName = new Map();
  for (const point of props.view.snap.metric_points || []) {
    if (point.call_id !== id || !Number.isFinite(point.value) || typeof point.metric !== 'string') continue;
    if (!byName.has(point.metric)) byName.set(point.metric, []);
    byName.get(point.metric).push(point);
  }
  const rank = name => /loss/i.test(name) ? 0 : /reward|accuracy|score/i.test(name) ? 1 : /per_second|throughput/i.test(name) ? 2 : 3;
  return [...byName].filter(([, points]) => points.length > 2)
    .sort((a, b) => rank(a[0]) - rank(b[0]) || a[0].localeCompare(b[0])).slice(0, 4)
    .map(([name, points]) => {
      const stepped = points.every(p => Number.isFinite(p.step));
      return {name, short: name.slice(name.lastIndexOf('/') + 1), stepped, last: points.at(-1).value, step: stepped ? points.at(-1).step : null,
        series: [{key: name, label: '', color: 'var(--s1)', points: points.map((p, i) => ({x: stepped ? p.step : i + 1, y: p.value}))}]};
    });
});
const devices = computed(() => devicesOf(props.view.snap));
const during = computed(() => {
  const window = operationWindow(props.view, op.value);
  return window ? deviceWindow(devices.value, window[0], window[1] + (devices.value?.interval || 30) / 2) : null;
});
const metrics = computed(() => Object.entries(op.value?.metrics || {}).filter(([, value]) => Number.isFinite(value)));
const forCall = list => (Array.isArray(list) ? list : []).filter(row => row.call_id ? row.call_id === op.value?.call_id : row.decision_id === op.value?.decision_id);
const samples = computed(() => forCall(props.view.snap.samples));
const artifacts = computed(() => forCall(props.view.snap.artifacts));
const logs = computed(() => forCall(props.view.snap.logs));
// Facts a method's probes reported about this operation (the Host's own facts are shown elsewhere).
const events = computed(() => (Array.isArray(props.view.snap.observation_events) ? props.view.snap.observation_events : [])
  .filter(event => typeof event.kind === 'string' && !event.kind.startsWith('host.') && op.value?.call_id && event.call_id === op.value.call_id));
const fieldsOf = event => Object.entries(event.fields || {}).filter(([, value]) => value !== null && typeof value !== 'object')
  .map(([key, value]) => [key, typeof value === 'number' ? metricText(key, value) : String(value)]);
/** The nested run this operation started, when it published its own snapshot. */
const child = computed(() => op.value && store.runs.find(run => run.parent_call_id === op.value.id
  && run.run_id.startsWith(props.view.snap.run_id + '~')) || null);
const elapsed = computed(() => op.value?.start ? duration(((op.value.end ?? (op.value.live ? store.now : null)) - op.value.start) / 1000) : '—');
</script>
<style scoped>
.receipt { scroll-margin-top: calc(var(--topbar) + 16px); outline: none; }
.receipt.flash { animation: flash 1.2s ease-out; }
@keyframes flash { 0%, 35% { box-shadow: 0 0 0 3px var(--accent), var(--shadow); } 100% { box-shadow: var(--shadow); } }
.receipt { position: sticky; top: calc(var(--topbar) + 16px); max-height: calc(100vh - var(--topbar) - 32px); overflow: auto; }
.receipt h2 { font: 600 13px var(--mono); overflow-wrap: anywhere; }
.receipt > header { align-items: center; }
.body { display: flex; flex-direction: column; gap: 14px; }
h3 { font-size: 12px; font-weight: 500; color: var(--ink-3); margin: 0 0 4px; }
.flow { list-style: none; margin: 0; padding: 0; }
.flow li { position: relative; padding: 0 0 12px 24px; }
.flow li::before { content: ""; position: absolute; left: 3px; top: 5px; width: 10px; height: 10px; border-radius: 50%; background: currentColor; }
.flow li::after { content: ""; position: absolute; left: 7px; top: 19px; bottom: 2px; width: 2px; border-radius: 1px; background: var(--line); }
.flow li:last-child::after { display: none; }
.flow li.ctrl::before { color: var(--ctrl); } .flow li.host::before { color: var(--host); } .flow li.lab::before { color: var(--lab); }
.version { display: inline-block; max-width: 220px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; vertical-align: bottom; }
.prose { margin: 4px 0 0; overflow-wrap: anywhere; white-space: pre-line; }
.gap { margin: 4px 0 0; color: var(--warn); font-size: 12px; }
.siblings { display: flex; flex-wrap: wrap; align-items: center; gap: 4px; margin-top: 6px; }
.kv { display: grid; grid-template-columns: auto 1fr; gap: 3px 14px; font-size: 13px; margin: 0; }
.kv dt { color: var(--ink-3); }
.kv dd { margin: 0; font: 12px var(--mono); overflow-wrap: anywhere; text-align: right; }
.samples { border-collapse: collapse; width: 100%; }
.samples td, .samples th { font-size: 12px; padding: 4px 6px; border-bottom: .5px solid var(--line); text-align: left; }
.samples th { color: var(--ink-3); font-weight: 500; }
.tagset { display: flex; flex-wrap: wrap; gap: 4px; }
.tagset span { font-size: 12px; background: var(--sunk); border-radius: 6px; padding: 1px 8px; }
.loglines { margin: 0; font: 12px var(--mono); background: var(--sunk); border-radius: 8px; padding: 8px 10px; max-height: 180px; overflow: auto; white-space: pre-wrap; overflow-wrap: anywhere; }
.events { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 4px; font-size: 12px; }
.events .field { margin-left: 10px; }
.ids summary { cursor: pointer; color: var(--ink-3); font-size: 12px; }
.ids .kv { margin-top: 6px; }
.curve + .curve { margin-top: 8px; }
.curve-head { display: flex; align-items: baseline; gap: 8px; font-size: 12px; }
.curve-head .mono { color: var(--ink-2); }
.curve-head b { font-weight: 600; }
.progress { display: grid; grid-template-columns: 1fr auto; align-items: center; gap: 4px 10px; }
.progress h3 { grid-column: 1 / -1; }
.small { font-size: 12px; }
.link { color: var(--accent); font-size: 12px; }
.open-child { display: block; margin-top: 6px; font-size: 13px; }
@media (max-width: 1100px) { .receipt { position: static; max-height: none; } }
</style>
