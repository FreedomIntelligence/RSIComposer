<template>
  <aside v-if="op" class="card receipt" :aria-label="t('回执详情')">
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
            <span class="who host">Host</span>
            <p>{{ t('Controller 结束后，Host 按 Lab 声明的终评计划运行封存集评测。结果只进入报告，不回到 Controller。') }}</p>
          </template>
          <template v-else>
            <span class="who ctrl">Controller</span><span v-if="decision?.kind" class="mono faint">{{ decision.kind }}</span>
            <span v-if="decision?.controller_version" class="mono faint"> · {{ decision.controller_version }}</span>
            <p v-if="reason" class="prose">{{ reason }}</p>
            <p v-else class="gap">{{ t('这个 Controller 没有上报决策理由') }}</p>
            <div v-if="siblings.length" class="siblings">
              <span class="faint small">{{ t('同一决策还发起了') }}</span>
              <button v-for="other in siblings" :key="other.id" type="button" class="chip" @click="emit('select', other.id)">#{{ other.index + 1 }} {{ other.operation }}</button>
            </div>
          </template>
        </li>
        <li class="host">
          <h3>{{ t('调用（经 Host 授权与路由）') }}</h3>
          <dl v-if="args.length" class="kv"><template v-for="[key, value] in args" :key="key"><dt>{{ key }}</dt><dd>{{ value }}</dd></template></dl>
          <p v-else class="faint small">{{ t('没有公开参数') }}</p>
        </li>
        <li class="lab">
          <h3>{{ op.actor === 'host' && !op.lab ? t('结果') : t('回执 · {p0} Lab', {p0: op.lab}) }}</h3>
          <p v-if="op.error" class="prose bad">{{ op.error }}</p>
          <p v-else-if="op.feedback_summary" class="prose">{{ op.feedback_summary }}</p>
          <p v-else class="faint small">{{ op.live ? t('运行中，还没有回执') : t('回执没有摘要') }}</p>
          <p v-if="ev?.fact?.scorer" class="mono faint">scorer {{ ev.fact.scorer }}</p>
        </li>
      </ol>
      <section v-if="op.live && Number.isFinite(op.total_steps)" class="progress">
        <h3>{{ t('进度') }}</h3>
        <div class="meter"><i :style="{width: Math.min(100, (op.step || 0) / op.total_steps * 100) + '%'}"></i></div>
        <span class="num small">{{ op.step || 0 }} / {{ op.total_steps }}</span>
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
import {computed} from 'vue';
import StatusPill from './StatusPill.vue';
import {t} from '../app/i18n.js';
import {clock, duration, metricText} from '../app/format.js';
import {logText} from '../app/model.js';
import {store} from '../app/store.js';
const props = defineProps({view: {type: Object, required: true}, selected: {type: String, default: ''}});
const emit = defineEmits(['select']);
const SHOWN = 12;
const pinned = computed(() => Boolean(props.selected && props.view.byId.has(props.selected)));
const op = computed(() => props.view.byId.get(props.selected) || props.view.ops.at(-1) || null);
const ev = computed(() => props.view.evals.find(item => item.id === op.value?.id));
const decision = computed(() => props.view.decisions.list.find(item => item.decision_id === op.value?.decision_id));
const reason = computed(() => [decision.value?.reason, op.value?.reason].find(text => typeof text === 'string' && text.trim())?.trim() || '');
const siblings = computed(() => props.view.ops.filter(other => other.decision_id === op.value?.decision_id && other.id !== op.value?.id));
const args = computed(() => ['split', 'model', 'round', 'label'].filter(key => op.value?.[key] !== undefined && op.value?.[key] !== null).map(key => [key, op.value[key]]));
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
const elapsed = computed(() => op.value?.start ? duration(((op.value.end ?? (op.value.live ? store.now : null)) - op.value.start) / 1000) : '—');
</script>
<style scoped>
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
.progress { display: grid; grid-template-columns: 1fr auto; align-items: center; gap: 4px 10px; }
.progress h3 { grid-column: 1 / -1; }
.small { font-size: 12px; }
.link { color: var(--accent); font-size: 12px; }
@media (max-width: 1100px) { .receipt { position: static; max-height: none; } }
</style>
