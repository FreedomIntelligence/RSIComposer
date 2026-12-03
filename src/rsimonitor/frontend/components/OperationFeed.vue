<template>
  <section class="card feed-card">
    <header>
      <h2>{{ t('操作') }}</h2><span class="note num">{{ list.length }}</span>
      <span class="space"></span>
      <div class="filters" role="group" :aria-label="t('筛选操作')">
        <button v-for="lane in laneChoices" :key="lane.id" type="button" class="chip" :aria-pressed="laneFilter === lane.id"
          @click="laneFilter = lane.id">{{ lane.label }}</button>
        <button type="button" class="chip" :aria-pressed="onlyEval" @click="onlyEval = !onlyEval">{{ t('只看评测') }}</button>
        <button type="button" class="chip" :aria-pressed="onlyFailed" @click="onlyFailed = !onlyFailed">{{ t('只看失败') }}<span v-if="view.failed" class="count">{{ view.failed }}</span></button>
      </div>
    </header>
    <div class="feed">
      <table>
        <colgroup><col class="c-idx"><col class="c-op"><col><col class="c-score"><col class="c-status"></colgroup>
        <tbody v-for="group in groups" :key="group.key">
          <tr v-if="group.label" class="group" @click="toggle(group.key)">
            <th colspan="5"><span :class="['chev', {open: !collapsed.has(group.key)}]">›</span>{{ group.label }}
              <span class="faint">{{ t('{p0} 个操作', {p0: group.ops.length}) }}<template v-if="group.best !== null"> · {{ metricText(view.primary.name, group.best) }}</template></span></th>
          </tr>
          <template v-if="!collapsed.has(group.key)">
            <tr v-for="op in group.ops" :key="op.id" :data-id="op.id" :aria-selected="op.id === selected" :class="{hovered: op.id === store.hoverId}" tabindex="0"
              @click="emit('select', op.id)" @keydown.enter="emit('select', op.id)" @pointerenter="store.hoverId = op.id" @pointerleave="store.hoverId = ''">
              <td class="num faint idx">{{ op.index + 1 }}</td>
              <td class="opcell"><span :class="['who', op.actor]">{{ op.actor === 'host' ? 'Host' : op.lab }}</span><span class="op">{{ op.name }}</span><span v-if="tags(op)" class="tags">{{ tags(op) }}</span></td>
              <td class="sum" :title="op.error || op.feedback_summary || ''">{{ op.error || op.feedback_summary || '' }}</td>
              <td class="r num score">{{ score(op) }}</td>
              <td class="r nowrap"><span :class="['dot', 'tone-' + statusTone(op.status)]"></span><span class="num small">{{ elapsed(op) }}</span></td>
            </tr>
          </template>
        </tbody>
        <tbody v-if="!list.length"><tr><td colspan="5" class="empty">{{ t('没有符合条件的操作') }}</td></tr></tbody>
        <tbody v-if="earlier.length">
          <tr class="group"><th colspan="5">{{ t('更早的操作') }} <span class="faint">{{ earlier.length }}</span><Tip :text="t('快照只保留最近的操作；这些来自运行目录的事件日志，只有名称和状态。')" /></th></tr>
          <tr v-for="row in earlier" :key="row.id" class="earlier">
            <td></td><td class="opcell"><span class="op">{{ row.operation }}</span></td><td class="sum faint">{{ clock(row.timestamp) }}</td><td></td>
            <td class="r"><span :class="['dot', 'tone-' + statusTone(row.status)]"></span><span class="small">{{ statusName(row.status) }}</span></td>
          </tr>
        </tbody>
      </table>
      <div v-if="truncated" class="more">
        <button v-if="!loaded" type="button" class="chip" :disabled="loading" @click="loadEarlier">{{ loading ? t('正在读取…') : t('加载更早的操作') }}</button>
        <span v-else class="faint small">{{ earlier.length ? t('已加载事件日志里更早的 {p0} 个操作', {p0: earlier.length}) : t('事件日志里没有更早的操作') }}</span>
        <span v-if="loadError" class="bad small">{{ loadError }}</span>
      </div>
    </div>
  </section>
</template>
<script setup>
import {computed, ref, watch} from 'vue';
import {t} from '../app/i18n.js';
import {clock, duration, metricText, splitName, statusName, statusTone} from '../app/format.js';
import {store} from '../app/store.js';
import Tip from './Tip.vue';
const props = defineProps({view: {type: Object, required: true}, selected: {type: String, default: ''}});
const emit = defineEmits(['select']);
const laneFilter = ref('all'), onlyEval = ref(false), onlyFailed = ref(false), collapsed = ref(new Set());
const laneChoices = computed(() => [{id: 'all', label: t('全部')},
  ...props.view.lanes.filter(lane => lane !== 'controller').map(lane => ({id: lane, label: lane === 'host' ? 'Host' : lane.slice(4)}))]);
const evalOf = computed(() => new Map(props.view.evals.map(ev => [ev.id, ev])));
const list = computed(() => props.view.ops.filter(op => (laneFilter.value === 'all' || op.lane === laneFilter.value)
  && (!onlyEval.value || evalOf.value.has(op.id)) && (!onlyFailed.value || op.status === 'failed')).reverse());
/** Consecutive operations of one round form a group; Host-run final evaluations form their own. */
const groups = computed(() => {
  const anyRound = props.view.ops.some(op => Number.isFinite(op.phaseRound));
  const out = [];
  for (const op of list.value) {
    const key = op.sealed ? 'sealed' : anyRound ? 'r' + (op.phaseRound ?? '-') : 'all';
    let group = out.at(-1);
    if (!group || group.kind !== key) {
      const label = key === 'sealed' ? t('封存集终评（Host）') : key === 'all' ? '' : !Number.isFinite(op.phaseRound) ? t('开始')
        : op.phaseRound < 0 ? t('其他') : t('第 {p0} 轮', {p0: op.phaseRound});
      group = {kind: key, key: key + ':' + out.length, label, ops: [], best: null};
      out.push(group);
    }
    group.ops.push(op);
    const ev = evalOf.value.get(op.id);
    if (ev && Number.isFinite(ev.value) && !ev.sealed && (group.best === null || (props.view.primary.lower ? ev.value < group.best : ev.value > group.best))) group.best = ev.value;
  }
  return out;
});
function toggle(key) {
  const next = new Set(collapsed.value);
  if (next.has(key)) next.delete(key); else next.add(key);
  collapsed.value = next;
}
const tags = op => [op.split ? splitName(op.split) : '', op.model].filter(Boolean).join(' · ');
const score = op => { const ev = evalOf.value.get(op.id); return ev && Number.isFinite(ev.value) ? metricText(props.view.primary.name, ev.value) : ''; };
const elapsed = op => op.start ? duration(((op.end ?? (op.live ? store.now : null)) - op.start) / 1000) : '—';

// The snapshot keeps the newest operations; older ones survive as host.operation facts in the event log.
const truncated = computed(() => Boolean(props.view.snap.history_window?.truncated) || props.view.ops.length >= 300);
const earlier = ref([]), loading = ref(false), loaded = ref(false), loadError = ref('');
watch(() => props.view.snap.run_id, () => { earlier.value = []; loaded.value = false; loadError.value = ''; });
async function loadEarlier() {
  loading.value = true; loadError.value = '';
  try {
    const known = props.view.byId, found = new Map();
    let cursor = 0;
    for (let page = 0; page < 40 && cursor !== null; page++) {
      const response = await fetch(`/api/runs/${encodeURIComponent(props.view.snap.run_id)}/events?cursor=${cursor}&category=execution`);
      if (!response.ok) throw new Error('HTTP ' + response.status);
      const data = await response.json();
      for (const event of data.events || []) {
        if (event.kind === 'host.operation' && event.call_id && !known.has(event.call_id))
          found.set(event.call_id, {id: event.call_id, operation: event.fields?.operation, status: event.fields?.status, timestamp: event.timestamp});
      }
      cursor = Number.isSafeInteger(data.next_cursor) && data.next_cursor > cursor ? data.next_cursor : null;
    }
    earlier.value = [...found.values()].reverse();
    loaded.value = true;
  } catch (error) {
    loadError.value = t('读取失败：{p0}', {p0: error.message});
  } finally {
    loading.value = false;
  }
}
</script>
<style scoped>
.feed { max-height: 640px; overflow: auto; padding: 0 8px 8px; }
table { border-collapse: separate; border-spacing: 0; width: 100%; table-layout: fixed; }
td { padding: 6px 10px; font-size: 13px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; border-radius: 0; }
td:first-child { border-radius: 8px 0 0 8px; } td:last-child { border-radius: 0 8px 8px 0; }
tr[data-id] { cursor: pointer; }
tr[data-id]:hover td, tr.hovered td { background: var(--sunk); }
tr[aria-selected="true"] td { background: var(--accent-soft); }
.c-idx { width: 44px; } .c-op { width: 40%; } .c-score { width: 76px; } .c-status { width: 92px; }
td.r { text-align: right; }
.op { font: 12.5px var(--mono); }
.tags { margin-left: 8px; font-size: 12px; color: var(--ink-3); }
.sum { color: var(--ink-2); }
.small { font-size: 12px; }
.group th { position: sticky; top: 0; z-index: 1; text-align: left; font-size: 12px; font-weight: 600; color: var(--ink); padding: 10px 10px 4px;
  background: var(--panel); cursor: pointer; }
.chev { display: inline-block; width: 14px; color: var(--ink-3); transition: transform .15s; }
.chev.open { transform: rotate(90deg); }
.earlier td { color: var(--ink-3); }
.more { display: flex; gap: 10px; align-items: center; padding: 10px; }
.count { margin-left: 5px; font-weight: 600; color: var(--crit); }
[aria-pressed="true"] .count { color: inherit; }
@media (max-width: 760px) { .c-op { width: 60%; } }
</style>
