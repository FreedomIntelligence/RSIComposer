<template>
  <section class="card feed-card">
    <header>
      <h2>{{ t('操作流') }}</h2><span class="note">{{ t('最新在上 · {p0} 条', {p0: list.length}) }}</span>
      <span class="space"></span>
      <div class="filters" role="group" :aria-label="t('筛选操作')">
        <button v-for="lane in laneChoices" :key="lane.id" type="button" class="chip" :aria-pressed="laneFilter === lane.id"
          @click="laneFilter = lane.id">{{ lane.label }}</button>
        <button type="button" class="chip" :aria-pressed="onlyEval" @click="onlyEval = !onlyEval">{{ t('只看评测') }}</button>
        <button type="button" class="chip" :aria-pressed="onlyFailed" @click="onlyFailed = !onlyFailed">{{ t('只看失败') }}<span v-if="view.failed" class="count bad">{{ view.failed }}</span></button>
      </div>
    </header>
    <p v-if="view.snap.history_window?.truncated" class="window-note">{{ t('快照只保留最近的记录；更早的操作在运行目录的事件日志里') }}</p>
    <div class="feed">
      <table>
        <thead><tr><th>#</th><th>{{ t('操作') }}</th><th class="sum-col">{{ t('回执摘要') }}</th><th class="r">{{ view.primary.name || t('主指标') }}</th><th class="r">{{ t('状态 · 耗时') }}</th></tr></thead>
        <tbody>
          <tr v-for="op in list" :key="op.id" :aria-selected="op.id === selected" tabindex="0"
            @click="emit('select', op.id)" @keydown.enter="emit('select', op.id)">
            <td class="num faint">{{ op.index + 1 }}</td>
            <td><span :class="['who', op.actor]">{{ op.actor === 'host' ? 'Host' : op.lab }}</span><span class="op">{{ op.name }}</span>
              <div v-if="tags(op)" class="tags">{{ tags(op) }}</div></td>
            <td class="sum-col sum">{{ op.error || op.feedback_summary || '' }}</td>
            <td class="r num">{{ score(op) }}</td>
            <td class="r nowrap"><span :class="['dot', 'tone-' + statusTone(op.status)]"></span><span class="num small">{{ elapsed(op) }}</span></td>
          </tr>
          <tr v-if="!list.length"><td colspan="5" class="empty">{{ t('没有符合条件的操作') }}</td></tr>
        </tbody>
      </table>
    </div>
  </section>
</template>
<script setup>
import {computed, ref} from 'vue';
import {t} from '../app/i18n.js';
import {duration, metricText, splitName, statusTone} from '../app/format.js';
import {store} from '../app/store.js';
const props = defineProps({view: {type: Object, required: true}, selected: {type: String, default: ''}});
const emit = defineEmits(['select']);
const laneFilter = ref('all'), onlyEval = ref(false), onlyFailed = ref(false);
const laneChoices = computed(() => [{id: 'all', label: t('全部')},
  ...props.view.lanes.filter(lane => lane !== 'controller' && (lane !== 'host' || props.view.ops.some(op => op.actor === 'host')))
    .map(lane => ({id: lane, label: lane === 'host' ? 'Host' : lane.slice(4)}))]);
const evalOf = computed(() => new Map(props.view.evals.map(ev => [ev.id, ev])));
const list = computed(() => props.view.ops.filter(op => (laneFilter.value === 'all' || op.lane === laneFilter.value)
  && (!onlyEval.value || evalOf.value.has(op.id)) && (!onlyFailed.value || op.status === 'failed')).reverse());
const tags = op => [op.split ? splitName(op.split) : '', Number.isFinite(op.round) ? 'r' + op.round : '', op.model].filter(Boolean).join(' · ');
const score = op => { const ev = evalOf.value.get(op.id); return ev && Number.isFinite(ev.value) ? metricText(props.view.primary.name, ev.value) : ''; };
const elapsed = op => op.start ? duration(((op.end ?? (op.live ? store.now : null)) - op.start) / 1000) : '—';
</script>
<style scoped>
.feed { max-height: 600px; overflow: auto; }
table { border-collapse: collapse; width: 100%; }
th { position: sticky; top: 0; z-index: 1; background: var(--panel); font-weight: 500; font-size: 12px; color: var(--ink-3); text-align: left;
  padding: 7px 10px; border-bottom: 1px solid var(--line); white-space: nowrap; }
td { padding: 7px 10px; border-bottom: 1px solid var(--line); vertical-align: top; font-size: 13px; }
tbody tr { cursor: pointer; }
tbody tr:hover { background: var(--sunk); }
tr[aria-selected="true"] { background: var(--accent-soft); }
.r { text-align: right; }
.op { font: 12px var(--mono); white-space: nowrap; }
.tags { font-size: 12px; color: var(--ink-3); }
.sum { color: var(--ink-2); max-width: 360px; overflow-wrap: anywhere; }
.small { font-size: 12px; }
.window-note { margin: 0; padding: 6px 14px; font-size: 12px; color: var(--warn); background: var(--warn-soft); }
.count { margin-left: 4px; font-weight: 600; }
@media (max-width: 760px) { .sum-col { display: none; } }
</style>
