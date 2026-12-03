<template>
  <nav class="rail" :aria-label="t('实验列表')">
    <div class="rail-head">
      <h2>{{ t('实验') }} <span class="faint num">{{ store.runs.length }}</span><Tip :text="t('运行中的排在前面。鼠标移到实验上会出现勾选框，勾选 2–6 个即可对比。')" /></h2>
      <input id="run-search" v-model="query" type="search" class="search" :placeholder="t('搜索实验')" :aria-label="t('搜索实验')">
    </div>
    <ul>
      <li v-for="run in runs" :key="run.run_id" :class="{current: run.run_id === store.runId, picked: store.compareIds.includes(run.run_id)}">
        <button type="button" class="run" :aria-current="run.run_id === store.runId ? 'page' : undefined" @click="selectRun(run.run_id)">
          <span :class="['dot', 'tone-' + statusTone(run.status), {live: statusTone(run.status) === 'live'}]" :title="statusName(run.status)"></span>
          <span class="name" :title="run.experiment_name || run.run_id">{{ run.experiment_name || run.run_id }}</span>
          <Sparkline v-if="run.summary?.trend?.length > 1" :values="run.summary.trend" />
          <span class="meta">
            <span v-if="run.summary?.method">{{ run.summary.method }}</span>
            <span v-if="statusTone(run.status) === 'live'" class="live-text num">{{ t('已运行 {p0}', {p0: duration((store.now - Date.parse(run.started_at)) / 1000)}) }}</span>
            <span v-if="statusTone(run.status) === 'live' && gpuText(run)" class="num">{{ gpuText(run) }}</span>
            <span v-else>{{ statusName(run.status) }} · {{ ago(store.now - Date.parse(run.updated_at)) }}</span>
          </span>
        </button>
        <label class="pick" :title="t('加入对比')">
          <input type="checkbox" :checked="store.compareIds.includes(run.run_id)" :aria-label="t('对比 {p0}', {p0: run.experiment_name || run.run_id})"
            @change="event => { if (!toggleCompare(run.run_id)) event.target.checked = false; }">
        </label>
      </li>
      <li v-if="!runs.length" class="empty">{{ store.runs.length ? t('没有匹配的实验') : t('还没有实验。运行 rsicomposer run 后会出现在这里。') }}</li>
    </ul>
    <button v-if="store.compareIds.length" type="button" class="compare-button" :disabled="store.compareIds.length < 2" @click="setView('compare')">
      {{ store.compareIds.length < 2 ? t('再勾选一个实验即可对比') : t('对比 {p0} 个实验', {p0: store.compareIds.length}) }}
    </button>
  </nav>
</template>
<script setup>
import {computed, ref} from 'vue';
import Sparkline from './Sparkline.vue';
import Tip from './Tip.vue';
import {t} from '../app/i18n.js';
import {ago, duration, statusName, statusTone} from '../app/format.js';
import {orderedRuns, selectRun, setView, store, toggleCompare} from '../app/store.js';
const query = ref('');
/** Latest utilization over the run's GPUs, from the run list summary. */
function gpuText(run) {
  const gpus = Array.isArray(run.summary?.devices) ? run.summary.devices.filter(g => Number.isFinite(g.utilization_percent)) : [];
  return gpus.length ? `GPU ${Math.round(gpus.reduce((a, g) => a + g.utilization_percent, 0) / gpus.length)}%` : '';
}
const runs = computed(() => {
  const needle = query.value.trim().toLowerCase();
  return orderedRuns(store.runs).filter(run => !needle || [run.run_id, run.experiment_name, run.summary?.method, run.project?.name]
    .some(text => typeof text === 'string' && text.toLowerCase().includes(needle)));
});
</script>
<style scoped>
.rail { display: flex; flex-direction: column; gap: 10px; min-width: 0; padding: 18px 10px 14px; border-right: .5px solid var(--line);
  position: sticky; top: var(--topbar); height: calc(100vh - var(--topbar)); background: var(--bg); }
.rail-head { display: flex; flex-direction: column; gap: 10px; padding: 0 8px; }
h2 { font-size: 12px; font-weight: 600; color: var(--ink-3); margin: 0; }
.search { width: 100%; }
ul { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 2px; overflow-y: auto; flex: 1; }
li { position: relative; display: grid; grid-template-columns: minmax(0, 1fr) auto; align-items: center; border-radius: 10px; }
li:hover { background: var(--hover); }
li.current { background: var(--panel); box-shadow: var(--shadow); }
.run { display: grid; grid-template-columns: 14px minmax(0, 1fr) auto; align-items: start; gap: 2px 6px; text-align: left; padding: 8px 4px 8px 10px; min-width: 0; }
.run .dot { margin: 5px 0 0; width: 8px; height: 8px; }
.run .dot.live { animation: breathe 1.6s ease-in-out infinite; }
.name { font-weight: 500; font-size: 13.5px; line-height: 1.3; overflow: hidden; display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 2; overflow-wrap: anywhere; }
.meta { grid-column: 2 / -1; display: flex; flex-wrap: wrap; gap: 2px 8px; font-size: 12px; color: var(--ink-3); }
.live-text { color: var(--run); }
.pick { padding: 0 10px 0 2px; cursor: pointer; opacity: 0; transition: opacity .15s; }
li:hover .pick, li.picked .pick, .pick:focus-within { opacity: 1; }
.compare-button { padding: 8px; border-radius: 10px; font-size: 13px; font-weight: 500; background: var(--accent); color: #fff; }
.compare-button:disabled { background: var(--sunk); color: var(--ink-3); cursor: default; }
li.empty { display: block; padding: 10px; font-size: 13px; color: var(--ink-3); }
@media (hover: none) { .pick { opacity: 1; } }
@media (max-width: 760px) {
  .rail { position: static; height: auto; border-right: 0; border-bottom: .5px solid var(--line); }
  ul { flex-direction: row; overflow-x: auto; }
  li { min-width: 220px; }
}
</style>
