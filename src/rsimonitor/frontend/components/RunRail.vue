<template>
  <nav class="rail" :aria-label="t('实验列表')">
    <div class="rail-head">
      <h2>{{ t('实验') }} <span class="faint num">{{ topCount }}</span><Tip :text="t('运行中的排在前面。鼠标移到实验上会出现勾选框，勾选 2–6 个即可对比。')" /></h2>
      <input id="run-search" v-model="query" type="search" class="search" :placeholder="t('搜索实验')" :aria-label="t('搜索实验')">
    </div>
    <ul>
      <template v-for="run in runs" :key="run.run_id">
      <li :class="{current: run.run_id === store.runId, picked: store.compareIds.includes(run.run_id)}">
        <button type="button" class="run" :aria-current="run.run_id === store.runId ? 'page' : undefined" @click="selectRun(run.run_id)">
          <span :class="['dot', 'tone-' + statusTone(run.status), {live: statusTone(run.status) === 'live'}]" :title="statusName(run.status)"></span>
          <span class="name" :title="run.experiment_name || run.run_id">{{ run.experiment_name || run.run_id }}</span>
          <Sparkline v-if="run.summary?.trend?.length > 1" :values="run.summary.trend" />
          <span class="meta">
            <span v-if="run.summary?.method">{{ run.summary.method }}</span>
            <span v-if="statusTone(run.status) === 'live'" class="live-text num">{{ t('已运行 {p0}', {p0: duration((store.now - Date.parse(run.started_at)) / 1000)}) }}</span>
            <span v-if="statusTone(run.status) === 'live' && gpuText(run)" class="num" :title="run.summary?.gpu_shared_with ? t('这些卡同时被另外 {p0} 个实验使用', {p0: run.summary.gpu_shared_with.length}) : undefined">{{ gpuText(run) }}</span>
            <span v-else>{{ statusName(run.status) }} · {{ ago(store.now - Date.parse(run.updated_at)) }}</span>
          </span>
        </button>
        <label class="pick" :title="t('加入对比')">
          <input type="checkbox" :checked="store.compareIds.includes(run.run_id)" :aria-label="t('对比 {p0}', {p0: run.experiment_name || run.run_id})"
            @change="event => { if (!toggleCompare(run.run_id)) event.target.checked = false; }">
        </label>
      </li>
      <li v-if="run.kids.length" class="kids">
        <button type="button" class="kids-toggle" :aria-expanded="isOpen(run)" @click="toggle(run.run_id)">
          <span class="chev" :class="{on: isOpen(run)}">›</span>{{ t('{p0} 个子运行', {p0: run.kids.length}) }}<span v-if="liveKids(run)" class="live-text"> · {{ t('{p0} 个运行中', {p0: liveKids(run)}) }}</span>
        </button>
      </li>
      <template v-if="isOpen(run)">
        <li v-for="kid in run.kids" :key="kid.run_id" :class="['child', {current: kid.run_id === store.runId, picked: store.compareIds.includes(kid.run_id)}]">
          <button type="button" class="run" :aria-current="kid.run_id === store.runId ? 'page' : undefined" :title="kid.experiment_name" @click="selectRun(kid.run_id)">
            <span :class="['dot', 'tone-' + statusTone(kid.status), {live: statusTone(kid.status) === 'live'}]" :title="statusName(kid.status)"></span>
            <span class="name">{{ runName(store.runs, kid) }}</span>
            <b v-if="kid.summary?.trend?.length" class="num score">{{ metricText(kid.summary.primary_metric, kid.summary.trend.at(-1)) }}</b>
            <span class="meta">
              <span v-if="statusTone(kid.status) === 'live'" class="live-text num">{{ t('已运行 {p0}', {p0: duration((store.now - Date.parse(kid.started_at)) / 1000)}) }}</span>
              <span v-else>{{ statusName(kid.status) }} · {{ duration((Date.parse(kid.updated_at) - Date.parse(kid.started_at)) / 1000) }}</span>
            </span>
          </button>
          <label class="pick" :title="t('加入对比')">
            <input type="checkbox" :checked="store.compareIds.includes(kid.run_id)" :aria-label="t('对比 {p0}', {p0: runName(store.runs, kid)})"
              @change="event => { if (!toggleCompare(kid.run_id)) event.target.checked = false; }">
          </label>
        </li>
      </template>
      </template>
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
import {ago, duration, metricText, statusName, statusTone} from '../app/format.js';
import {childrenOf, orderedRuns, parentId, runName, selectRun, setView, store, toggleCompare} from '../app/store.js';
const query = ref(''), opened = ref(new Set());
const topCount = computed(() => store.runs.filter(run => !parentId(run.run_id)).length);
/** Nested runs stay folded under their parent unless opened, being viewed, or matched by the search. */
const isOpen = run => opened.value.has(run.run_id) || store.runId.startsWith(run.run_id + '~') || (run.matchedKid && !!query.value.trim());
function toggle(id) {
  const next = new Set(opened.value);
  if (next.has(id) || store.runId.startsWith(id + '~')) next.delete(id); else next.add(id);
  opened.value = next;
}
const liveKids = run => run.kids.filter(kid => statusTone(kid.status) === 'live').length;
/** Every nested run under a run, depth first, so a grandchild is listed under its own parent's group. */
function descendants(id) {
  return childrenOf(store.runs, id).flatMap(kid => [kid, ...descendants(kid.run_id)]);
}
/** Latest utilization over the run's GPUs, from the run list summary. */
function gpuText(run) {
  const gpus = Array.isArray(run.summary?.devices) ? run.summary.devices.filter(g => Number.isFinite(g.utilization_percent)) : [];
  if (!gpus.length) return '';
  const text = `GPU ${Math.round(gpus.reduce((a, g) => a + g.utilization_percent, 0) / gpus.length)}%`;
  return run.summary.gpu_shared_with?.length ? `${text} · ${t('共享')}` : text;
}
const runs = computed(() => {
  const needle = query.value.trim().toLowerCase();
  const matches = run => !needle || [run.run_id, run.experiment_name, run.summary?.method, run.project?.name, runName(store.runs, run)]
    .some(text => typeof text === 'string' && text.toLowerCase().includes(needle));
  return orderedRuns(store.runs.filter(run => !parentId(run.run_id))).map(run => {
    const kids = descendants(run.run_id), hit = kids.filter(matches);
    return {...run, kids: needle && !matches(run) ? hit : kids, matchedKid: hit.length > 0, self: matches(run)};
  }).filter(run => run.self || run.matchedKid);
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
li.kids { display: block; }
li.kids:hover { background: none; }
.kids-toggle { padding: 0 10px 4px 28px; font-size: 12px; color: var(--ink-3); text-align: left; }
.kids-toggle:hover { color: var(--ink); }
.chev { display: inline-block; width: 12px; transition: transform .15s; }
.chev.on { transform: rotate(90deg); }
li.child { margin-left: 18px; }
li.child .run { padding: 5px 4px 5px 10px; }
li.child .name { font-size: 13px; font-weight: 400; }
.score { font-size: 12px; font-weight: 500; color: var(--ink-2); }
@media (hover: none) { .pick { opacity: 1; } }
@media (max-width: 760px) {
  .rail { position: static; height: auto; border-right: 0; border-bottom: .5px solid var(--line); }
  ul { flex-direction: row; overflow-x: auto; }
  li { min-width: 220px; }
}
</style>
