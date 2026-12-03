<template>
  <nav class="rail" :aria-label="t('实验列表')">
    <div class="rail-head">
      <h2>{{ t('实验') }} <span class="faint num">{{ store.runs.length }}</span></h2>
      <input id="run-search" v-model="query" type="search" :placeholder="t('搜索实验')" :aria-label="t('搜索实验')">
    </div>
    <ul>
      <li v-for="run in runs" :key="run.run_id" :class="{current: run.run_id === store.runId}">
        <button type="button" class="run" :aria-current="run.run_id === store.runId ? 'page' : undefined" @click="selectRun(run.run_id)">
          <span class="name" :title="run.experiment_name || run.run_id">{{ run.experiment_name || run.run_id }}</span>
          <Sparkline v-if="run.summary?.trend?.length > 1" :values="run.summary.trend" />
          <span class="meta"><StatusPill :status="run.status" />
            <span v-if="run.summary?.method" class="mono">{{ run.summary.method }}</span>
            <span class="faint">{{ ago(store.now - Date.parse(run.updated_at)) }}</span></span>
        </button>
        <label class="pick" :title="t('加入对比')">
          <input type="checkbox" :checked="store.compareIds.includes(run.run_id)" :aria-label="t('对比 {p0}', {p0: run.experiment_name || run.run_id})"
            @change="event => { if (!toggleCompare(run.run_id)) event.target.checked = false; }">
        </label>
      </li>
      <li v-if="!runs.length" class="empty">{{ store.runs.length ? t('没有匹配的实验') : t('还没有实验。运行 rsicomposer run 后会出现在这里。') }}</li>
    </ul>
    <button type="button" class="compare-button" :disabled="store.compareIds.length < 2" @click="setView('compare')">
      <Icon name="git-compare-arrows" />{{ t('对比已勾选（{p0}）', {p0: store.compareIds.length}) }}
    </button>
  </nav>
</template>
<script setup>
import {computed, ref} from 'vue';
import Icon from './Icon.vue';
import StatusPill from './StatusPill.vue';
import Sparkline from './Sparkline.vue';
import {t} from '../app/i18n.js';
import {ago} from '../app/format.js';
import {orderedRuns, selectRun, setView, store, toggleCompare} from '../app/store.js';
const query = ref('');
const runs = computed(() => {
  const needle = query.value.trim().toLowerCase();
  return orderedRuns(store.runs).filter(run => !needle || [run.run_id, run.experiment_name, run.summary?.method, run.project?.name]
    .some(text => typeof text === 'string' && text.toLowerCase().includes(needle)));
});
</script>
<style scoped>
.rail { display: flex; flex-direction: column; gap: 8px; min-width: 0; padding: 14px 10px; border-right: 1px solid var(--line); background: var(--panel);
  position: sticky; top: var(--topbar); height: calc(100vh - var(--topbar)); }
.rail-head { display: flex; flex-direction: column; gap: 8px; padding: 0 6px; }
h2 { font-size: 11px; font-weight: 500; letter-spacing: .08em; text-transform: uppercase; color: var(--ink-3); margin: 0; }
input[type="search"] { width: 100%; padding: 6px 9px; border: 1px solid var(--line); border-radius: 6px; background: var(--bg); font-size: 13px; }
ul { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 2px; overflow-y: auto; flex: 1; }
li { display: grid; grid-template-columns: minmax(0, 1fr) auto; align-items: start; border-radius: 6px; }
li:hover { background: var(--sunk); }
li.current { background: var(--accent-soft); }
.run { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 3px 8px; text-align: left; padding: 8px 4px 8px 10px; min-width: 0; }
.name { font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.meta { grid-column: 1 / -1; display: flex; flex-wrap: wrap; gap: 4px 8px; align-items: center; font-size: 12px; color: var(--ink-3); }
.pick { padding: 10px 10px 0 4px; cursor: pointer; }
.compare-button { display: flex; align-items: center; justify-content: center; gap: 6px; padding: 7px; border: 1px solid var(--line); border-radius: 6px; font-size: 13px; }
.compare-button:disabled { opacity: .5; cursor: default; }
li.empty { display: block; padding: 10px; font-size: 13px; color: var(--ink-3); }
@media (max-width: 760px) {
  .rail { position: static; height: auto; border-right: 0; border-bottom: 1px solid var(--line); }
  ul { flex-direction: row; overflow-x: auto; }
  li { min-width: 220px; }
}
</style>
