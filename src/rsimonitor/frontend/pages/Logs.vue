<template>
  <section class="card">
    <header>
      <h2>{{ t('运行日志') }}</h2><span class="note">{{ t('{p0} 行 · 快照保留最近 {p1} 行', {p0: lines.length, p1: 400}) }}</span>
      <span class="space"></span>
      <input id="log-search" v-model="query" type="search" class="search" :placeholder="t('搜索日志')" :aria-label="t('搜索日志')">
      <div class="seg" role="group" :aria-label="t('级别')">
        <button v-for="value in ['ALL', 'WARNING', 'ERROR']" :key="value" type="button" :aria-pressed="level === value" @click="level = value">
          {{ value === 'ALL' ? t('全部') : value }}</button>
      </div>
      <div class="filters">
        <button v-for="source in sources" :key="source" type="button" class="chip" :aria-pressed="hidden.has(source) ? 'false' : 'true'"
          @click="toggle(source)">{{ source }}</button>
      </div>
    </header>
    <div class="body logs">
      <div v-for="(line, i) in shown" :key="i" :class="['line', 'lv-' + line.level]">
        <span class="num">{{ clock(line.timestamp) }}</span><span>{{ line.level }}</span><span>{{ line.source }}</span>
        <span class="msg">{{ logText(line.message, t) }}</span>
        <button v-if="target(line)" type="button" class="link" @click="openOperation(target(line))">{{ t('看回执') }}</button><span v-else></span>
      </div>
      <p v-if="!shown.length" class="empty">{{ t('没有符合条件的日志') }}</p>
    </div>
  </section>
</template>
<script setup>
import {computed, ref} from 'vue';
import {t} from '../app/i18n.js';
import {clock} from '../app/format.js';
import {logText} from '../app/model.js';
import {openOperation} from '../app/store.js';
const props = defineProps({view: {type: Object, required: true}});
const query = ref(''), level = ref('ALL'), hidden = ref(new Set());
const lines = computed(() => (Array.isArray(props.view.snap.logs) ? props.view.snap.logs : []).slice().reverse());
const sources = computed(() => [...new Set(lines.value.map(line => line.source).filter(Boolean))].sort());
const RANK = {DEBUG: 0, INFO: 1, WARNING: 2, WARN: 2, ERROR: 3, CRITICAL: 4};
const shown = computed(() => {
  const needle = query.value.trim().toLowerCase(), floor = level.value === 'ALL' ? 0 : RANK[level.value];
  return lines.value.filter(line => (RANK[line.level] ?? 1) >= floor && !hidden.value.has(line.source)
    && (!needle || String(line.message).toLowerCase().includes(needle)));
});
function toggle(source) {
  const next = new Set(hidden.value);
  if (next.has(source)) next.delete(source); else next.add(source);
  hidden.value = next;
}
const target = line => {
  const id = line.call_id || line.decision_id;
  return id && props.view.byId.has(id) ? id : props.view.ops.find(op => op.decision_id === line.decision_id)?.id;
};
</script>
<style scoped>
.search { padding: 4px 8px; border: 1px solid var(--line); border-radius: 6px; background: var(--bg); font-size: 12px; width: 160px; }
.logs { font: 12px var(--mono); }
.line { display: grid; grid-template-columns: 70px 64px 90px minmax(0, 1fr) auto; gap: 10px; padding: 4px 0; border-bottom: 1px solid var(--line); }
.msg { overflow-wrap: anywhere; white-space: pre-wrap; }
.lv-ERROR, .lv-CRITICAL { color: var(--crit); }
.lv-WARNING, .lv-WARN { color: var(--warn); }
.link { color: var(--accent); font: 12px var(--sans); }
@media (max-width: 760px) { .line { grid-template-columns: 64px minmax(0, 1fr) auto; } .line > span:nth-child(2), .line > span:nth-child(3) { display: none; } }
</style>
