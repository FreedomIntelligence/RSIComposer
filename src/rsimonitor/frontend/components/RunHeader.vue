<template>
  <div class="head">
    <div class="titlebox">
      <div class="title-row">
        <h1>{{ snap.experiment_name || snap.run_id }}</h1>
        <StatusPill :status="snap.status" />
        <span v-if="snap.simulated === true" class="flag">{{ t('模拟数据：mock 模型，分数不代表真实效果') }}</span>
        <span v-if="snap.observation_status === 'degraded'" class="flag">{{ t('监控降级：部分观测没有记录') }}</span>
        <span v-if="stale" class="flag">{{ t('{p0} 没有新事件', {p0: ago(store.now - updated)}) }}</span>
      </div>
      <p class="sub">{{ subline }}</p>
      <details v-if="snap.objective" class="objective"><summary>{{ t('实验目标') }}</summary><p>{{ snap.objective }}</p></details>
    </div>
    <div class="tabs" role="tablist" :aria-label="t('实验视图')">
      <button v-for="[key, label] in TABS" :key="key" type="button" role="tab" :aria-selected="store.view === key" @click="setView(key)">{{ t(label) }}</button>
    </div>
  </div>
  <dl class="kpis">
    <div class="kpi">
      <dt>{{ t('决策步') }}<span v-if="view.budget.steps.derived" class="faint" :title="t('快照没有上报预算，这是按决策记录数出的近似值')"> ≈</span></dt>
      <dd class="num">{{ view.budget.steps.used }}<small v-if="view.budget.steps.limit">/ {{ view.budget.steps.limit }}</small></dd>
      <div v-if="view.budget.steps.limit" class="meter"><i :style="{width: Math.min(100, view.budget.steps.used / view.budget.steps.limit * 100) + '%'}"></i></div>
    </div>
    <div class="kpi"><dt>{{ t('操作') }}</dt><dd class="num">{{ view.ops.length }}<small :class="{bad: view.failed}">{{ view.failed ? t('失败 {p0}', {p0: view.failed}) : t('无失败') }}</small></dd></div>
    <div class="kpi"><dt>{{ t('评测回执') }}</dt><dd class="num">{{ view.evals.length }}<small v-if="sealedCount">{{ t('封存 {p0}', {p0: sealedCount}) }}</small></dd></div>
    <div class="kpi"><dt>{{ t('模型调用') }}</dt>
      <dd class="num">{{ view.budget.calls ? view.budget.calls.attempted : '—' }}<small v-if="view.budget.calls?.limit">/ {{ view.budget.calls.limit }}</small></dd>
      <div v-if="view.budget.calls?.limit" class="meter"><i :style="{width: Math.min(100, view.budget.calls.attempted / view.budget.calls.limit * 100) + '%'}"></i></div>
    </div>
    <div class="kpi"><dt>{{ t('运行时长') }}</dt><dd class="num">{{ duration(elapsed) }}</dd></div>
    <div class="kpi current"><dt>{{ current?.live ? t('正在运行') : t('最后一个操作') }}</dt>
      <dd class="mono" :title="current?.operation">{{ current ? current.operation : '—' }}</dd>
      <div v-if="current" class="faint small num">{{ current.live ? t('已运行 {p0}', {p0: duration((store.now - current.start) / 1000)}) : statusName(current.status) }}</div>
    </div>
  </dl>
</template>
<script setup>
import {computed} from 'vue';
import StatusPill from './StatusPill.vue';
import {t} from '../app/i18n.js';
import {ago, dateTime, duration, statusName} from '../app/format.js';
import {setView, store} from '../app/store.js';
const props = defineProps({view: {type: Object, required: true}});
const TABS = [['board', '看板'], ['metrics', '指标'], ['logs', '日志']];
const STALE_MS = 10 * 60 * 1000;
const snap = computed(() => props.view.snap);
const updated = computed(() => Date.parse(snap.value.updated_at));
const stale = computed(() => props.view.live && store.now - updated.value > STALE_MS);
const sealedCount = computed(() => props.view.evals.filter(ev => ev.sealed).length);
const elapsed = computed(() => props.view.live && props.view.start ? (store.now - props.view.start) / 1000 : snap.value.workflow?.elapsed_seconds);
const current = computed(() => props.view.ops.findLast(op => op.live) || props.view.ops.at(-1) || null);
const subline = computed(() => [snap.value.config?.method, snap.value.config?.model_id,
  t('开始于 {p0}', {p0: dateTime(snap.value.started_at)}),
  snap.value.project && snap.value.project.project_id !== 'unassigned' ? snap.value.project.name : '',
  snap.value.parent_run_id ? t('父实验 {p0}', {p0: snap.value.parent_run_id}) : ''].filter(Boolean).join(' · '));
</script>
<style scoped>
.head { display: flex; flex-wrap: wrap; align-items: flex-start; gap: 10px 18px; }
.titlebox { min-width: 0; flex: 1 1 360px; }
.title-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
h1 { font-size: 20px; font-weight: 600; margin: 0; overflow-wrap: anywhere; }
.sub { color: var(--ink-2); font-size: 13px; margin: 3px 0 0; }
.objective { font-size: 13px; color: var(--ink-2); margin-top: 4px; }
.objective summary { cursor: pointer; color: var(--ink-3); font-size: 12px; }
.objective p { margin: 4px 0 0; max-width: 72ch; }
.tabs { display: flex; gap: 2px; background: var(--sunk); padding: 3px; border-radius: 8px; }
.tabs button { padding: 5px 14px; border-radius: 6px; color: var(--ink-2); }
.tabs button[aria-selected="true"] { background: var(--panel); color: var(--ink); box-shadow: 0 1px 2px rgb(0 0 0 / .08); }
.kpis { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)) minmax(0, 1.4fr); margin: 0; border: 1px solid var(--line); border-radius: var(--r); background: var(--panel); }
.kpi { padding: 10px 14px; border-left: 1px solid var(--line); min-width: 0; }
.kpi:first-child { border-left: 0; }
.kpi dt { font-size: 12px; color: var(--ink-3); }
.kpi dd { margin: 2px 0 0; font-size: 18px; font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.kpi dd small { font-size: 12px; color: var(--ink-3); font-weight: 400; margin-left: 4px; }
.kpi dd small.bad { color: var(--crit); }
.kpi.current dd { font-size: 13px; padding-top: 4px; }
.small { font-size: 12px; }
.meter { height: 3px; background: var(--sunk); border-radius: 2px; margin-top: 6px; overflow: hidden; }
.meter i { display: block; height: 100%; background: var(--accent); }
@media (max-width: 1100px) { .kpis { grid-template-columns: repeat(3, minmax(0, 1fr)); } .kpi:nth-child(4) { border-left: 0; } .kpi:nth-child(n+4) { border-top: 1px solid var(--line); } }
@media (max-width: 560px) { .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); } .kpi { border-left: 0 !important; border-top: 1px solid var(--line); } .kpi:nth-child(-n+2) { border-top: 0; } .kpi:nth-child(even) { border-left: 1px solid var(--line) !important; } }
</style>
