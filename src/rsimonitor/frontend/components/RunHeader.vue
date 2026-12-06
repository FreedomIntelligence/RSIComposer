<template>
  <header class="head">
    <div class="titlebox">
      <nav v-if="parent" class="crumb" :aria-label="t('所属实验')">
        <button type="button" class="link" @click="selectRun(parent.run_id)">‹ {{ runName(store.runs, parent) }}</button>
        <span class="faint">{{ t('的子运行') }}</span>
      </nav>
      <div class="title-row">
        <h1 :title="snap.objective || undefined">{{ title }}</h1>
        <StatusPill :status="snap.status" pill />
        <span v-if="snap.simulated === true" class="flag" :title="t('模拟数据：mock 模型，分数不代表真实效果')">{{ t('模拟数据') }}</span>
        <span v-if="snap.observation_status === 'degraded'" class="flag">{{ t('监控降级：部分观测没有记录') }}</span>
        <span v-if="stale" class="flag">{{ t('{p0} 没有新事件', {p0: ago(store.now - updated)}) }}</span>
        <span v-else-if="idle" class="flag">{{ t('GPU 已空闲 {p0}', {p0: duration(idle)}) }}</span>
      </div>
      <p class="headline">{{ headline }}</p>
      <p class="facts">{{ facts }}</p>
    </div>
    <div class="seg tabs" role="tablist" :aria-label="t('实验视图')">
      <button v-for="[key, label] in TABS" :key="key" type="button" role="tab" :aria-selected="store.view === key" @click="setView(key)">{{ t(label) }}</button>
    </div>
  </header>
  <div v-if="failed.length" class="alert" role="alert">
    <Icon name="circle-alert" />
    <div class="alert-text">
      <strong>{{ snap.status === 'failed' ? t('实验失败') : t('{p0} 个操作失败', {p0: failed.length}) }}</strong>
      <span>{{ t('最近一次：#{p0} {p1}', {p0: failed[0].index + 1, p1: failed[0].operation}) }}{{ failed[0].error ? ' — ' + failed[0].error : '' }}</span>
    </div>
    <button type="button" class="alert-action" @click="openOperation(failed[0].id)">{{ t('看回执') }}</button>
  </div>
  <dl class="kpis">
    <div class="kpi">
      <dt>{{ t('决策步') }}<Tip v-if="view.budget.steps.derived" :text="t('快照没有上报预算，这是按决策记录数出的近似值。')" /></dt>
      <dd class="num">{{ view.budget.steps.used }}<small v-if="view.budget.steps.limit"> / {{ view.budget.steps.limit }}</small></dd>
      <div v-if="view.budget.steps.limit" class="meter"><i :style="{width: share(view.budget.steps.used, view.budget.steps.limit)}"></i></div>
    </div>
    <div class="kpi"><dt>{{ t('操作') }}</dt><dd class="num">{{ view.ops.length }}<small :class="{bad: view.failed}"> {{ view.failed ? t('失败 {p0}', {p0: view.failed}) : t('无失败') }}</small></dd></div>
    <div class="kpi"><dt>{{ t('评测回执') }}</dt><dd class="num">{{ view.evals.length }}<small v-if="sealedCount"> {{ t('封存 {p0}', {p0: sealedCount}) }}</small></dd></div>
    <div v-if="view.budget.calls && (view.budget.calls.attempted || view.budget.calls.limit)" class="kpi">
      <dt>{{ t('模型调用') }}<Tip :text="t('只统计经过 Host 的模型调用（计入预算的那部分）；Lab 在自己引擎里做的推理和训练不在其中。')" /></dt>
      <dd class="num">{{ view.budget.calls.attempted }}<small v-if="view.budget.calls.limit"> / {{ view.budget.calls.limit }}</small></dd>
      <div v-if="view.budget.calls.limit" class="meter"><i :style="{width: share(view.budget.calls.attempted, view.budget.calls.limit)}"></i></div>
    </div>
    <div v-if="gpu" class="kpi">
      <dt>{{ view.live ? t('GPU 利用率') : t('GPU 平均利用率') }}<span v-if="sharedWith.length" class="shared">{{ t('共享') }}</span><Tip :text="t('每 {p0} 秒采样一次本实验使用的 {p1} 张卡。运行中显示最近一次采样，结束后显示整个实验的平均值。', {p0: devices.interval, p1: devices.gpus.length}) + (sharedWith.length ? ' ' + t('这些卡同时被另外 {p0} 个实验使用（例如共用一个推理服务），利用率是它们的总负载，不只属于本实验：{p1}。', {p0: sharedWith.length, p1: sharedWith.join('、')}) : '')" /></dt>
      <dd class="num">{{ Math.round(gpu.util) }}%<small> {{ t('显存 {p0} / {p1} GB', {p0: gb(gpu.usedMiB), p1: gb(gpu.totalMiB)}) }}</small></dd>
      <div class="meter"><i :style="{width: share(gpu.util, 100)}"></i></div>
    </div>
    <div class="kpi"><dt>{{ t('运行时长') }}</dt><dd class="num">{{ duration(elapsed) }}</dd></div>
  </dl>
</template>
<script setup>
import {computed} from 'vue';
import Icon from './Icon.vue';
import StatusPill from './StatusPill.vue';
import Tip from './Tip.vue';
import {t} from '../app/i18n.js';
import {ago, dateTime, duration, metricText, splitName} from '../app/format.js';
import {ALERT_MS, deviceWindow, devicesOf, failures, idleSeconds, latestReason, resultSummary, selectionSplit} from '../app/model.js';
import {openOperation, parentId, runName, selectRun, setView, store} from '../app/store.js';
const props = defineProps({view: {type: Object, required: true}});
const TABS = [['board', '看板'], ['metrics', '指标'], ['logs', '日志']];
const snap = computed(() => props.view.snap);
const row = computed(() => store.runs.find(run => run.run_id === snap.value.run_id));
const parent = computed(() => store.runs.find(run => run.run_id === parentId(snap.value.run_id)) || null);
const title = computed(() => parent.value ? runName(store.runs, row.value) : snap.value.experiment_name || snap.value.run_id);
/** Other runs that read these GPUs while this one ran (from the run list, which sees every run). */
const sharedWith = computed(() => (row.value?.summary?.gpu_shared_with || [])
  .map(id => runName(store.runs, store.runs.find(run => run.run_id === id)) || id));
const updated = computed(() => Date.parse(snap.value.updated_at));
const stale = computed(() => props.view.live && store.now - updated.value > ALERT_MS);
const sealedCount = computed(() => props.view.evals.filter(ev => ev.sealed).length);
const elapsed = computed(() => props.view.live && props.view.start ? (store.now - props.view.start) / 1000 : snap.value.workflow?.elapsed_seconds);
const failed = computed(() => failures(props.view));
const share = (used, limit) => Math.min(100, used / limit * 100) + '%';
const gb = mib => Math.round(mib / 1024);
const devices = computed(() => devicesOf(snap.value));
const idle = computed(() => {
  const seconds = props.view.live ? idleSeconds(devices.value) : 0;
  return seconds * 1000 >= ALERT_MS ? seconds : 0;
});
// Live: the latest sample of every GPU; finished: the whole run's average utilization.
const gpu = computed(() => {
  const d = devices.value;
  if (!d) return null;
  if (!props.view.live) return deviceWindow(d);
  const latest = Math.max(...d.gpus.map(g => g.samples.at(-1)[0]));
  return deviceWindow(d, latest - d.interval / 2);
});
const current = computed(() => props.view.ops.findLast(op => op.live) || null);

/** What the run is doing now, in one sentence: the Controller's own words when it gave them. */
const headline = computed(() => {
  const view = props.view, op = current.value, reason = latestReason(view);
  if (snap.value.status === 'failed' && failed.value.length) return t('失败于 {p0}', {p0: failed.value[0].operation}) + (failed.value[0].error ? '：' + failed.value[0].error : '');
  if (op) {
    const where = [op.split ? splitName(op.split) : '', Number.isFinite(op.phaseRound) ? t('第 {p0} 轮', {p0: op.phaseRound}) : ''].filter(Boolean).join('，');
    const doing = t('正在运行 {p0}', {p0: op.operation}) + (where ? `（${where}）` : '') + ' · ' + t('已运行 {p0}', {p0: duration((store.now - op.start) / 1000)});
    return reason ? `${reason} — ${doing}` : doing;
  }
  return reason || (view.live ? t('等待 Controller 的下一个决策') : t('实验已结束'));
});
/** The numbers that answer "is it working": best score, its gain, budget and start. */
const facts = computed(() => {
  const view = props.view, split = selectionSplit(view), summary = resultSummary(view, split);
  const parts = [];
  if (summary.best) {
    const gain = summary.first && summary.best !== summary.first ? summary.best.value - summary.first.value : null;
    parts.push(t('{p0} 最好 {p1}', {p0: splitName(split), p1: metricText(view.primary.name, summary.best.value)})
      + (gain !== null ? t('（较首次 {p0}）', {p0: (gain >= 0 ? '+' : '−') + metricText(view.primary.name, Math.abs(gain))}) : ''));
  }
  if (summary.sealed.length) parts.push(t('封存集 {p0}', {p0: summary.sealed.map(ev => metricText(view.primary.name, ev.value)).join(' / ')}));
  parts.push(snap.value.config?.method, snap.value.config?.model_id, t('开始于 {p0}', {p0: dateTime(snap.value.started_at)}));
  if (parent.value) parts.push(snap.value.experiment_name);  // the objective the parent gave it
  else if (snap.value.parent_run_id) parts.push(t('父实验 {p0}', {p0: snap.value.parent_run_id}));
  return parts.filter(Boolean).join(' · ');
});
</script>
<style scoped>
.head { display: flex; flex-wrap: wrap; align-items: flex-start; gap: 12px 20px; }
.titlebox { min-width: 0; flex: 1 1 420px; }
.crumb { display: flex; gap: 6px; align-items: baseline; font-size: 13px; margin-bottom: 4px; }
.crumb .link { color: var(--accent); }
.shared { margin-left: 6px; padding: 0 6px; border-radius: 99px; font-size: 11px; background: var(--warn-soft); color: var(--warn); }
.title-row { display: flex; flex-wrap: wrap; gap: 8px 10px; align-items: center; }
h1 { font-size: 26px; font-weight: 600; letter-spacing: -.02em; overflow-wrap: anywhere; line-height: 1.2; }
.headline { margin-top: 8px; font-size: 15px; color: var(--ink); max-width: 90ch; overflow-wrap: anywhere; }
.facts { margin-top: 2px; font-size: 13px; color: var(--ink-3); overflow-wrap: anywhere; }
.tabs button { padding: 5px 16px; font-size: 13px; }
.alert { display: flex; align-items: center; gap: 12px; padding: 12px 16px; border-radius: var(--r); background: var(--crit-soft); color: var(--crit); }
.alert-text { display: flex; flex-direction: column; min-width: 0; flex: 1; }
.alert-text span { color: var(--ink-2); font-size: 13px; overflow-wrap: anywhere; }
.alert-action { background: var(--crit); color: #fff; border-radius: 99px; padding: 4px 14px; font-size: 13px; font-weight: 500; white-space: nowrap; }
.kpis { display: flex; flex-wrap: wrap; gap: 10px; margin: 0; }
.kpi { flex: 1 1 140px; min-width: 0; padding: 12px 16px; border-radius: var(--r); background: var(--panel); box-shadow: var(--shadow); }
.kpi dt { font-size: 12px; color: var(--ink-3); }
.kpi dd { margin: 2px 0 0; font-size: 22px; font-weight: 600; letter-spacing: -.02em; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.kpi dd small { font-size: 12px; color: var(--ink-3); font-weight: 400; letter-spacing: 0; margin-left: 4px; }
.kpi dd small.bad { color: var(--crit); }
.meter { height: 4px; background: var(--sunk); border-radius: 2px; margin-top: 8px; overflow: hidden; }
.meter i { display: block; height: 100%; background: var(--accent); border-radius: 2px; }
</style>
