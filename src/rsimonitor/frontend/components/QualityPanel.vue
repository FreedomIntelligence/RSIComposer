<template>
  <div class="quality-row">
    <section class="card">
      <header><h2>{{ t('质量') }}<span v-if="view.primary.name" class="mono metric-name">{{ view.primary.name }}</span></h2>
        <span class="note">{{ t('每个点是一条评测回执；版本关系只来自上报，不做推断') }}</span></header>
      <div class="body">
        <LineChart v-if="series.length" :series="series" :height="230" :y-domain="ratio ? [0, 1] : null" :y-format="yFormat"
          integer-x :x-format="x => '#' + x" :x-title="x => t('第 {p0} 次评测', {p0: x})" :x-label="t('评测序号')" :selected="selected"
          :ring-note="hasRings ? t('已选中 / 已采用版本的评测') : ''" :label="t('主指标随评测变化')" @pick="point => emit('select', point.id)" />
        <p v-else class="empty">{{ t('还没有评测回执') }}</p>
      </div>
    </section>
    <section class="card">
      <header><h2>{{ t('结果对照') }}</h2><span v-if="split" class="note">{{ t('选择依据：{p0}', {p0: splitName(split)}) }}</span></header>
      <div class="body results">
        <div v-if="summary.first" class="res">
          <span class="lbl">{{ t('首次评测') }}</span><span class="val num">{{ yFormat(summary.first.value, true) }}</span>
          <span class="ctx">{{ tally(summary.first) }}</span>
        </div>
        <div v-if="summary.best && summary.best !== summary.first" class="res">
          <span class="lbl">{{ t('最好成绩') }}</span><span class="val num">{{ yFormat(summary.best.value, true) }}</span>
          <span class="ctx">{{ [tally(summary.best), delta(summary.best)].filter(Boolean).join(' · ') }}</span>
        </div>
        <div v-if="summary.last && summary.last !== summary.best && summary.last !== summary.first" class="res">
          <span class="lbl">{{ t('最近一次') }}</span><span class="val num">{{ yFormat(summary.last.value, true) }}</span>
          <span class="ctx">{{ tally(summary.last) }}</span>
        </div>
        <div v-for="(ev, k) in summary.sealed" :key="ev.id" class="res sealed">
          <span class="lbl">{{ t('封存集终评') }}{{ summary.sealed.length > 1 ? ' ' + (k + 1) : '' }}<em>{{ t('Host 执行') }}</em></span>
          <span class="val num">{{ yFormat(ev.value, true) }}</span>
          <span class="ctx">{{ [tally(ev), t('Controller 结束后运行，不参与选择')].filter(Boolean).join(' · ') }}</span>
        </div>
        <div v-if="!summary.sealed.length" class="res">
          <span class="lbl">{{ t('封存集终评') }}</span><span class="val num faint">—</span>
          <span class="ctx">{{ view.live ? t('运行结束后由 Host 执行（如果 Lab 声明了封存集）') : t('这个实验没有封存集终评') }}</span>
        </div>
      </div>
    </section>
  </div>
</template>
<script setup>
import {computed} from 'vue';
import LineChart from './LineChart.vue';
import {t} from '../app/i18n.js';
import {num, pct, splitName, tick} from '../app/format.js';
import {resultSummary, selectionSplit} from '../app/model.js';
const props = defineProps({view: {type: Object, required: true}, selected: {type: String, default: ''}});
const emit = defineEmits(['select']);
// Color follows the split, never its rank, so filtering never repaints a line.
const SPLIT_COLORS = {dev: 'var(--s1)', search: 'var(--s2)', train: 'var(--s3)'};
const points = computed(() => props.view.evals.filter(ev => !ev.sealed && Number.isFinite(ev.value)));
const ratio = computed(() => points.value.every(ev => ev.value >= 0 && ev.value <= 1) && /accuracy|rate|pass|score/i.test(props.view.primary.name || ''));
const yFormat = (value, exact) => ratio.value ? pct(value, exact ? 1 : 0) : exact ? num(value) : tick(value);
const series = computed(() => {
  const splits = [...new Set(points.value.map(ev => ev.split))];
  const extra = ['var(--s4)', 'var(--s5)', 'var(--s6)'];
  return splits.map(split => ({key: String(split), label: splitName(split),
    color: SPLIT_COLORS[split] || extra.shift() || 'var(--ink-3)',
    points: points.value.map((ev, i) => ({ev, x: i + 1})).filter(({ev}) => ev.split === split).map(({ev, x}) => ({
      x, y: ev.value, id: ev.id, ring: Boolean(ev.action),
      note: [Number.isFinite(ev.correct) && Number.isFinite(ev.count) ? `${ev.correct}/${ev.count}` : '',
        Number.isFinite(ev.round) ? t('第 {p0} 轮', {p0: ev.round}) : '', ev.model,
        ev.version ? t('版本 {p0}', {p0: ev.version.label}) + (ev.action ? ` · ${t(ACTIONS[ev.action])}` : '') : '',
        ev.op ? t('操作 #{p0}，点击查看回执', {p0: ev.op.index + 1}) : ''].filter(Boolean).join('\n')}))}));
});
const ACTIONS = {applied: '已采用', selected: '已选中', kept: '保留原版本'};
const hasRings = computed(() => points.value.some(ev => ev.action));
const split = computed(() => selectionSplit(props.view));
const summary = computed(() => resultSummary(props.view, split.value));
const tally = ev => Number.isFinite(ev?.correct) && Number.isFinite(ev?.count) ? t('{p0}/{p1} 题', {p0: ev.correct, p1: ev.count}) : '';
function delta(ev) {
  const base = summary.value.first?.value;
  if (!Number.isFinite(base)) return '';
  const d = ev.value - base;
  return t('较首次 {p0}', {p0: (d >= 0 ? '+' : '−') + (ratio.value ? (Math.abs(d) * 100).toFixed(1) + ' pt' : num(Math.abs(d)))});
}
</script>
<style scoped>
.quality-row { display: grid; grid-template-columns: minmax(0, 1fr) 300px; gap: 14px; align-items: start; }
.metric-name { margin-left: 8px; color: var(--ink-3); font-weight: 400; }
.results { display: flex; flex-direction: column; padding-top: 4px; }
.res { display: grid; grid-template-columns: 1fr auto; gap: 2px 8px; padding: 10px 0; border-bottom: 1px solid var(--line); align-items: baseline; }
.res:last-child { border-bottom: 0; }
.lbl { font-size: 12px; color: var(--ink-2); }
.lbl em { font-style: normal; margin-left: 6px; font-size: 11px; color: var(--host); border: 1px solid currentColor; border-radius: 3px; padding: 0 4px; }
.val { font-size: 20px; font-weight: 500; }
.val.faint { color: var(--ink-3); }
.ctx { grid-column: 1 / -1; font-size: 12px; color: var(--ink-3); }
@media (max-width: 1100px) { .quality-row { grid-template-columns: minmax(0, 1fr); } }
</style>
