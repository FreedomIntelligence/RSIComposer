<template>
  <section class="card">
    <header>
      <h2>{{ t('质量') }}</h2>
      <span v-if="view.primary.name" class="note mono">{{ view.primary.name }}<template v-if="split"> · {{ t('选择依据：{p0}', {p0: splitName(split)}) }}</template></span>
    </header>
    <div class="body">
      <p v-if="headline" class="headline">{{ headline }}</p>
      <LineChart v-if="series.length" :series="series" :height="240" :y-domain="ratio ? [0, 1] : null" :y-format="yFormat"
        integer-x :x-format="x => '#' + x" :x-title="x => t('第 {p0} 次评测', {p0: x})" :x-label="t('评测序号')" :selected="selected"
        :ring-note="hasRings ? t('已选中 / 已采用版本的评测') : ''" :label="t('主指标随评测变化')" @pick="point => emit('select', point.id)" />
      <p v-else class="empty">{{ t('还没有评测回执') }}</p>
      <dl v-if="summary.first || summary.sealed.length" class="summary">
        <div v-if="summary.first"><dt>{{ t('首次') }}</dt><dd class="num">{{ yFormat(summary.first.value, true) }}<small>{{ tally(summary.first) }}</small></dd></div>
        <div v-if="summary.best"><dt>{{ t('最好') }}</dt><dd class="num">{{ yFormat(summary.best.value, true) }}<small>{{ tally(summary.best) }}</small></dd></div>
        <div v-if="summary.last"><dt>{{ t('最近') }}</dt><dd class="num">{{ yFormat(summary.last.value, true) }}<small>{{ tally(summary.last) }}</small></dd></div>
        <div class="sealed" :title="t('Controller 结束后由 Host 运行，不参与选择')">
          <dt>{{ t('封存集终评') }} <em>Host</em></dt>
          <dd class="num">{{ summary.sealed.length ? summary.sealed.map(ev => yFormat(ev.value, true)).join(' / ') : '—' }}
            <small>{{ summary.sealed.length ? t('不参与选择') : view.live ? t('结束后运行') : t('没有') }}</small></dd>
        </div>
      </dl>
    </div>
  </section>
</template>
<script setup>
import {computed} from 'vue';
import LineChart from './LineChart.vue';
import {t} from '../app/i18n.js';
import {num, pct, splitName, tick} from '../app/format.js';
import {bestSoFar, resultSummary, selectionSplit} from '../app/model.js';
const props = defineProps({view: {type: Object, required: true}, selected: {type: String, default: ''}});
const emit = defineEmits(['select']);
// Color follows the split, never its rank, so filtering never repaints a line.
const SPLIT_COLORS = {dev: 'var(--s1)', search: 'var(--s2)', train: 'var(--s3)'};
const ACTIONS = {applied: '已采用', selected: '已选中', kept: '保留原版本'};
const points = computed(() => props.view.evals.filter(ev => !ev.sealed && Number.isFinite(ev.value)));
const ratio = computed(() => points.value.every(ev => ev.value >= 0 && ev.value <= 1) && /accuracy|rate|pass|score/i.test(props.view.primary.name || ''));
const yFormat = (value, exact) => ratio.value ? pct(value, exact ? 1 : 0) : exact ? num(value) : tick(value);
const split = computed(() => selectionSplit(props.view));
const summary = computed(() => resultSummary(props.view, split.value));
const series = computed(() => {
  const splits = [...new Set(points.value.map(ev => ev.split))];
  const extra = ['var(--s4)', 'var(--s5)', 'var(--s6)'];
  const lines = splits.map(name => ({key: String(name), label: splitName(name),
    color: SPLIT_COLORS[name] || extra.shift() || 'var(--ink-3)',
    points: points.value.map((ev, i) => ({ev, x: i + 1})).filter(({ev}) => ev.split === name).map(({ev, x}) => ({
      x, y: ev.value, id: ev.id, ring: Boolean(ev.action),
      note: [Number.isFinite(ev.correct) && Number.isFinite(ev.count) ? `${ev.correct}/${ev.count}` : '',
        Number.isFinite(ev.op?.phaseRound) ? t('第 {p0} 轮', {p0: ev.op.phaseRound}) : '', ev.model,
        ev.version ? t('版本 {p0}', {p0: ev.version.label}) + (ev.action ? ` · ${t(ACTIONS[ev.action])}` : '') : '',
        ev.op ? t('操作 #{p0}，点击查看回执', {p0: ev.op.index + 1}) : ''].filter(Boolean).join('\n')}))}));
  const best = bestSoFar(props.view, split.value);
  return best.length > 1 ? [...lines, {key: 'best', label: t('迄今最好（{p0}）', {p0: splitName(split.value)}), color: 'var(--ink-3)', step: true, dashed: true, points: best}] : lines;
});
const hasRings = computed(() => points.value.some(ev => ev.action));
const tally = ev => Number.isFinite(ev?.correct) && Number.isFinite(ev?.count) ? `${ev.correct}/${ev.count}` : '';
/** One sentence that says whether the run is getting better, in the spirit of a chart headline. */
const headline = computed(() => {
  const {first, best, count} = summary.value;
  if (!best) return '';
  if (!first || best === first) return count > 1 ? t('{p0} 次评测都没有超过首次的 {p1}', {p0: count, p1: yFormat(first.value, true)}) : '';
  const gain = best.value - first.value;
  const at = best.op ? t('（操作 #{p0}{p1}）', {p0: best.op.index + 1, p1: Number.isFinite(best.op.phaseRound) ? '，' + t('第 {p0} 轮', {p0: best.op.phaseRound}) : ''}) : '';
  return t('最好 {p0}{p1}，比首次 {p2} {p3}', {p0: yFormat(best.value, true), p1: at, p2: yFormat(first.value, true),
    p3: (gain >= 0 ? t('高 ') : t('低 ')) + (ratio.value ? (Math.abs(gain) * 100).toFixed(1) + ' pt' : num(Math.abs(gain)))});
});
</script>
<style scoped>
.headline { font-size: 17px; font-weight: 600; letter-spacing: -.015em; margin: 0 0 12px; }
.summary { display: flex; flex-wrap: wrap; gap: 8px 32px; margin: 14px 0 0; padding-top: 12px; border-top: .5px solid var(--line); }
.summary dt { font-size: 12px; color: var(--ink-3); }
.summary dd { margin: 0; font-size: 17px; font-weight: 600; letter-spacing: -.01em; }
.summary small { font-size: 12px; font-weight: 400; color: var(--ink-3); margin-left: 6px; }
.summary .sealed { margin-left: auto; }
.summary em { font-style: normal; font-size: 10.5px; font-weight: 600; color: var(--host); background: color-mix(in srgb, var(--host) 13%, transparent); border-radius: 4px; padding: 0 5px; margin-left: 4px; }
@media (max-width: 640px) { .summary .sealed { margin-left: 0; } }
</style>
