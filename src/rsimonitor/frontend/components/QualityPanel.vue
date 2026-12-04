<template>
  <section class="card">
    <header>
      <h2>{{ t('质量') }}</h2>
      <span v-if="view.primary.name" class="note mono">{{ view.primary.name }}</span>
      <Tip :text="t('每个点是一条评测回执，按评测顺序排列。虚线是选择所用 split（{p0}）上的迄今最好。圆圈标出方法上报为已选中或已采用的版本；版本关系只按上报显示。', {p0: splitName(split)})" />
      <span class="space"></span>
      <div v-if="ratio" class="seg" role="group" :aria-label="t('纵轴范围')">
        <button type="button" :aria-pressed="fit" @click="setFit(true)">{{ t('自适应') }}</button>
        <button type="button" :aria-pressed="!fit" @click="setFit(false)">0–100%</button>
      </div>
    </header>
    <div class="body">
      <p v-if="headline" class="headline">{{ headline }}</p>
      <LineChart v-if="series.length" :series="series" :height="240" :y-domain="ratio ? [0, 1] : null" :fit-y="fit" robust-y :y-format="yFormat"
        integer-x :x-format="x => '#' + x" :x-title="x => t('第 {p0} 次评测', {p0: x})" :x-label="t('评测序号')" :selected="selected"
        :ring-note="hasRings ? t('已选中 / 已采用版本的评测') : ''" :label="t('主指标随评测变化')" @pick="point => emit('select', point.id)" />
      <p v-else class="empty">{{ summary.sealed.length ? t('这个方法没有上报用于选择的评测，只有下方的封存集终评') : t('还没有评测回执') }}</p>
      <dl v-if="summary.first || summary.sealed.length" class="summary">
        <div v-if="summary.first"><dt>{{ t('首次') }}</dt><dd class="num">{{ yFormat(summary.first.value, true) }}<small>{{ tally(summary.first) }}</small></dd></div>
        <div v-if="summary.best"><dt>{{ t('最好') }}</dt><dd class="num">{{ yFormat(summary.best.value, true) }}<small>{{ tally(summary.best) }}</small></dd></div>
        <div v-if="summary.last"><dt>{{ t('最近') }}</dt><dd class="num">{{ yFormat(summary.last.value, true) }}<small>{{ tally(summary.last) }}</small></dd></div>
        <div class="sealed">
          <dt>{{ t('封存集终评') }}<Tip align="right" :text="t('Controller 结束后由 Host 在封存集上运行，结果只进入报告，不参与选择。')" /></dt>
          <dd class="num"><template v-if="summary.sealed.length"><span v-for="(ev, i) in summary.sealed" :key="ev.id" class="sealed-item">
            <small v-if="summary.sealed.length > 1">{{ sealedName(ev, i, t) }}</small>{{ yFormat(ev.value, true) }}</span></template><template v-else>—</template></dd>
        </div>
      </dl>
    </div>
  </section>
</template>
<script setup>
import {computed, ref} from 'vue';
import LineChart from './LineChart.vue';
import Tip from './Tip.vue';
import {t} from '../app/i18n.js';
import {num, pct, pctTick, splitName, tick} from '../app/format.js';
import {bestSoFar, resultSummary, sealedName, selectionSplit} from '../app/model.js';
const props = defineProps({view: {type: Object, required: true}, selected: {type: String, default: ''}});
const emit = defineEmits(['select']);
// Fitted by default: scores that move between 0.91 and 0.94 must not look flat. The choice is remembered.
const fit = ref(true);
try { fit.value = localStorage.getItem('rsimonitor.quality.fit') !== 'false'; } catch { /* optional */ }
function setFit(value) {
  fit.value = value;
  try { localStorage.setItem('rsimonitor.quality.fit', String(value)); } catch { /* optional */ }
}
// Color follows the split, never its rank, so filtering never repaints a line.
const SPLIT_COLORS = {dev: 'var(--s1)', search: 'var(--s2)', train: 'var(--s3)'};
const ACTIONS = {applied: '已采用', selected: '已选中', kept: '保留原版本'};
const points = computed(() => props.view.evals.filter(ev => !ev.sealed && Number.isFinite(ev.value)));
const ratio = computed(() => points.value.every(ev => ev.value >= 0 && ev.value <= 1) && /accuracy|rate|pass|score/i.test(props.view.primary.name || ''));
const yFormat = (value, exact) => ratio.value ? (exact ? pct(value, 1) : pctTick(value)) : exact ? num(value) : tick(value);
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
  if (!first || best === first) return count > 1 ? t('之后 {p0} 次评测都没有超过首次的 {p1}', {p0: count - 1, p1: yFormat(first.value, true)}) : '';
  const gain = best.value - first.value;
  const at = best.op ? t('（操作 #{p0}{p1}）', {p0: best.op.index + 1, p1: Number.isFinite(best.op.phaseRound) ? '，' + t('第 {p0} 轮', {p0: best.op.phaseRound}) : ''}) : '';
  const text = t('最好 {p0}{p1}，比首次 {p2} {p3}', {p0: yFormat(best.value, true), p1: at, p2: yFormat(first.value, true),
    p3: (gain >= 0 ? t('高 ') : t('低 ')) + (ratio.value ? (Math.abs(gain) * 100).toFixed(1) + ' pt' : num(Math.abs(gain)))});
  // On the same item count, say how many more items were right: 0.3 pt on 300 items is one item.
  const items = Number.isFinite(best.correct) && Number.isFinite(first.correct) && best.count === first.count ? best.correct - first.correct : null;
  return items === null ? text : text + t('（{p0} {p1} 题，共 {p2} 题）', {p0: items >= 0 ? t('多答对') : t('少答对'), p1: Math.abs(items), p2: best.count});
});
</script>
<style scoped>
.headline { font-size: 17px; font-weight: 600; letter-spacing: -.015em; margin: 0 0 12px; }
.summary { display: flex; flex-wrap: wrap; gap: 8px 32px; margin: 14px 0 0; padding-top: 12px; border-top: .5px solid var(--line); }
.summary dt { font-size: 12px; color: var(--ink-3); }
.summary dd { margin: 0; font-size: 17px; font-weight: 600; letter-spacing: -.01em; }
.summary small { font-size: 12px; font-weight: 400; color: var(--ink-3); margin-left: 6px; }
.summary .sealed { margin-left: auto; }
.sealed-item + .sealed-item { margin-left: 14px; }
.sealed-item small { margin: 0 4px 0 0; }
.summary em { font-style: normal; font-size: 10.5px; font-weight: 600; color: var(--host); background: color-mix(in srgb, var(--host) 13%, transparent); border-radius: 4px; padding: 0 5px; margin-left: 4px; }
@media (max-width: 640px) { .summary .sealed { margin-left: 0; } }
</style>
