<template>
  <div class="head">
    <h1>{{ t('对比') }}<Tip :text="t('在左侧勾选 2–6 个实验。每个实验的颜色固定，不随排序变化。')" /></h1>
  </div>
  <p v-if="views.length < 2" class="empty card pad">{{ t('至少勾选两个实验才能对比') }}</p>
  <template v-else>
    <section class="card">
      <header><h2>{{ t('概况') }}</h2></header>
      <div class="table-wrap">
        <table>
          <thead><tr><th>{{ t('实验') }}</th><th>{{ t('状态') }}</th><th>{{ t('方法') }}</th><th class="r">{{ t('决策步') }}</th><th class="r">{{ t('操作 / 失败') }}</th>
            <th class="r">{{ t('首次') }}<Tip align="right" :text="t('首次 / 最好取各实验选择所用 split（有验证集时用验证集）上的主指标；主指标或 split 不同的实验不能直接比较。')" /></th><th class="r">{{ t('最好') }}</th><th class="r">{{ t('封存集终评') }}</th><th class="r">{{ t('运行时长') }}</th></tr></thead>
          <tbody>
            <tr v-for="item in views" :key="item.id">
              <td><i class="swatch" :style="{background: item.color}"></i><button type="button" class="link" @click="selectRun(item.id)">{{ item.view.snap.experiment_name || item.id }}</button>
                <span v-if="item.view.snap.simulated" class="flag tiny">mock</span></td>
              <td><StatusPill :status="item.view.snap.status" /></td>
              <td class="mono">{{ item.view.snap.config?.method || '—' }}</td>
              <td class="r num">{{ item.view.budget.steps.used }}{{ item.view.budget.steps.limit ? ' / ' + item.view.budget.steps.limit : '' }}</td>
              <td class="r num">{{ item.view.ops.length }} / <span :class="{bad: item.view.failed}">{{ item.view.failed }}</span></td>
              <td class="r num">{{ score(item, item.summary.first) }}</td>
              <td class="r num strong">{{ score(item, item.summary.best) }}</td>
              <td class="r num">{{ item.summary.sealed.length ? item.summary.sealed.map(ev => score(item, ev)).join(' / ') : '—' }}</td>
              <td class="r num">{{ duration(item.view.snap.workflow?.elapsed_seconds) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
    <section class="card">
      <header><h2>{{ t('主指标走势') }}</h2><span class="note">{{ primaryNote }}</span><span class="space"></span>
        <div class="seg" role="group" :aria-label="t('横轴')">
          <button v-for="[key, name] in AXES" :key="key" type="button" :aria-pressed="axis === key" @click="axis = key">{{ t(name) }}</button>
        </div>
      </header>
      <div class="body">
        <LineChart v-if="primarySeries.some(s => s.points.length)" :key="axis" :series="primarySeries" :height="260" :y-format="metricFormat(primaryName)"
          v-bind="axisProps" :label="t('主指标走势')" />
        <p v-else class="empty">{{ t('所选实验还没有可比较的评测') }}</p>
      </div>
    </section>
    <section class="card">
      <header><h2>{{ t('任意指标') }}</h2><span class="space"></span>
        <select id="compare-metric" v-model="metric" :aria-label="t('选择指标')">
          <option v-for="name in sharedMetrics" :key="name" :value="name">{{ name }}</option>
        </select>
      </header>
      <div class="body">
        <LineChart v-if="metric && metricSeries.some(s => s.points.length)" :series="metricSeries" :height="240" :y-format="metricFormat(metric)"
          :x-title="x => t('第 {p0} 步', {p0: x})" :x-label="t('上报步数（无步数时为观测序号）')" :label="metric" />
        <p v-else class="empty">{{ t('所选实验没有共同上报的指标') }}</p>
      </div>
    </section>
  </template>
</template>
<script setup>
import {computed, ref, watch} from 'vue';
import LineChart from '../components/LineChart.vue';
import StatusPill from '../components/StatusPill.vue';
import Tip from '../components/Tip.vue';
import {t} from '../app/i18n.js';
import {duration, metricFormat, metricText, splitName} from '../app/format.js';
import {derive, metricGroups, resultSummary, selectionSplit} from '../app/model.js';
import {compared, selectRun, store} from '../app/store.js';
const COLORS = ['var(--s1)', 'var(--s2)', 'var(--s3)', 'var(--s4)', 'var(--s5)', 'var(--s6)'];
const views = computed(() => store.compareIds.map((id, i) => {
  const snap = compared.value.get(id);
  if (!snap) return null;
  const view = derive(snap), split = selectionSplit(view);
  return {id, view, split, color: COLORS[i], summary: resultSummary(view, split)};
}).filter(Boolean));
const primaryName = computed(() => views.value[0]?.view.primary.name);
const primaryNote = computed(() => {
  const names = new Set(views.value.map(item => item.view.primary.name)), splits = new Set(views.value.map(item => item.split));
  return names.size > 1 || splits.size > 1 ? t('注意：主指标或 split 不一致（{p0}）', {p0: views.value.map(item => `${item.view.primary.name}@${splitName(item.split)}`).join('，')})
    : `${primaryName.value} · ${splitName([...splits][0])}`;
});
const score = (item, ev) => ev && Number.isFinite(ev.value) ? metricText(item.view.primary.name, ev.value) : '—';
const label = item => item.view.snap.experiment_name || item.id;
// The same scores against what they cost: evaluations, Controller decisions or wall-clock time.
const AXES = [['index', '评测序号'], ['step', '决策步'], ['time', '运行时间']];
const axis = ref('index');
const axisProps = computed(() => ({
  index: {integerX: true, xFormat: x => '#' + x, xTitle: x => t('第 {p0} 次评测', {p0: x}), xLabel: t('评测序号')},
  step: {integerX: true, xFormat: x => String(x), xTitle: x => t('第 {p0} 个决策', {p0: x}), xLabel: t('评测时已用的决策步')},
  time: {xFormat: x => duration(x), xTitle: x => duration(x), xLabel: t('评测时的运行时间')},
})[axis.value]);
/** How many Controller decisions had been made when an evaluation was taken: the one that called it, else by time. */
function decisionStep(view, ev) {
  const list = view.decisions.list;
  const issued = ev.op ? list.findIndex(decision => (decision.call_ids || []).includes(ev.op.id)) : -1;
  if (issued >= 0) return issued + 1;
  const at = Date.parse(ev.timestamp);
  return Number.isFinite(at) ? list.filter(decision => decision.at <= at).length : null;
}
function elapsedAt(view, ev) {
  if (Number.isFinite(ev.elapsed_seconds)) return ev.elapsed_seconds;
  const at = Date.parse(ev.timestamp);
  return Number.isFinite(at) && view.start ? (at - view.start) / 1000 : null;
}
const primarySeries = computed(() => views.value.map(item => ({key: item.id, label: label(item), color: item.color,
  points: item.view.evals.filter(ev => !ev.sealed && ev.split === item.split && Number.isFinite(ev.value))
    .map((ev, i) => ({x: axis.value === 'step' ? decisionStep(item.view, ev) : axis.value === 'time' ? elapsedAt(item.view, ev) : i + 1, y: ev.value}))
    .filter(p => Number.isFinite(p.x))})));
const groupsOf = computed(() => views.value.map(item => metricGroups(item.view.snap)));
const sharedMetrics = computed(() => {
  const [first, ...rest] = groupsOf.value;
  return first ? [...first.keys()].filter(name => rest.every(group => group.has(name))).sort() : [];
});
const metric = ref('');
watch(sharedMetrics, names => { if (!names.includes(metric.value)) metric.value = names[0] || ''; }, {immediate: true});
const metricSeries = computed(() => views.value.map((item, i) => {
  const points = groupsOf.value[i].get(metric.value) || [];
  const stepped = points.some(p => Number.isFinite(p.step));
  return {key: item.id, label: label(item), color: item.color,
    points: points.map((p, k) => ({x: stepped ? p.step : k + 1, y: p.value})).filter(p => Number.isFinite(p.x))};
}));
</script>
<style scoped>
.head h1 { font-size: 26px; font-weight: 600; letter-spacing: -.02em; margin: 0; }
.sub { color: var(--ink-2); font-size: 13px; margin: 3px 0 0; }
.pad { padding: 16px; }
.table-wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; }
th, td { padding: 8px 12px; border-bottom: .5px solid var(--line); font-size: 13px; text-align: left; white-space: nowrap; }
th { font-weight: 500; font-size: 12px; color: var(--ink-3); }
.r { text-align: right; }
.swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 8px; vertical-align: middle; }
.link { color: var(--ink); font-weight: 500; text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 3px; }
.tiny { font-size: 11px; padding: 0 5px; margin-left: 6px; }
.strong { font-weight: 600; }
select { padding: 5px 10px; border: 0; border-radius: 8px; background: var(--sunk); font: 12px var(--mono); max-width: 100%; }
</style>
