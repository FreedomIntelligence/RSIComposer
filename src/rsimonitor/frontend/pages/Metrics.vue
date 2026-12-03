<template>
  <section class="card">
    <header>
      <h2>{{ t('指标') }}</h2><span class="note">{{ t('{p0} 个指标 · 来自 rsicomposer.log、observe 和回执', {p0: names.length}) }}</span>
      <span class="space"></span>
      <input id="metric-search" v-model="query" type="search" class="search" :placeholder="t('筛选指标')" :aria-label="t('筛选指标')">
      <div class="seg" role="group" :aria-label="t('横轴')">
        <button v-for="[key, label] in axes" :key="key" type="button" :aria-pressed="axis === key" @click="axis = key">{{ t(label) }}</button>
      </div>
      <div class="seg" role="group" :aria-label="t('平滑')">
        <button v-for="value in [0, .6, .9]" :key="value" type="button" :aria-pressed="smoothing === value" @click="smoothing = value">
          {{ value ? 'EMA ' + value : t('不平滑') }}</button>
      </div>
    </header>
    <p v-if="view.snap.history_window?.truncated" class="window-note">{{ t('快照只保留最近的指标点；完整记录在运行目录的 observations.jsonl') }}</p>
    <div class="body">
      <p v-if="!names.length" class="empty">{{ t('还没有指标。在代码里调用 rsicomposer.log({...}) 就会出现在这里。') }}</p>
      <section v-for="group in groups" :key="group.name" class="group">
        <h3>{{ group.name || t('未分组') }} <span class="faint">{{ group.charts.length }}</span></h3>
        <div class="grid">
          <article v-for="chart in group.charts" :key="chart.name" class="mcard">
            <header><span class="mono">{{ chart.short }}</span><b class="num">{{ metricText(chart.name, chart.last) }}</b>
              <button type="button" class="ghost expand" :title="t('放大')" :aria-label="t('放大 {p0}', {p0: chart.name})" @click="expanded = chart.name"><Icon name="maximize-2" /></button></header>
            <LineChart :series="chart.series" :height="170" :integer-x="axis !== 'elapsed'" :smoothing="smoothing" :direct-labels="false"
              :y-format="metricFormat(chart.name)" :x-title="xTitle" :label="chart.name" />
            <p class="faint small num">{{ t('{p0} 个点', {p0: chart.count}) }}<template v-if="chart.folded"> · {{ t('只画前 {p0} 个序列', {p0: MAX_SERIES}) }}</template></p>
          </article>
        </div>
      </section>
    </div>
  </section>
  <div v-if="big" class="overlay" @click.self="expanded = ''">
    <section class="card big" role="dialog" aria-modal="true" :aria-label="big.name">
      <header><h2 class="mono">{{ big.name }}</h2><span class="note">{{ t('拖动框选放大，双击还原') }}</span><span class="space"></span>
        <button type="button" class="ghost" :aria-label="t('关闭')" @click="expanded = ''"><Icon name="x" /></button></header>
      <div class="body">
        <LineChart :series="big.series" :height="440" :smoothing="smoothing" :direct-labels="false" :integer-x="axis !== 'elapsed'"
          :y-format="metricFormat(big.name)" :x-title="xTitle" :label="big.name" />
      </div>
    </section>
  </div>
</template>
<script setup>
import {computed, onBeforeUnmount, onMounted, ref, watch} from 'vue';
import Icon from '../components/Icon.vue';
import LineChart from '../components/LineChart.vue';
import {t} from '../app/i18n.js';
import {duration, metricFormat, metricText} from '../app/format.js';
import {metricGroups, namespaceOf} from '../app/model.js';
const props = defineProps({view: {type: Object, required: true}});
const MAX_SERIES = 8, COLORS = ['var(--s1)', 'var(--s2)', 'var(--s3)', 'var(--s4)', 'var(--s5)', 'var(--s6)', 'var(--s7)', 'var(--s8)'];
const query = ref(''), smoothing = ref(0), expanded = ref('');
const byName = computed(() => metricGroups(props.view.snap));
const names = computed(() => [...byName.value.keys()].sort());
const hasStep = computed(() => [...byName.value.values()].some(points => points.some(p => Number.isFinite(p.step))));
const axes = computed(() => [...(hasStep.value ? [['step', '上报步数']] : []), ['order', '观测序号'], ['elapsed', '运行时间']]);
const axis = ref('order');
watch(hasStep, has => { if (has && axis.value === 'order') axis.value = 'step'; }, {immediate: true});
const xOf = (point, ordinal) => axis.value === 'step' ? point.step : axis.value === 'elapsed' ? point.elapsed_seconds : ordinal;
const xTitle = x => axis.value === 'step' ? t('第 {p0} 步', {p0: x}) : axis.value === 'elapsed' ? duration(x) : t('第 {p0} 个观测', {p0: x});
function chartOf(name) {
  const points = byName.value.get(name), bySeries = new Map();
  for (const point of points) {
    const key = typeof point.series === 'string' ? point.series : '';
    if (!bySeries.has(key)) bySeries.set(key, []);
    bySeries.get(key).push(point);
  }
  const keys = [...bySeries.keys()].sort((a, b) => a.localeCompare(b, undefined, {numeric: true}));
  const series = keys.slice(0, MAX_SERIES).map((key, i) => ({key: key || name, label: key || name, color: COLORS[i],
    points: bySeries.get(key).map((p, ordinal) => ({x: xOf(p, ordinal + 1), y: p.value})).filter(p => Number.isFinite(p.x))}));
  return {name, short: name.slice(name.lastIndexOf('/') + 1), series, last: points.at(-1).value, count: points.length, folded: keys.length > MAX_SERIES};
}
const closeOnEscape = event => { if (event.key === 'Escape' && expanded.value) { expanded.value = ''; event.stopPropagation(); } };
onMounted(() => addEventListener('keydown', closeOnEscape, true));
onBeforeUnmount(() => removeEventListener('keydown', closeOnEscape, true));
const big = computed(() => expanded.value && byName.value.has(expanded.value) ? chartOf(expanded.value) : null);
const groups = computed(() => {
  const needle = query.value.trim().toLowerCase(), map = new Map();
  for (const name of names.value) {
    if (needle && !name.toLowerCase().includes(needle)) continue;
    const group = namespaceOf(name);
    if (!map.has(group)) map.set(group, []);
    map.get(group).push(chartOf(name));
  }
  return [...map].sort((a, b) => (a[0] === '') - (b[0] === '') || a[0].localeCompare(b[0])).map(([name, charts]) => ({name, charts}));
});
</script>
<style scoped>
.group + .group { margin-top: 22px; }
.group h3 { font-size: 13px; font-weight: 600; margin: 0 0 10px; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 12px; }
.mcard { background: var(--sunk); border-radius: 12px; padding: 12px 14px; min-width: 0; }
.mcard header { display: flex; gap: 8px; align-items: baseline; margin-bottom: 6px; }
.mcard header span { font-size: 12px; color: var(--ink-2); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; }
.mcard header b { font-size: 15px; font-weight: 600; }
.expand { min-width: 24px; height: 24px; align-self: center; }
.small { font-size: 11px; margin: 4px 0 0; }
.window-note { margin: 0 20px 6px; padding: 6px 10px; font-size: 12px; color: var(--warn); background: var(--warn-soft); border-radius: 8px; }
.overlay { position: fixed; inset: 0; z-index: 40; display: grid; place-items: center; padding: 24px; background: rgba(0, 0, 0, .3);
  -webkit-backdrop-filter: blur(4px); backdrop-filter: blur(4px); }
.big { width: min(1100px, 100%); box-shadow: 0 24px 80px rgba(0, 0, 0, .3); }
.big h2 { font-size: 14px; }
</style>
