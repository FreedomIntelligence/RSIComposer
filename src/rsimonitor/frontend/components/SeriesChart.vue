<template>
  <article class="chart-card">
    <header><div><h3>{{ title }}</h3><p v-if="context" class="series-context">{{ context }}</p></div>
      <span v-if="value" class="chart-value num">{{ value }}</span></header>
    <div ref="host" class="chart-wrap" role="img" :aria-label="title"></div>
    <footer v-if="axisLabel">{{ axisLabel }}</footer>
  </article>
</template>
<script setup>
/** The one small-chart implementation outside the metric workspace; same engine (G2Plot) as the workspace. */
import {ref, watch, onMounted, onBeforeUnmount} from 'vue';
import {Line} from '@antv/g2plot';
import {formatMetric} from '../app/insight.js';
const props = defineProps({
  title: {type: String, required: true}, value: {type: String, default: ''}, sets: {type: Array, required: true},
  definition: {type: Object, default: null}, axisLabel: {type: String, default: ''}, context: {type: String, default: ''},
});
const COLORS = ['#1f5caa', '#14705a', '#a04f20', '#785982', '#3b7785', '#7d6636', '#a64968'];
const host = ref(null);
let plot = null;
const rows = () => props.sets.flatMap(set => set.points.map(point => ({x: point.x, y: point.y, series: set.name})));
const label = value => formatMetric(Number(value), props.definition);
// Fit the axis to the data with a little headroom: a zero-based axis flattens small but real changes.
function range(data) {
  const values = data.map(row => row.y);
  if (!values.length) return {nice: true};
  const low = Math.min(...values), high = Math.max(...values), pad = (high - low || Math.abs(high) || 1) * 0.25;
  if (['percent', 'ratio'].includes(props.definition?.unit) && low >= 0 && high <= 1) {
    const min = Math.max(0, Math.floor((low - pad) * 20) / 20);
    const max = Math.min(1, Math.ceil((high + pad) * 20) / 20);
    return {min, max, nice: false};
  }
  return {min: low >= 0 ? Math.max(0, low - pad) : low - pad, max: high + pad, nice: true};
}
function draw() {
  const data = rows();
  const axis = {style: {fontSize: 12, fill: '#535d6b'}};
  const options = {
    data, xField: 'x', yField: 'y', seriesField: 'series', color: COLORS, autoFit: true, animation: false,
    padding: 'auto', legend: props.sets.length > 1 ? {position: 'bottom'} : false, lineStyle: {lineWidth: 2.25},
    meta: {x: {type: 'linear', nice: true, tickInterval: data.length < 12 && data.every((row, index) => !index
      || row.x === data[index - 1].x + 1) ? 1 : undefined}, y: range(data)},
    xAxis: {label: axis, line: {style: {stroke: '#dfe4ea'}}, tickLine: null},
    yAxis: {label: {...axis, formatter: label}, grid: {line: {style: {stroke: '#e9edf1'}}}},
    point: data.length < 60 ? {size: 3, shape: 'circle'} : false,
    tooltip: {formatter: datum => ({name: datum.series, value: label(datum.y)})},
  };
  if (plot) { plot.update(options); return; }
  plot = new Line(host.value, options);
  plot.render();
}
onMounted(draw);
watch([() => props.sets, () => props.definition], draw);
onBeforeUnmount(() => { plot?.destroy(); plot = null; });
</script>
<style scoped>
.series-context { color: var(--muted); margin-top: 2px; font-size: var(--text-small); }
</style>
