<template>
  <section class="trend-section" aria-labelledby="trend-heading">
    <div class="trend-toolbar">
      <h2 id="trend-heading">{{ t('评测趋势') }}</h2>
      <ChoiceSelect v-if="!loading && active && series.length > 1" v-model="selected" class="trend-picker"
        icon="chart-no-axes-combined" :label="t('切换评测序列')" :options="seriesOptions" />
    </div>
    <p v-if="loading" class="trend-empty muted" role="status">{{ t('正在读取评测记录') }}</p>
    <template v-else-if="active">
      <SeriesChart :key="`chart:${active.key}`" class="trend-chart" :title="titleOf(active)" :context="context"
        :sets="sets" :definition="active.definition" :axis-label="axis" />
      <details class="trend-data" :key="active.key">
        <summary><Icon name="table-2" />{{ t('查看趋势数据') }}<Icon class="trend-chevron" name="chevron-down" /></summary>
        <DataTable :headers="[axis, labelOf(active), t('答对 / 总数')]" :numeric="[0, 1, 2]" :rows="tableRows" />
      </details>
    </template>
    <p v-else class="trend-empty muted">{{ t('暂无可绘制的评测趋势') }}</p>
  </section>
</template>
<script setup>
import {computed, ref, watchEffect} from 'vue';
import ChoiceSelect from './ChoiceSelect.vue';
import DataTable from './DataTable.vue';
import Icon from './Icon.vue';
import SeriesChart from './SeriesChart.vue';
import {benchmarkLabel, formatMetric} from '../app/insight.js';
import {t} from '../app/i18n.js';

const props = defineProps({series: {type: Array, required: true}, loading: Boolean});
const selected = ref('');
watchEffect(() => {
  if (!props.series.some(item => item.key === selected.value)) selected.value = props.series[0]?.key || '';
});
const active = computed(() => props.series.find(item => item.key === selected.value));
const titleOf = item => [benchmarkLabel(item.benchmark || ''), t(item.kind === 'incumbent' ? '采纳版本表现' : '验证集')]
  .filter(Boolean).join(' · ');
const labelOf = item => t(item.definition.label || item.metric);
const rangeOf = item => item.byRound ? t('第 {p0}–{p1} 轮', {p0: item.points[0].x, p1: item.points.at(-1).x}) : '';
const detailOf = item => [labelOf(item), rangeOf(item), item.model,
  item.scorer || item.protocol || item.key === 'incumbent' ? '' : t('未记录评测协议')].filter(Boolean).join(' · ');
const seriesOptions = computed(() => props.series.map(item => ({value: item.key, label: titleOf(item), detail: detailOf(item)})));
const axis = computed(() => t(active.value.kind === 'incumbent' ? '版本次序' : active.value.byRound ? '轮次' : '评测次序'));
const sets = computed(() => [{name: labelOf(active.value), points: active.value.points}]);
const context = computed(() => [labelOf(active.value), rangeOf(active.value), t('{p0} 个数据点', {p0: active.value.points.length}),
  active.value.count ? t('每次 {p0} 个样本', {p0: active.value.count}) : ''].filter(Boolean).join(' · '));
const tableRows = computed(() => active.value.points.map(point => [point.x, formatMetric(point.y, active.value.definition),
  point.correct != null && point.count != null ? `${point.correct}/${point.count}` : '—']));
</script>
<style scoped>
.trend-section { min-width: 0; }
.trend-toolbar { min-height: 40px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px 12px; margin-bottom: 10px; }
.trend-picker { width: min(100%, 19rem); }
@media (max-width: 640px) { .trend-picker { width: 100%; } }
.trend-chart :deep(.chart-wrap) { height: clamp(210px, 25vw, 290px); }
.trend-data { border-bottom: 1px solid var(--line); color: var(--muted); margin-top: 6px; font-size: var(--text-small); }
.trend-data summary { display: flex; align-items: center; width: fit-content; min-height: 40px; padding: 0 4px; gap: 7px; cursor: pointer; list-style: none; }
.trend-data summary::-webkit-details-marker { display: none; }
.trend-data summary:hover { color: var(--accent); }
.trend-data :deep(svg) { width: 15px; height: 15px; }
.trend-chevron { transition: transform .16s ease; }
.trend-data[open] .trend-chevron { transform: rotate(180deg); }
.trend-data :deep(.table-wrap) { max-height: 16rem; overflow: auto; }
.trend-empty { padding: 18px 16px; border: 1px dashed var(--line); border-radius: var(--radius); font-size: var(--text-ui); }
</style>
