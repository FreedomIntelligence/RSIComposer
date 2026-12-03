<template>
  <div ref="box" class="chart">
    <div v-if="series.length > 1 || ringNote || xLabel" class="legend">
      <template v-if="series.length > 1"><span v-for="item in series" :key="item.key"><i :style="{background: item.color}"></i>{{ item.label }}</span></template>
      <span v-if="ringNote"><i class="ring"></i>{{ ringNote }}</span>
      <span v-if="xLabel" class="axis-caption">{{ t('横轴：{p0}', {p0: xLabel}) }}</span>
    </div>
    <svg :viewBox="`0 0 ${width} ${height}`" :height="height" role="img" :aria-label="label"
      @pointermove="hover" @pointerleave="tip = null" @click="pick">
      <g class="grid">
        <template v-for="tick in yTicks" :key="'y' + tick">
          <line :x1="M.l" :x2="width - M.r" :y1="Y(tick)" :y2="Y(tick)" />
          <text :x="M.l - 6" :y="Y(tick) + 4" text-anchor="end">{{ yFormat(tick) }}</text>
        </template>
        <text v-for="tick in xTicks" :key="'x' + tick" :x="X(tick)" :y="height - 6" text-anchor="middle">{{ xFormat(tick) }}</text>
      </g>
      <path v-for="item in drawn" :key="'l' + item.key" :d="item.path" fill="none" :stroke="item.color" stroke-width="2"
        stroke-linejoin="round" stroke-linecap="round" :opacity="item.faded ? .35 : 1" />
      <path v-for="item in drawn.filter(s => s.smooth)" :key="'s' + item.key" :d="item.smooth" fill="none" :stroke="item.color" stroke-width="2" />
      <template v-for="item in drawn" :key="'m' + item.key">
        <template v-if="item.markers">
          <circle v-for="point in item.points.filter(p => p.ring)" :key="'r' + point.id" :cx="X(point.x)" :cy="Y(point.y)" r="8"
            fill="none" class="ring-mark" stroke-width="2" />
          <circle v-for="point in item.points" :key="point.id ?? point.x" :cx="X(point.x)" :cy="Y(point.y)"
            :r="point.id && point.id === selected ? 5.5 : 3.5" :fill="item.color" class="mark" stroke-width="2" />
        </template>
      </template>
      <text v-for="end in ends" :key="'e' + end.key" :x="end.x" :y="end.y" class="end-label">{{ end.text }}</text>
      <g v-if="tip">
        <line :x1="tip.px" :x2="tip.px" :y1="M.t" :y2="height - M.b" class="crosshair" />
        <circle v-for="hit in tip.hits" :key="hit.key" :cx="tip.px" :cy="Y(hit.point.y)" r="4" :fill="hit.color" class="mark" stroke-width="2" />
      </g>
    </svg>
    <div v-if="tip" class="tip" :style="tipStyle">
      <div class="tip-head">{{ tip.title }}</div>
      <div v-for="hit in tip.hits" :key="hit.key" class="tip-row">
        <i :style="{background: hit.color}"></i><span>{{ hit.label }}</span><b>{{ yFormat(hit.point.y, true) }}</b>
      </div>
      <div v-if="tip.note" class="tip-note">{{ tip.note }}</div>
    </div>
  </div>
</template>
<script setup>
/** Multi-series line chart: one y-scale, recessive grid, crosshair tooltip, optional point picking. */
import {computed, onBeforeUnmount, onMounted, ref} from 'vue';
import {t} from '../app/i18n.js';
import {tick} from '../app/format.js';
const props = defineProps({
  series: {type: Array, required: true},       // [{key, label, color, points: [{x, y, id?, ring?, note?}]}]
  height: {type: Number, default: 220},
  label: {type: String, default: ''},
  xLabel: {type: String, default: ''},
  yDomain: {type: Array, default: null},       // e.g. [0, 1]; otherwise from the data
  yFormat: {type: Function, default: tick},     // (value, exact) => text; exact is false for axis ticks
  xFormat: {type: Function, default: tick},
  xTitle: {type: Function, default: x => String(x)},
  selected: {type: String, default: ''},
  ringNote: {type: String, default: ''},
  smoothing: {type: Number, default: 0},       // EMA weight; draws raw lines faded beneath
  directLabels: {type: Boolean, default: true},
  integerX: {type: Boolean, default: false},   // x is an index: ticks only on whole numbers
});
const emit = defineEmits(['pick']);
const box = ref(null), width = ref(600), tip = ref(null);
let observer;
onMounted(() => {
  observer = new ResizeObserver(([entry]) => { width.value = Math.max(240, Math.round(entry.contentRect.width)); });
  observer.observe(box.value);
});
onBeforeUnmount(() => observer?.disconnect());

// Line-end labels only when every line ends at the same x and there is room; the legend names lines otherwise.
const showEnds = computed(() => {
  if (!props.directLabels || props.series.length > 4 || !props.series.length || width.value < 480) return false;
  const lasts = props.series.filter(item => item.points.length).map(item => Math.max(...item.points.map(p => p.x)));
  return lasts.length > 0 && lasts.every(x => x === lasts[0]) && !(props.series.length === 1 && !props.series[0].label);
});
const labelRoom = computed(() => showEnds.value
  ? Math.min(90, 12 + Math.max(0, ...props.series.map(item => String(item.label).length)) * 7) : 12);
const M = computed(() => ({l: 46, r: labelRoom.value, t: 10, b: 24}));
const all = computed(() => props.series.flatMap(item => item.points));
function nice(lo, hi, count = 4) {
  if (!(hi > lo)) { const pad = Math.abs(lo) * .1 || 1; lo -= pad; hi += pad; }
  const raw = (hi - lo) / count, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map(f => f * mag).find(s => s >= raw);
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) ticks.push(Number(v.toPrecision(12)));
  return {lo: Math.min(lo, ticks[0]), hi: Math.max(hi, ticks.at(-1)), ticks};
}
const yScale = computed(() => {
  if (props.yDomain) return nice(props.yDomain[0], props.yDomain[1]);
  const ys = all.value.map(p => p.y);
  if (!ys.length) return nice(0, 1);
  const scale = nice(Math.min(...ys), Math.max(...ys));
  // Counts, seconds and losses are never negative; do not draw a negative axis for them.
  if (Math.min(...ys) >= 0 && scale.lo < 0) return nice(0, Math.max(...ys) || 1);
  return scale;
});
const xRange = computed(() => {
  const xs = all.value.map(p => p.x);
  return xs.length ? [Math.min(...xs), Math.max(...xs)] : [0, 1];
});
const yTicks = computed(() => yScale.value.ticks);
const xTicks = computed(() => {
  const [lo, hi] = xRange.value;
  if (hi === lo) return [lo];
  const room = Math.max(2, Math.floor((width.value - M.value.l - M.value.r) / 90));
  const ticks = nice(lo, hi, Math.min(room, props.integerX ? hi - lo : room)).ticks.filter(v => v >= lo && v <= hi);
  return props.integerX ? ticks.filter(Number.isInteger) : ticks;
});
function X(x) {
  const [lo, hi] = xRange.value;
  return M.value.l + (hi === lo ? .5 : (x - lo) / (hi - lo)) * (width.value - M.value.l - M.value.r);
}
function Y(y) {
  const {lo, hi} = yScale.value;
  return M.value.t + (1 - (y - lo) / (hi - lo)) * (props.height - M.value.t - M.value.b);
}
const path = points => points.map((p, i) => (i ? 'L' : 'M') + X(p.x).toFixed(1) + ' ' + Y(p.y).toFixed(1)).join('');
function ema(points, weight) {
  let last;
  return points.map(p => ({...p, y: last = last === undefined ? p.y : last * weight + p.y * (1 - weight)}));
}
const drawn = computed(() => props.series.map(item => {
  const points = [...item.points].sort((a, b) => a.x - b.x);
  const smooth = props.smoothing > 0 && points.length > 2 ? path(ema(points, props.smoothing)) : null;
  return {...item, points, path: path(points), smooth, faded: Boolean(smooth),
    markers: points.length <= Math.max(40, (width.value - 80) / 10)};
}));
const ends = computed(() => {
  if (!showEnds.value) return [];
  const list = drawn.value.filter(item => item.points.length).map(item => {
    const last = item.points.at(-1);
    return {key: item.key, x: X(last.x) + (last.ring ? 13 : 8), y: Y(last.y) + 4, text: item.label};
  }).sort((a, b) => a.y - b.y);
  for (let i = 1; i < list.length; i++) list[i].y = Math.max(list[i].y, list[i - 1].y + 13);
  return list;
});
function locate(event) {
  const rect = event.currentTarget.getBoundingClientRect();
  return {x: (event.clientX - rect.left) * width.value / rect.width, y: (event.clientY - rect.top) * props.height / rect.height};
}
function hover(event) {
  if (!all.value.length) return;
  const {x: px} = locate(event);
  let nearest = null;
  for (const p of all.value) if (!nearest || Math.abs(X(p.x) - px) < Math.abs(X(nearest.x) - px)) nearest = p;
  const hits = drawn.value.map(item => {
    let best = null;
    for (const p of item.points) if (!best || Math.abs(p.x - nearest.x) < Math.abs(best.x - nearest.x)) best = p;
    return best && Math.abs(X(best.x) - X(nearest.x)) < 24 ? {key: item.key, label: item.label, color: item.color, point: best} : null;
  }).filter(Boolean);
  tip.value = {px: X(nearest.x), title: props.xTitle(nearest.x), hits, note: hits.length === 1 ? hits[0].point.note : nearest.note};
}
function pick(event) {
  const {x, y} = locate(event);
  let best = null, distance = 18;
  for (const p of all.value) {
    const d = Math.hypot(X(p.x) - x, Y(p.y) - y);
    if (p.id && d < distance) { best = p; distance = d; }
  }
  if (best) emit('pick', best);
}
const tipStyle = computed(() => {
  const right = tip.value.px > width.value * .62;
  return right ? {right: `${width.value - tip.value.px + 12}px`, top: '28px'} : {left: `${tip.value.px + 12}px`, top: '28px'};
});
</script>
<style scoped>
.chart { position: relative; min-width: 0; }
svg { display: block; width: 100%; overflow: visible; touch-action: pan-y; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 12px; color: var(--ink-2); margin-bottom: 6px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend i { width: 14px; height: 2px; border-radius: 1px; }
.axis-caption { margin-left: auto; color: var(--ink-3); }
.legend i.ring { width: 10px; height: 10px; border-radius: 50%; border: 2px solid var(--ink); background: none; }
.grid line { stroke: var(--line); }
.grid text, .end-label { font: 11px var(--mono); fill: var(--ink-3); }
.end-label { fill: var(--ink-2); font-family: var(--sans); }
.axis-name { font-family: var(--sans); }
.mark { stroke: var(--panel); }
.ring-mark { stroke: var(--ink); }
.crosshair { stroke: var(--line-strong); stroke-dasharray: 3 3; }
.tip { position: absolute; z-index: 5; pointer-events: none; min-width: 140px; max-width: 280px; padding: 7px 9px; border-radius: 6px;
  background: var(--tip-bg); color: var(--tip-ink); font-size: 12px; line-height: 1.45; box-shadow: 0 4px 14px rgb(0 0 0 / .18); }
.tip-head { color: var(--tip-muted); margin-bottom: 3px; }
.tip-row { display: grid; grid-template-columns: 10px 1fr auto; align-items: center; gap: 6px; }
.tip-row i { width: 8px; height: 8px; border-radius: 50%; }
.tip-row span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.tip-row b { font-family: var(--mono); font-weight: 500; }
.tip-note { color: var(--tip-muted); margin-top: 3px; white-space: pre-line; }
</style>
