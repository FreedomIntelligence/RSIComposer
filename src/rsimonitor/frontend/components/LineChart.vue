<template>
  <div ref="box" class="chart">
    <div v-if="legend.length > 1 || ringNote || xLabel || zoomed || clipped" class="legend">
      <template v-if="legend.length > 1"><span v-for="item in legend" :key="item.key"><i :class="{dashed: item.dashed}" :style="{background: item.dashed ? 'none' : item.color, borderColor: item.color}"></i>{{ item.label }}</span></template>
      <span v-if="ringNote"><i class="ring"></i>{{ ringNote }}</span>
      <span v-if="clipped" class="clip-note">{{ t('{p0} 个离群点超出纵轴，以三角标在边缘', {p0: clipped}) }}</span>
      <span class="axis-caption">
        <button v-if="zoomed" type="button" class="reset" @click="zoom = null">{{ t('还原缩放') }}</button>
        <template v-if="xLabel">{{ t('横轴：{p0}', {p0: xLabel}) }}</template>
      </span>
    </div>
    <svg :viewBox="`0 0 ${width} ${height}`" :height="height" role="img" :aria-label="label"
      @pointerdown="startDrag" @pointermove="hover" @pointerup="endDrag" @pointerleave="leave" @click="pick" @dblclick="zoom = null">
      <g class="grid">
        <template v-for="tick in yTicks" :key="'y' + tick">
          <line :x1="M.l" :x2="width - M.r" :y1="Y(tick)" :y2="Y(tick)" />
          <text :x="M.l - 8" :y="Y(tick) + 4" text-anchor="end">{{ yFormat(tick, false) }}</text>
        </template>
        <text v-for="tick in xTicks" :key="'x' + tick" :x="X(tick)" :y="height - 6" text-anchor="middle">{{ xFormat(tick) }}</text>
      </g>
      <defs><clipPath :id="clipId"><rect :x="M.l - 6" :y="0" :width="width - M.l - M.r + 12" :height="height" /></clipPath></defs>
      <g :clip-path="`url(#${clipId})`">
        <path v-for="item in drawn" :key="'l' + item.key" :d="item.path" fill="none" :stroke="item.color" :stroke-width="item.step ? 1.5 : 2"
          :stroke-dasharray="item.dashed ? '4 4' : null" stroke-linejoin="round" stroke-linecap="round" :opacity="item.faded ? .3 : 1" />
        <path v-for="item in drawn.filter(s => s.smooth)" :key="'s' + item.key" :d="item.smooth" fill="none" :stroke="item.color" stroke-width="2" />
        <template v-for="item in drawn" :key="'m' + item.key">
          <template v-if="item.markers">
            <circle v-for="point in item.visible.filter(p => p.ring)" :key="'r' + point.id" :cx="X(point.x)" :cy="Y(point.y)" r="8"
              fill="none" class="ring-mark" stroke-width="1.5" />
            <template v-for="point in item.visible" :key="point.id ?? point.x">
              <path v-if="outside(point.y)" :d="edgeMark(point)" :fill="item.color" class="mark" stroke-width="1.5" />
              <circle v-else :cx="X(point.x)" :cy="Y(point.y)"
                :r="point.id && point.id === selected ? 5.5 : 3.5" :fill="item.color" class="mark" stroke-width="2" />
            </template>
          </template>
        </template>
      </g>
      <text v-for="end in ends" :key="'e' + end.key" :x="end.x" :y="end.y" class="end-label">{{ end.text }}</text>
      <rect v-if="drag && Math.abs(drag.to - drag.from) > 2" :x="Math.min(drag.from, drag.to)" :y="M.t" :width="Math.abs(drag.to - drag.from)"
        :height="height - M.t - M.b" class="brush" />
      <g v-if="tip && !drag">
        <line :x1="tip.px" :x2="tip.px" :y1="M.t" :y2="height - M.b" class="crosshair" />
        <circle v-for="hit in tip.hits" :key="hit.key" :cx="tip.px" :cy="Y(hit.point.y)" r="4" :fill="hit.color" class="mark" stroke-width="2" />
      </g>
    </svg>
    <div v-if="tip && !drag" class="tip" :style="tipStyle">
      <div class="tip-head">{{ tip.title }}</div>
      <div v-for="hit in tip.hits" :key="hit.key" class="tip-row">
        <i :style="{background: hit.color}"></i><span>{{ hit.label }}</span><b>{{ yFormat(hit.point.y, true) }}</b>
      </div>
      <div v-if="tip.note" class="tip-note">{{ tip.note }}</div>
    </div>
  </div>
</template>
<script setup>
/** Multi-series line chart: one y-scale, recessive grid, crosshair tooltip, point picking and brush zoom.
 *  A series may be a `step` line (e.g. best so far) or `dashed`; such series draw no markers. */
import {computed, onBeforeUnmount, onMounted, ref} from 'vue';
import {t} from '../app/i18n.js';
import {tick} from '../app/format.js';
const props = defineProps({
  series: {type: Array, required: true},       // [{key, label, color, points: [{x, y, id?, ring?, note?}], step?, dashed?}]
  height: {type: Number, default: 220},
  label: {type: String, default: ''},
  xLabel: {type: String, default: ''},
  yDomain: {type: Array, default: null},       // e.g. [0, 1]: the full range, or the bounds a fitted axis stays within
  fitY: {type: Boolean, default: true},        // fit the axis to the data (with margin) instead of showing all of yDomain
  yFormat: {type: Function, default: tick},     // (value, exact) => text; exact is false for axis ticks
  xFormat: {type: Function, default: tick},
  xTitle: {type: Function, default: x => String(x)},
  selected: {type: String, default: ''},
  ringNote: {type: String, default: ''},
  smoothing: {type: Number, default: 0},       // EMA weight; draws raw lines faded beneath
  directLabels: {type: Boolean, default: true},
  integerX: {type: Boolean, default: false},   // x is an index: ticks only on whole numbers
  zoomable: {type: Boolean, default: true},
  robustY: {type: Boolean, default: false},    // a fitted axis leaves out far outliers (drawn at the edge) so the bulk stays readable
});
const emit = defineEmits(['pick']);
const box = ref(null), width = ref(600), tip = ref(null), zoom = ref(null), drag = ref(null);
const clipId = 'clip' + Math.random().toString(36).slice(2, 9);
let observer, dragged = false;
onMounted(() => {
  observer = new ResizeObserver(([entry]) => { width.value = Math.max(240, Math.round(entry.contentRect.width)); });
  observer.observe(box.value);
});
onBeforeUnmount(() => observer?.disconnect());

const legend = computed(() => props.series.filter(item => item.label));
const zoomed = computed(() => Boolean(zoom.value));
const inRange = p => !zoom.value || (p.x >= zoom.value[0] && p.x <= zoom.value[1]);
const all = computed(() => props.series.flatMap(item => item.points).filter(inRange));
const pickable = computed(() => props.series.filter(item => !item.step).flatMap(item => item.points).filter(inRange));
// Line-end labels only when every line ends at the same x and there is room; the legend names lines otherwise.
const showEnds = computed(() => {
  const lines = props.series.filter(item => !item.step && item.points.length);
  if (!props.directLabels || zoomed.value || lines.length > 4 || !lines.length || width.value < 480) return false;
  const lasts = lines.map(item => Math.max(...item.points.map(p => p.x)));
  return lasts.every(x => x === lasts[0]) && !(lines.length === 1 && !lines[0].label);
});
const labelRoom = computed(() => showEnds.value
  ? Math.min(90, 12 + Math.max(0, ...props.series.map(item => String(item.label).length)) * 7) : 14);
const M = computed(() => ({l: 46, r: labelRoom.value, t: 10, b: 24}));
function nice(lo, hi, count = 4) {
  if (!(hi > lo)) { const pad = Math.abs(lo) * .1 || 1; lo -= pad; hi += pad; }
  const raw = (hi - lo) / count, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map(f => f * mag).find(s => s >= raw);
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) ticks.push(Number(v.toPrecision(12)));
  return {lo: Math.min(lo, ticks[0]), hi: Math.max(hi, ticks.at(-1)), ticks};
}
/** Bounds beyond which a value is a far outlier: median ± 3 spreads, where the spread never collapses to 0
 *  (most candidates may share one score). Step series (best so far) always stay inside. */
function fences(values) {
  if (values.length < 8) return null;
  const v = [...values].sort((a, b) => a - b), q = f => v[Math.round(f * (v.length - 1))];
  const spread = Math.max(q(.75) - q(.25), (q(.9) - q(.1)) / 2.56, Math.abs(q(.5)) * .01);
  return spread > 0 ? [q(.5) - 3 * spread, q(.5) + 3 * spread] : null;
}
const yScale = computed(() => {
  if (props.yDomain && !props.fitY && !zoomed.value) return nice(props.yDomain[0], props.yDomain[1]);
  let ys = all.value.map(p => p.y);
  const bounds = props.robustY && props.fitY ? fences(props.series.filter(item => !item.step).flatMap(item => item.points).filter(inRange).map(p => p.y)) : null;
  if (bounds) {
    const kept = props.series.flatMap(item => item.points.filter(inRange).filter(p => item.step || (p.y >= bounds[0] && p.y <= bounds[1])));
    if (kept.length) ys = kept.map(p => p.y);
  }
  if (!ys.length) return props.yDomain ? nice(props.yDomain[0], props.yDomain[1]) : nice(0, 1);
  // Fit the data with a margin, so a small change near the top (0.91 -> 0.94) is visible rather than flat.
  let lo = Math.min(...ys), hi = Math.max(...ys);
  // 20% of the data range above and below. A flat series (often a single point) gets a band of 5% of the
  // natural domain (20% -> 15-25%), or 10% of its value, so its ticks are round numbers rather than 19.75 / 20.25.
  const flat = props.yDomain ? (props.yDomain[1] - props.yDomain[0]) * .05 : Math.abs(hi) * .1;
  const pad = (hi - lo) * .2 || flat || .05;
  lo -= pad; hi += pad;
  // Never leave the natural bounds: ratios stay in [0, 1]; counts, seconds and losses are never negative.
  const floor = props.yDomain ? props.yDomain[0] : Math.min(...ys) >= 0 ? 0 : -Infinity;
  const ceil = props.yDomain ? props.yDomain[1] : Infinity;
  lo = Math.max(lo, floor); hi = Math.min(hi, ceil);
  const scale = nice(lo, hi);
  const bounded = {lo: Math.max(scale.lo, floor), hi: Math.min(scale.hi, ceil)};
  return {...bounded, ticks: scale.ticks.filter(v => v >= bounded.lo - 1e-9 && v <= bounded.hi + 1e-9)};
});
const xRange = computed(() => {
  if (zoom.value) return zoom.value;
  const xs = props.series.flatMap(item => item.points).map(p => p.x);
  return xs.length ? [Math.min(...xs), Math.max(...xs)] : [0, 1];
});
const yTicks = computed(() => yScale.value.ticks);
const xTicks = computed(() => {
  const [lo, hi] = xRange.value;
  if (hi === lo) return [lo];
  const room = Math.max(2, Math.floor((width.value - M.value.l - M.value.r) / 90));
  const ticks = nice(lo, hi, Math.min(room, props.integerX ? Math.max(1, hi - lo) : room)).ticks.filter(v => v >= lo && v <= hi);
  return props.integerX ? ticks.filter(Number.isInteger) : ticks;
});
function X(x) {
  const [lo, hi] = xRange.value;
  return M.value.l + (hi === lo ? .5 : (x - lo) / (hi - lo)) * (width.value - M.value.l - M.value.r);
}
function Y(y) {
  const {lo, hi} = yScale.value;
  const clamped = Math.min(hi, Math.max(lo, y));  // an outlier left out of a robust axis sits on its edge
  return M.value.t + (1 - (clamped - lo) / (hi - lo)) * (props.height - M.value.t - M.value.b);
}
const outside = y => y > yScale.value.hi + 1e-12 || y < yScale.value.lo - 1e-12;
function edgeMark(point) {
  const x = X(point.x), y = Y(point.y), up = point.y > yScale.value.hi;
  return up ? `M${x - 4.5} ${y + 6}L${x} ${y - 1}L${x + 4.5} ${y + 6}Z` : `M${x - 4.5} ${y - 6}L${x} ${y + 1}L${x + 4.5} ${y - 6}Z`;
}
const clipped = computed(() => props.robustY ? pickable.value.filter(p => outside(p.y)).length : 0);
const unX = px => { const [lo, hi] = xRange.value; return lo + (px - M.value.l) / (width.value - M.value.l - M.value.r) * (hi - lo); };
const linePath = points => points.map((p, i) => (i ? 'L' : 'M') + X(p.x).toFixed(1) + ' ' + Y(p.y).toFixed(1)).join('');
const stepPath = points => points.map((p, i) => i ? `H${X(p.x).toFixed(1)}V${Y(p.y).toFixed(1)}` : `M${X(p.x).toFixed(1)} ${Y(p.y).toFixed(1)}`).join('')
  + (points.length ? `H${(width.value - M.value.r).toFixed(1)}` : '');
function ema(points, weight) {
  let last;
  return points.map(p => ({...p, y: last = last === undefined ? p.y : last * weight + p.y * (1 - weight)}));
}
const drawn = computed(() => props.series.map(item => {
  const points = [...item.points].sort((a, b) => a.x - b.x);
  const smooth = !item.step && props.smoothing > 0 && points.length > 2 ? linePath(ema(points, props.smoothing)) : null;
  const visible = points.filter(inRange);
  return {...item, points, visible, path: item.step ? stepPath(points) : linePath(points), smooth, faded: Boolean(smooth),
    markers: !item.step && !item.dashed && visible.length <= Math.max(40, (width.value - 80) / 10)};
}));
const ends = computed(() => {
  if (!showEnds.value) return [];
  const list = drawn.value.filter(item => !item.step && item.points.length).map(item => {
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
  const {x: px} = locate(event);
  if (drag.value) { drag.value.to = Math.max(M.value.l, Math.min(width.value - M.value.r, px)); return; }
  if (!all.value.length) return;
  let nearest = null;
  for (const p of all.value) if (!nearest || Math.abs(X(p.x) - px) < Math.abs(X(nearest.x) - px)) nearest = p;
  const hits = drawn.value.map(item => {
    let best = null;
    for (const p of item.visible) if (!best || Math.abs(p.x - nearest.x) < Math.abs(best.x - nearest.x)) best = p;
    return best && Math.abs(X(best.x) - X(nearest.x)) < 24 ? {key: item.key, label: item.label, color: item.color, point: best} : null;
  }).filter(Boolean);
  const notes = hits.map(hit => hit.point.note).filter(Boolean);
  tip.value = {px: X(nearest.x), title: props.xTitle(nearest.x), hits, note: notes[0] || ''};
}
function leave() { tip.value = null; if (drag.value) drag.value = null; }
function startDrag(event) {
  if (!props.zoomable || event.button !== 0) return;
  const {x} = locate(event);
  drag.value = {from: x, to: x};
  dragged = false;
}
function endDrag() {
  const current = drag.value;
  drag.value = null;
  if (!current || Math.abs(current.to - current.from) < 8) return;
  dragged = true;
  const a = unX(Math.min(current.from, current.to)), b = unX(Math.max(current.from, current.to));
  if (props.series.flatMap(item => item.points).some(p => p.x >= a && p.x <= b)) zoom.value = [a, b];
}
function pick(event) {
  if (dragged) { dragged = false; return; }
  const {x, y} = locate(event);
  let best = null, distance = 18;
  for (const p of pickable.value) {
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
.chart { position: relative; min-width: 0; user-select: none; }
svg { display: block; width: 100%; overflow: visible; touch-action: pan-y; cursor: crosshair; }
.clip-note { color: var(--ink-3); }
.legend { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 16px; font-size: 12px; color: var(--ink-2); margin-bottom: 8px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend i { width: 14px; height: 2px; border-radius: 1px; }
.legend i.dashed { height: 0; border-top: 2px dashed; }
.legend i.ring { width: 10px; height: 10px; border-radius: 50%; border: 1.5px solid var(--ink); background: none; }
.axis-caption { margin-left: auto; color: var(--ink-3); gap: 10px !important; }
.reset { color: var(--accent); font-size: 12px; }
.grid line { stroke: var(--line); }
.grid text, .end-label { font: 11px var(--sans); fill: var(--ink-3); font-variant-numeric: tabular-nums; }
.end-label { fill: var(--ink-2); }
.mark { stroke: var(--panel); }
.ring-mark { stroke: var(--ink); }
.crosshair { stroke: var(--line-strong); }
.brush { fill: var(--accent-soft); stroke: var(--accent); stroke-width: .5; }
.tip { position: absolute; z-index: 5; pointer-events: none; min-width: 150px; max-width: 300px; padding: 8px 10px; border-radius: 10px;
  background: var(--tip-bg); color: var(--tip-ink); font-size: 12px; line-height: 1.5; box-shadow: 0 8px 24px rgba(0, 0, 0, .18);
  -webkit-backdrop-filter: blur(12px); backdrop-filter: blur(12px); }
.tip-head { color: var(--tip-muted); margin-bottom: 3px; }
.tip-row { display: grid; grid-template-columns: 10px 1fr auto; align-items: center; gap: 6px; }
.tip-row i { width: 8px; height: 8px; border-radius: 50%; }
.tip-row span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.tip-row b { font-weight: 600; font-variant-numeric: tabular-nums; }
.tip-note { color: var(--tip-muted); margin-top: 4px; white-space: pre-line; }
</style>
