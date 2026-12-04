<template>
  <div ref="box" class="lanes" @pointerleave="leave">
    <svg :viewBox="`0 0 ${width} ${height}`" :width="width" :height="height" role="img"
      :aria-label="t('Controller、Host 与各 Lab 的操作泳道')">
      <g v-for="lane in view.lanes" :key="lane">
        <rect x="0" :y="laneY(lane) + 2" :width="width" :height="ROW - 4" rx="8" class="band" />
        <text x="12" :y="laneY(lane) + 19" :class="['lane-role', role(lane).cls]">{{ role(lane).name }}</text>
        <text :x="12 + role(lane).name.length * 7.2 + 6" :y="laneY(lane) + 19" class="lane-sub">{{ role(lane).sub }}</text>
      </g>
      <template v-for="tick in ticks" :key="tick.id">
        <rect v-if="tick.kind === 'invoke'" :x="tick.x" :y="laneY('controller') + 8" width="2" :height="ROW - 16" rx="1"
          :class="['tick', {quiet: !tick.reason}]" @pointerenter="show(tick, $event)" />
        <circle v-else-if="tick.kind === 'wait'" :cx="tick.x + 1" :cy="laneY('controller') + ROW / 2" r="3" class="tick-wait" @pointerenter="show(tick, $event)" />
        <path v-else :d="`M${tick.x + 1} ${laneY('controller') + 8}l5 7l-5 7l-5 -7z`" :class="['tick-other', {bad: tick.status === 'rejected'}]" @pointerenter="show(tick, $event)" />
      </template>
      <rect v-for="bar in bars" :key="bar.id" :x="bar.x" :y="laneY(bar.lane) + 8" :width="bar.w" :height="ROW - 16" rx="3"
        :class="['bar', bar.cls, {selected: bar.id === selected, hovered: bar.id === store.hoverId}]"
        @pointerenter="show(bar, $event); store.hoverId = bar.id" @click="emit('select', bar.id)" />
      <g v-if="gpu" class="gpu-row">
        <rect x="0" :y="gpuY + 2" :width="width" :height="GPU_H - 4" rx="8" class="band" />
        <text x="12" :y="gpuY + 21" class="lane-role gpu">GPU</text>
        <text x="46" :y="gpuY + 21" class="lane-sub">{{ t('利用率') }}</text>
        <line :x1="LW" :x2="width - 8" :y1="gpuBase" :y2="gpuBase" class="gpu-axis" />
        <template v-if="mode === 'seq'">
          <rect v-for="col in gpu.cols" :key="col.id" :x="col.x" :y="gpuBase - col.h" :width="col.w" :height="col.h"
            :class="['gpu-col', {hovered: col.id === store.hoverId || col.id === selected}]"
            @pointerenter="show(col, $event); store.hoverId = col.id" @click="emit('select', col.id)" />
        </template>
        <template v-else>
          <path :d="gpu.area" class="gpu-area" />
          <path :d="gpu.line" class="gpu-line" />
          <line v-if="gpuHover" :x1="gpuHover.x" :x2="gpuHover.x" :y1="gpuY + 4" :y2="gpuBase" class="gpu-cursor" />
          <rect :x="LW" :y="gpuY" :width="Math.max(0, width - LW - 8)" :height="GPU_H" class="gpu-hit"
            @pointermove="hoverGpu" @pointerleave="gpuHover = null; tip = null" />
        </template>
      </g>
      <line v-if="nowX !== null" :x1="nowX" :x2="nowX" y1="0" :y2="lanesH" class="now" />
      <text :x="LW" :y="height - 4" class="axis">{{ mode === 'seq' ? '#1' : '0 s' }}</text>
      <text :x="width - 8" :y="height - 4" text-anchor="end" class="axis">{{ mode === 'seq' ? '#' + view.ops.length : duration(span / 1000) }}</text>
    </svg>
    <Teleport to="body">
      <div v-if="tip" class="lane-tip" :style="tip.style" role="tooltip">
        <div class="tip-head">{{ tip.head }}</div>
        <div class="tip-body">{{ tip.body }}</div>
      </div>
    </Teleport>
  </div>
</template>
<script setup>
/** One lane per actor: Controller decisions, the Host (when it ran something) and each Lab's operations. */
import {computed, onBeforeUnmount, onMounted, ref} from 'vue';
import {t} from '../app/i18n.js';
import {duration, statusName} from '../app/format.js';
import {store} from '../app/store.js';
import {floatAt} from '../app/float.js';
import {deviceWindow, devicesOf, operationWindow} from '../app/model.js';
const props = defineProps({view: {type: Object, required: true}, mode: {type: String, default: 'seq'}, selected: {type: String, default: ''}});
const emit = defineEmits(['select']);
const ROW = 32, LW = 150, MIN_SLOT = 3, GPU_H = 40;
const box = ref(null), boxWidth = ref(800), tip = ref(null), gpuHover = ref(null);
let observer;
onMounted(() => {
  observer = new ResizeObserver(([entry]) => { boxWidth.value = Math.round(entry.contentRect.width); });
  observer.observe(box.value);
});
onBeforeUnmount(() => observer?.disconnect());
const n = computed(() => Math.max(1, props.view.ops.length));
const width = computed(() => Math.max(boxWidth.value, props.mode === 'seq' ? LW + 10 + n.value * MIN_SLOT : 0, 360));
const devices = computed(() => devicesOf(props.view.snap));
const gpuY = computed(() => props.view.lanes.length * ROW);
const gpuBase = computed(() => gpuY.value + GPU_H - 6);
const lanesH = computed(() => gpuY.value + (devices.value ? GPU_H : 0));
const height = computed(() => lanesH.value + 20);
const laneY = lane => Math.max(0, props.view.lanes.indexOf(lane)) * ROW;
const now = computed(() => props.view.live ? store.now : props.view.end);
const span = computed(() => Math.max(1, now.value - (props.view.start ?? now.value)));
const X = fraction => LW + fraction * (width.value - LW - 8);
const at = ms => X(Math.min(1, Math.max(0, (ms - props.view.start) / span.value)));
const nowX = computed(() => props.view.live && props.mode === 'time' ? X(1) : null);
function role(lane) {
  if (lane === 'controller') return {name: 'Controller', cls: 'ctrl', sub: t('决策')};
  if (lane === 'host') return {name: 'Host', cls: 'host', sub: t('可信边界')};
  return {name: 'Lab', cls: 'lab', sub: lane.slice(4)};
}
const bars = computed(() => props.view.ops.map(op => {
  let x, w;
  if (props.mode === 'seq') { x = X(op.index / n.value); w = Math.max(2, X((op.index + 1) / n.value) - x - 1); }
  else { x = at(op.start ?? props.view.start); w = Math.max(2, at(op.end ?? now.value) - x); }
  const cls = op.status === 'failed' ? 'failed' : op.live ? 'live' : op.name === 'evaluate' || op.sealed ? 'eval-' + op.actor : '';
  return {id: op.id, lane: op.lane, x, w, cls, head: `#${op.index + 1} ${op.operation}`,
    body: [statusName(op.status), duration(((op.end ?? now.value) - op.start) / 1000), op.split, op.error || op.feedback_summary].filter(Boolean).join(' · ')};
}));
const ticks = computed(() => {
  const first = new Map(props.view.ops.map(op => [op.id, op]));
  return props.view.decisions.list.map((decision, i) => {
    const op = (decision.call_ids || []).map(id => first.get(id)).find(Boolean);
    let x;
    if (props.mode === 'seq') {
      const next = op ?? props.view.ops.find(other => other.start >= (decision.at ?? Infinity));
      x = X((next ? next.index : n.value) / n.value);
    } else x = at(decision.at ?? op?.start ?? props.view.start);
    const kind = decision.kind === 'invoke' || decision.kind === 'wait' ? decision.kind : 'other';
    const reason = typeof decision.reason === 'string' && decision.reason.trim() ? decision.reason.trim() : '';
    return {id: decision.decision_id + i, x, kind, reason, status: decision.status,
      head: `Controller · ${decision.kind}${decision.status === 'rejected' ? ' · ' + statusName('rejected') : ''}`,
      body: [reason || t('未上报理由'), decision.error].filter(Boolean).join(' · ')};
  });
});
/** Mean utilization over the run's GPUs, one point per reading (readings of all GPUs share their times). */
const gpuSeries = computed(() => {
  const d = devices.value;
  if (!d) return [];
  const byTime = new Map();
  for (const g of d.gpus) for (const [time, util] of g.samples) {
    if (!Number.isFinite(util)) continue;
    const row = byTime.get(time) ?? byTime.set(time, {time, sum: 0, n: 0}).get(time);
    row.sum += util; row.n += 1;
  }
  return [...byTime.values()].sort((a, b) => a.time - b.time).map(row => ({time: row.time, util: row.sum / row.n}));
});
const gpuH = util => Math.max(0, Math.min(100, util)) / 100 * (GPU_H - 12);
/** Sequence view: one column per operation, its mean utilization; time view: the utilization trace itself. */
const gpu = computed(() => {
  const d = devices.value;
  if (!d) return null;
  if (props.mode === 'seq') {
    const slot = new Map(bars.value.map(bar => [bar.id, bar]));
    const cols = [];
    for (const op of props.view.ops) {
      const window = operationWindow(props.view, op), bar = slot.get(op.id);
      // Half a sampling interval on each side, so operations shorter than the interval still get their nearest reading.
      const usage = window && bar ? deviceWindow(d, window[0] - d.interval / 2, window[1] + d.interval / 2) : null;
      if (!usage) continue;  // no reading at all (telemetry not running then): leave the slot empty rather than show 0 %
      cols.push({id: op.id, x: bar.x, w: bar.w, h: Math.max(1, gpuH(usage.util)), head: bar.head,
        body: t('GPU 平均 {p0}%', {p0: Math.round(usage.util)}) + ' · ' + (usage.gpus > 1 ? t('{p0} 张卡', {p0: usage.gpus}) : 'GPU')});
    }
    return {cols};
  }
  if (!props.view.start) return null;
  const points = gpuSeries.value.map(p => ({...p, x: at(props.view.start + p.time * 1000)}));
  if (!points.length) return {area: '', line: '', points};
  const line = points.map((p, i) => `${i ? 'L' : 'M'}${p.x.toFixed(1)} ${(gpuBase.value - gpuH(p.util)).toFixed(1)}`).join('');
  const area = `${line}L${points.at(-1).x.toFixed(1)} ${gpuBase.value}L${points[0].x.toFixed(1)} ${gpuBase.value}Z`;
  return {area, line, points};
});
function hoverGpu(event) {
  const points = gpu.value?.points;
  if (!points?.length) return;
  const rect = event.currentTarget.ownerSVGElement.getBoundingClientRect();
  const x = (event.clientX - rect.left) * (width.value / rect.width);
  const near = points.reduce((best, p) => Math.abs(p.x - x) < Math.abs(best.x - x) ? p : best);
  gpuHover.value = near;
  show({head: 'GPU · ' + duration(near.time), body: t('GPU 平均 {p0}%', {p0: Math.round(near.util)})}, event);
}
// The tooltip lives on <body>, above everything, so the scrolling lane area can never clip it.
function show(item, event) {
  tip.value = {head: item.head, body: item.body, style: floatAt(event.clientX, event.clientY, {width: 300, height: 90})};
}
function leave() { tip.value = null; store.hoverId = ''; }
</script>
<style scoped>
.lanes { position: relative; overflow-x: auto; overflow-y: hidden; min-width: 0; }
svg { display: block; }
.band { fill: var(--sunk); opacity: .7; }
.lane-role { font-size: 12px; font-weight: 600; }
.lane-role.ctrl { fill: var(--ctrl); } .lane-role.host { fill: var(--host); } .lane-role.lab { fill: var(--lab); }
.lane-sub, .axis { font: 11px var(--sans); fill: var(--ink-3); }
.tick { fill: var(--ctrl); } .tick.quiet { opacity: .35; }
.tick-wait { fill: none; stroke: var(--ctrl); stroke-width: 1.5; opacity: .7; }
.tick-other { fill: var(--ctrl); } .tick-other.bad { fill: var(--crit); }
.bar { fill: var(--bar); cursor: pointer; }
.bar:hover, .bar.hovered { fill: var(--bar-hover); }
.bar.eval-lab { fill: var(--lab); } .bar.eval-host { fill: var(--host); }
.bar.eval-lab.hovered, .bar.eval-host.hovered { opacity: .7; }
.bar.failed { fill: var(--crit); }
.bar.live { fill: var(--run); }
.bar.selected { stroke: var(--ink); stroke-width: 2; }
.lane-role.gpu { fill: var(--ink-2); }
.gpu-axis { stroke: var(--line-strong); stroke-width: 1; }
.gpu-col { fill: var(--accent); opacity: .45; cursor: pointer; }
.gpu-col.hovered { opacity: .9; }
.gpu-area { fill: var(--accent); opacity: .18; }
.gpu-line { fill: none; stroke: var(--accent); stroke-width: 1.25; stroke-linejoin: round; }
.gpu-cursor { stroke: var(--ink-3); stroke-width: 1; stroke-dasharray: 2 2; }
.gpu-hit { fill: transparent; }
.now { stroke: var(--run); stroke-width: 1; stroke-dasharray: 2 3; }
.lane-tip { position: fixed; z-index: 60; pointer-events: none; max-width: 300px; padding: 8px 10px; border-radius: 10px;
  background: var(--tip-bg); color: var(--tip-ink); font-size: 12px; line-height: 1.5; box-shadow: 0 8px 24px rgba(0, 0, 0, .18);
  -webkit-backdrop-filter: blur(12px); backdrop-filter: blur(12px); }
.tip-head { font-weight: 600; font-family: var(--mono); font-size: 11.5px; }
.tip-body { color: var(--tip-muted); overflow-wrap: anywhere; }
@media (prefers-reduced-motion: no-preference) { .bar.live { animation: pulse 1.4s ease-in-out infinite; } }
@keyframes pulse { 50% { opacity: .45; } }
</style>
