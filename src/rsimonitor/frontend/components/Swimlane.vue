<template>
  <div ref="box" class="lanes">
    <svg :viewBox="`0 0 ${width} ${height}`" :width="width" :height="height" role="img"
      :aria-label="t('Controller、Host 与各 Lab 的操作泳道')">
      <g v-for="(lane, k) in view.lanes" :key="lane">
        <rect v-if="k % 2 === 0" x="0" :y="laneY(lane)" :width="width" :height="ROW" class="band" />
        <text x="8" :y="laneY(lane) + 19" :class="['lane-role', role(lane).cls]">{{ role(lane).name }}</text>
        <text :x="8 + role(lane).name.length * 7.4 + 6" :y="laneY(lane) + 19" class="lane-sub">{{ role(lane).sub }}</text>
      </g>
      <g>
        <template v-for="tick in ticks" :key="tick.id">
          <rect v-if="tick.kind === 'invoke'" :x="tick.x" :y="laneY('controller') + 7" width="2" :height="ROW - 14" rx="1"
            :class="['tick', {quiet: !tick.reason}]"><title>{{ tick.title }}</title></rect>
          <circle v-else-if="tick.kind === 'wait'" :cx="tick.x + 1" :cy="laneY('controller') + ROW / 2" r="3" class="tick-wait"><title>{{ tick.title }}</title></circle>
          <path v-else :d="`M${tick.x + 1} ${laneY('controller') + 8}l5 7l-5 7l-5 -7z`" :class="['tick-other', {bad: tick.status === 'rejected'}]"><title>{{ tick.title }}</title></path>
        </template>
      </g>
      <rect v-for="bar in bars" :key="bar.id" :x="bar.x" :y="laneY(bar.lane) + 6" :width="bar.w" :height="ROW - 12" rx="2"
        :class="['bar', bar.cls, {selected: bar.id === selected}]" @click="emit('select', bar.id)">
        <title>{{ bar.title }}</title>
      </rect>
      <text :x="LW" :y="height - 4" class="axis">{{ mode === 'seq' ? '#1' : '0 s' }}</text>
      <text :x="width - 8" :y="height - 4" text-anchor="end" class="axis">{{ mode === 'seq' ? '#' + view.ops.length : duration(span / 1000) }}</text>
    </svg>
  </div>
</template>
<script setup>
/** One lane per actor: Controller decisions, Host capabilities and sealed evaluations, then each Lab's operations. */
import {computed, onBeforeUnmount, onMounted, ref} from 'vue';
import {t} from '../app/i18n.js';
import {duration, statusName} from '../app/format.js';
import {store} from '../app/store.js';
const props = defineProps({view: {type: Object, required: true}, mode: {type: String, default: 'seq'}, selected: {type: String, default: ''}});
const emit = defineEmits(['select']);
const ROW = 30, LW = 150, MIN_SLOT = 3;
const box = ref(null), boxWidth = ref(800);
let observer;
onMounted(() => {
  observer = new ResizeObserver(([entry]) => { boxWidth.value = Math.round(entry.contentRect.width); });
  observer.observe(box.value);
});
onBeforeUnmount(() => observer?.disconnect());
const n = computed(() => Math.max(1, props.view.ops.length));
const width = computed(() => Math.max(boxWidth.value, props.mode === 'seq' ? LW + 10 + n.value * MIN_SLOT : 0, 360));
const height = computed(() => props.view.lanes.length * ROW + 20);
const laneY = lane => Math.max(0, props.view.lanes.indexOf(lane)) * ROW;
const now = computed(() => props.view.live ? store.now : props.view.end);
const span = computed(() => Math.max(1, now.value - (props.view.start ?? now.value)));
const X = fraction => LW + fraction * (width.value - LW - 8);
const at = ms => X(Math.min(1, Math.max(0, (ms - props.view.start) / span.value)));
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
  return {id: op.id, lane: op.lane, x, w, cls,
    title: `#${op.index + 1} ${op.operation} · ${statusName(op.status)} · ${duration(((op.end ?? now.value) - op.start) / 1000)}`};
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
      title: [decision.kind, reason || t('未上报理由'), decision.error].filter(Boolean).join(' · ')};
  });
});
</script>
<style scoped>
.lanes { overflow-x: auto; min-width: 0; }
svg { display: block; }
.band { fill: var(--sunk); opacity: .6; }
.lane-role { font-size: 12px; font-weight: 600; }
.lane-role.ctrl { fill: var(--ctrl); } .lane-role.host { fill: var(--host); } .lane-role.lab { fill: var(--lab); }
.lane-sub, .axis { font: 11px var(--mono); fill: var(--ink-3); }
.tick { fill: var(--ctrl); } .tick.quiet { opacity: .4; }
.tick-wait { fill: none; stroke: var(--ctrl); stroke-width: 1.5; opacity: .7; }
.tick-other { fill: var(--ctrl); } .tick-other.bad { fill: var(--crit); }
.bar { fill: var(--bar); cursor: pointer; }
.bar:hover { fill: var(--bar-hover); }
.bar.eval-lab { fill: var(--lab); } .bar.eval-host { fill: var(--host); }
.bar.failed { fill: var(--crit); }
.bar.live { fill: var(--run); }
.bar.selected { stroke: var(--ink); stroke-width: 2; }
@media (prefers-reduced-motion: no-preference) { .bar.live { animation: pulse 1.4s ease-in-out infinite; } }
@keyframes pulse { 50% { opacity: .45; } }
</style>
