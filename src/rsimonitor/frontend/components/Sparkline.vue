<template>
  <svg :width="width" :height="height" :viewBox="`0 0 ${width} ${height}`" aria-hidden="true" class="spark">
    <template v-if="values.length > 1">
      <path :d="line" fill="none" stroke="var(--s1)" stroke-width="1.5" stroke-linejoin="round" />
      <circle :cx="x(values.length - 1)" :cy="y(values.at(-1))" r="2.5" fill="var(--s1)" />
    </template>
  </svg>
</template>
<script setup>
import {computed} from 'vue';
const props = defineProps({values: {type: Array, default: () => []}, width: {type: Number, default: 64}, height: {type: Number, default: 20}});
const lo = computed(() => Math.min(...props.values)), hi = computed(() => Math.max(...props.values));
const x = i => 2 + i * (props.width - 6) / Math.max(1, props.values.length - 1);
const y = v => props.height - 3 - (hi.value > lo.value ? (v - lo.value) / (hi.value - lo.value) : .5) * (props.height - 6);
const line = computed(() => props.values.map((v, i) => (i ? 'L' : 'M') + x(i).toFixed(1) + ' ' + y(v).toFixed(1)).join(''));
</script>
