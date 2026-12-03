<template>
  <span class="tip-wrap" @pointerenter="show" @pointerleave="open = false">
    <button ref="icon" type="button" class="tip-icon" :aria-label="label || t('说明')" :aria-describedby="id"
      @focus="show" @blur="open = false" @click.stop="open ? (open = false) : show()" @keydown.esc="open = false">?</button>
    <Teleport to="body">
      <span v-if="open" :id="id" role="tooltip" class="tip-pop" :style="style"><slot>{{ text }}</slot></span>
    </Teleport>
  </span>
</template>
<script setup>
/** A circled question mark that explains, on hover or focus, what most readers never need explained. */
import {ref} from 'vue';
import {t} from '../app/i18n.js';
import {floatAt} from '../app/float.js';
defineProps({text: {type: String, default: ''}, label: {type: String, default: ''}, align: {type: String, default: 'left'}});
const open = ref(false), icon = ref(null), style = ref({});
// Anchored to the icon in viewport coordinates and rendered on <body>, so no scrolling parent can clip it.
function show() {
  const rect = icon.value.getBoundingClientRect();
  style.value = floatAt(rect.left, rect.bottom - 8, {width: 300, height: 110, gap: 6});
  open.value = true;
}
const id = 'tip-' + Math.random().toString(36).slice(2, 9);
</script>
<style scoped>
.tip-wrap { position: relative; display: inline-flex; vertical-align: middle; margin-left: 4px; }
.tip-icon { width: 15px; height: 15px; border-radius: 50%; border: 1.2px solid var(--ink-3); color: var(--ink-3);
  font: 600 10px/1 var(--sans); display: inline-flex; align-items: center; justify-content: center; cursor: help; padding: 0; }
.tip-icon:hover, .tip-icon:focus-visible { border-color: var(--accent); color: var(--accent); }
.tip-pop { position: fixed; z-index: 60; width: max-content; max-width: 300px; pointer-events: none; padding: 8px 10px; border-radius: 10px;
  background: var(--tip-bg); color: var(--tip-ink); font: 400 12px/1.5 var(--sans); letter-spacing: 0; text-align: left; white-space: normal;
  box-shadow: 0 8px 24px rgba(0, 0, 0, .18); -webkit-backdrop-filter: blur(12px); backdrop-filter: blur(12px); }
</style>
