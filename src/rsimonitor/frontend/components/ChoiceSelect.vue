<template>
  <div class="choice-select" :class="{'choice-inline': inline}">
    <Listbox as="div" class="choice-body" :model-value="modelValue" :disabled="disabled || !options.length"
      @update:model-value="$emit('update:modelValue', $event)">
      <ListboxLabel class="choice-label" :class="{'choice-hidden': !showLabel}">{{ label }}</ListboxLabel>
      <div class="choice-anchor">
        <ListboxButton class="button choice-trigger">
          <Icon v-if="icon" :name="icon" />
          <span class="choice-copy">{{ current?.label || '—' }}<small v-if="current?.detail">{{ current.detail }}</small></span>
          <Icon name="chevron-down" class="choice-chevron" />
        </ListboxButton>
        <ListboxOptions class="choice-options" as="div">
          <div v-for="group in groups" :key="group.name" :role="group.name ? 'group' : undefined" :aria-label="group.name || undefined">
            <p v-if="group.name" class="choice-group" aria-hidden="true">{{ group.name }}</p>
            <ListboxOption v-for="option in group.options" :key="option.value" :value="option.value" v-slot="{active, selected}" as="template">
              <div class="choice-option" :class="{'is-active': active}">
                <span class="choice-copy">{{ option.label }}<small v-if="option.detail">{{ option.detail }}</small></span>
                <Icon v-if="selected" name="check" />
              </div>
            </ListboxOption>
          </div>
        </ListboxOptions>
      </div>
    </Listbox>
  </div>
</template>

<script setup>
import {computed} from 'vue';
import {Listbox, ListboxButton, ListboxLabel, ListboxOption, ListboxOptions} from '@headlessui/vue';
import Icon from './Icon.vue';

const props = defineProps({modelValue: [Number, String], label: {type: String, required: true},
  options: {type: Array, required: true}, icon: String, showLabel: Boolean, disabled: Boolean, inline: Boolean});
defineEmits(['update:modelValue']);
const current = computed(() => props.options.find(option => option.value === props.modelValue));
const groups = computed(() => {
  const index = new Map();
  for (const option of props.options) {
    const name = option.group || '';
    if (!index.has(name)) index.set(name, {name, options: []});
    index.get(name).options.push(option);
  }
  return [...index.values()];
});
</script>

<style scoped>
.choice-select { min-width: 0; }
.choice-body { display: grid; grid-template-columns: minmax(0, 1fr); gap: 4px; }
.choice-label { color: var(--muted); font-size: var(--text-small); }
.choice-hidden { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
.choice-anchor { position: relative; min-width: 0; }
.choice-trigger.button { width: 100%; min-height: var(--control-height); justify-content: space-between; padding: 5px 9px;
  border: 1px solid var(--line); border-radius: 6px; background: var(--surface); color: var(--ink); text-align: start; }
.choice-trigger.button:is(:hover, [aria-expanded=true]):not(:disabled) { background: var(--hover); border-color: #cbd3df; }
.choice-copy { flex: 1; min-width: 0; white-space: normal; overflow-wrap: anywhere; }
.choice-copy small { display: block; color: var(--muted); font-size: .75rem; }
.choice-chevron { color: var(--muted); }
.choice-trigger[aria-expanded=true] .choice-chevron { transform: rotate(180deg); }
.choice-options { position: absolute; top: calc(100% + 4px); inset-inline-start: 0; z-index: 12;
  width: 100%; max-height: 16rem; overflow: auto; margin: 0; padding: 4px;
  border: 1px solid var(--line); border-radius: var(--radius); background: var(--surface);
  box-shadow: 0 4px 16px #1b20271c; font-size: var(--text-small); }
.choice-options:focus-visible { outline-offset: -2px; }
.choice-option { display: flex; align-items: center; gap: 8px; min-height: var(--control-height); padding: 6px 8px; border-radius: 4px; cursor: pointer; }
.choice-option.is-active { background: var(--hover); }
.choice-option[aria-selected=true] { color: var(--accent); }
.choice-group { padding: 6px 8px 2px; color: var(--muted); font-size: .75rem; font-weight: 600; }
.choice-inline .choice-options { position: static; max-height: 11rem; margin-top: 4px; box-shadow: none; }
</style>
