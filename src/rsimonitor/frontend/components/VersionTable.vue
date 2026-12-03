<template>
  <section v-if="versions.length" class="card">
    <header><h2>{{ t('版本') }}</h2><span class="note">{{ t('由方法通过 report_version 上报；父版本只显示上报的关系') }}</span></header>
    <div class="table-wrap">
      <table>
        <thead><tr><th>{{ t('版本') }}</th><th class="r">{{ t('轮次') }}</th><th>{{ t('父版本') }}</th><th class="r">{{ view.primary.name || t('主指标') }}</th><th>{{ t('处置') }}</th></tr></thead>
        <tbody>
          <tr v-for="version in versions" :key="version.version_id">
            <td><span class="strong">{{ version.label }}</span> <span class="mono faint" :title="version.version_id">{{ version.version_id.slice(0, 10) }}</span></td>
            <td class="r num">{{ Number.isFinite(version.round) ? version.round : '—' }}</td>
            <td>{{ parents(version) }}</td>
            <td class="r num">
              <button v-for="ev in version.evals" :key="ev.id" type="button" class="link" @click="emit('select', ev.id)">{{ metricText(view.primary.name, ev.value) }}<small> {{ splitName(ev.split) }}</small></button>
              <span v-if="!version.evals.length" class="faint">—</span>
            </td>
            <td><span v-for="action in version.actions" :key="action" :class="['pill', action === 'kept' ? 'tone-neutral' : 'tone-good']">{{ t(ACTIONS[action] || action) }}</span></td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>
</template>
<script setup>
import {computed} from 'vue';
import {t} from '../app/i18n.js';
import {metricText, splitName} from '../app/format.js';
const props = defineProps({view: {type: Object, required: true}});
const emit = defineEmits(['select']);
const ACTIONS = {applied: '已采用', selected: '已选中', kept: '保留原版本'};
const versions = computed(() => {
  const snap = props.view.snap, list = Array.isArray(snap.versions) ? snap.versions : [];
  const byEval = new Map(props.view.evals.map(ev => [ev.evaluation_id, ev]));
  const selections = Array.isArray(snap.version_selections) ? snap.version_selections : [];
  return list.filter(version => typeof version.version_id === 'string').map(version => ({...version,
    evals: (version.evaluation_ids || []).map(id => byEval.get(id)).filter(ev => ev && Number.isFinite(ev.value)),
    actions: [...new Set(selections.filter(row => row.version_id === version.version_id).map(row => row.action))]}));
});
const labelOf = computed(() => new Map(versions.value.map(version => [version.version_id, version.label])));
function parents(version) {
  if (!Array.isArray(version.parent_ids)) return t('未上报');
  if (!version.parent_ids.length) return t('无（起点）');
  return version.parent_ids.map(id => labelOf.value.get(id) || id.slice(0, 10)).join(', ');
}
</script>
<style scoped>
.table-wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; }
th, td { padding: 7px 12px; border-bottom: 1px solid var(--line); font-size: 13px; text-align: left; }
th { font-weight: 500; font-size: 12px; color: var(--ink-3); white-space: nowrap; }
tbody tr:last-child td { border-bottom: 0; }
.r { text-align: right; }
.strong { font-weight: 500; }
.link { color: var(--accent); margin-left: 8px; }
.link small { color: var(--ink-3); }
.pill + .pill { margin-left: 4px; }
</style>
