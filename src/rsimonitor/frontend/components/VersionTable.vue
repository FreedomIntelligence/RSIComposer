<template>
  <section v-if="versions.length" class="card">
    <header><h2>{{ t('版本') }}</h2><span class="note">{{ t('由方法通过 report_version 上报；父版本只显示上报的关系。点击一行查看内容改动') }}</span></header>
    <div class="body table-wrap">
      <table>
        <thead><tr><th>{{ t('版本') }}</th><th class="r">{{ t('轮次') }}</th><th>{{ t('父版本') }}</th><th class="r">{{ view.primary.name || t('主指标') }}</th><th>{{ t('处置') }}</th></tr></thead>
        <tbody>
          <template v-for="version in versions" :key="version.version_id">
            <tr :aria-expanded="open === version.version_id" @click="toggle(version.version_id)">
              <td><span class="chev" :class="{on: open === version.version_id}">›</span><span class="strong">{{ version.label }}</span> <span class="mono faint" :title="version.version_id">{{ version.version_id.slice(0, 10) }}</span></td>
              <td class="r num">{{ Number.isFinite(version.round) ? version.round : '—' }}</td>
              <td>{{ parents(version) }}</td>
              <td class="r num">
                <button v-for="ev in version.evals" :key="ev.id" type="button" class="link" @click.stop="emit('select', ev.id)">{{ metricText(view.primary.name, ev.value) }}<small> {{ splitName(ev.split) }}</small></button>
                <span v-if="!version.evals.length" class="faint">—</span>
              </td>
              <td><span v-for="action in version.actions" :key="action" :class="['pill', action === 'kept' ? 'tone-neutral' : 'tone-good']">{{ t(ACTIONS[action] || action) }}</span></td>
            </tr>
            <tr v-if="open === version.version_id" class="content-row">
              <td colspan="5">
                <p v-if="content.state === 'loading'" class="faint">{{ t('正在读取…') }}</p>
                <p v-else-if="content.state === 'missing'" class="faint">{{ t('这个版本没有公开内容（方法的 diff 探针需要 content=True 才会发布）') }}</p>
                <p v-else-if="content.state === 'error'" class="bad">{{ content.message }}</p>
                <div v-else v-for="part in content.parts" :key="part.name" class="part">
                  <h3>{{ part.name }} <span class="faint">{{ part.parent ? t('与父版本 {p0} 比较', {p0: part.parent}) : t('没有父版本内容，显示全文') }}</span></h3>
                  <p v-if="part.same" class="faint">{{ t('与父版本内容相同') }}</p>
                  <pre v-else class="diff"><template v-for="(chunk, i) in part.diff" :key="i"><span :class="chunk.kind">{{ chunk.lines.map(line => ({added: '+ ', removed: '− ', same: '  '})[chunk.kind] + line).join('\n') + '\n' }}</span></template></pre>
                </div>
              </td>
            </tr>
          </template>
        </tbody>
      </table>
    </div>
  </section>
</template>
<script setup>
import {computed, ref} from 'vue';
import {t} from '../app/i18n.js';
import {metricText, splitName} from '../app/format.js';
import {lineDiff} from '../app/diff.js';
const props = defineProps({view: {type: Object, required: true}});
const emit = defineEmits(['select']);
const ACTIONS = {applied: '已采用', selected: '已选中', kept: '保留原版本'};
const open = ref(''), content = ref({state: 'idle'});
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
/** Published component text of one version, each compared with the same component of its first parent. */
async function toggle(id) {
  if (open.value === id) { open.value = ''; return; }
  open.value = id;
  content.value = {state: 'loading'};
  try {
    const response = await fetch(`/api/runs/${encodeURIComponent(props.view.snap.run_id)}/versions/${encodeURIComponent(id)}`);
    if (open.value !== id) return;
    if (response.status === 404) { content.value = {state: 'missing'}; return; }
    if (!response.ok) throw new Error('HTTP ' + response.status);
    const data = await response.json(), parent = (data.parents || [])[0];
    content.value = {state: 'ready', parts: Object.entries(data.components || {}).map(([name, text]) => {
      const before = parent?.components?.[name];
      return {name, parent: before !== undefined ? labelOf.value.get(parent.version_id) || parent.version_id.slice(0, 10) : '',
        same: before === text, diff: lineDiff(before ?? '', text)};
    })};
  } catch (error) {
    if (open.value === id) content.value = {state: 'error', message: t('读取失败：{p0}', {p0: error.message})};
  }
}
</script>
<style scoped>
.table-wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; }
th, td { padding: 8px 10px; border-bottom: .5px solid var(--line); font-size: 13px; text-align: left; }
th { font-weight: 500; font-size: 12px; color: var(--ink-3); white-space: nowrap; }
tbody tr:not(.content-row) { cursor: pointer; }
tbody tr:not(.content-row):hover td { background: var(--sunk); }
.r { text-align: right; }
.strong { font-weight: 600; }
.chev { display: inline-block; width: 14px; color: var(--ink-3); transition: transform .15s; }
.chev.on { transform: rotate(90deg); }
.link { color: var(--accent); margin-left: 8px; }
.link small { color: var(--ink-3); }
.pill + .pill { margin-left: 4px; }
.content-row td { background: var(--sunk); }
.part + .part { margin-top: 12px; }
.part h3 { font: 600 12px var(--mono); margin: 0 0 6px; }
.part h3 span { font-family: var(--sans); font-weight: 400; margin-left: 6px; }
.diff { margin: 0; max-height: 360px; overflow: auto; font: 12px/1.5 var(--mono); white-space: pre-wrap; overflow-wrap: anywhere; background: var(--panel); border-radius: 8px; padding: 8px 10px; }
.diff .added { color: var(--good); background: var(--good-soft); display: block; }
.diff .removed { color: var(--crit); background: var(--crit-soft); display: block; text-decoration: line-through; text-decoration-color: color-mix(in srgb, var(--crit) 40%, transparent); }
.diff .same { color: var(--ink-3); display: block; }
</style>
