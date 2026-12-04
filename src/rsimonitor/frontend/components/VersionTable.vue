<template>
  <section v-if="versions.length" class="card">
    <header><h2>{{ t('版本') }}</h2><span class="note num">{{ versions.length }}</span><Tip :text="t('由方法通过 report_version 上报，父版本只按上报显示。点开一行可查看这个版本公开的文本与父版本的差异。')" /></header>
    <div class="controls">
      <div class="seg" role="group" :aria-label="t('排序')">
        <button type="button" :aria-pressed="order === 'round'" @click="order = 'round'">{{ t('按轮次') }}</button>
        <button type="button" :aria-pressed="order === 'score'" @click="order = 'score'">{{ t('按得分') }}</button>
      </div>
      <div class="seg" role="group" :aria-label="t('对比对象')">
        <button v-for="[key, label] in TARGETS" :key="key" type="button" :aria-pressed="against === key" @click="against = key; reload()">{{ t(label) }}</button>
      </div>
    </div>
    <div class="body table-wrap">
      <table>
        <thead><tr><th>{{ t('版本') }}</th><th class="r">{{ t('轮次') }}</th><th>{{ t('父版本') }}</th><th class="r">{{ view.primary.name || t('主指标') }}</th><th>{{ t('处置') }}</th></tr></thead>
        <tbody>
          <template v-for="version in sorted" :key="version.version_id">
            <tr :aria-expanded="open === version.version_id" @click="toggle(version.version_id)">
              <td><span class="chev" :class="{on: open === version.version_id}">›</span><span class="strong">{{ version.label }}</span> <span class="mono faint" :title="version.version_id">{{ version.version_id.slice(0, 10) }}</span></td>
              <td class="r num">{{ Number.isFinite(version.round) ? version.round : '—' }}</td>
              <td>{{ parents(version) }}</td>
              <td class="r num">
                <button v-for="group in version.groups" :key="group.split" type="button" class="link" :title="group.title" @click.stop="emit('select', group.last.id)">{{ group.evals.length > 1 ? t('均值') + ' ' : '' }}{{ metricText(view.primary.name, group.mean) }}<small> {{ splitName(group.split) }}{{ group.evals.length > 1 ? ' ×' + group.evals.length : '' }}</small></button>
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
                  <h3>{{ part.name }} <span class="faint">{{ part.against ? t('与 {p0} 比较', {p0: part.against}) : t('没有可比较的内容，显示全文') }}</span><span v-if="part.against && !part.same" class="count num"><span class="good">+{{ part.diff.added }}</span> <span class="bad">−{{ part.diff.removed }}</span> {{ t('行') }}</span></h3>
                  <p v-if="part.same" class="faint">{{ t('内容相同') }}</p>
                  <div v-else class="diff">
                    <template v-for="(row, i) in part.diff.rows" :key="i">
                      <button v-if="row.kind === 'fold' && !unfolded.has(part.name + i)" type="button" class="fold" @click="unfold(part.name + i)">{{ t('⋯ {p0} 行未改动，点开显示', {p0: row.rows.length}) }}</button>
                      <template v-else v-for="(line, k) in row.kind === 'fold' ? row.rows : [row]" :key="k"><div :class="['ln', line.kind]"><span class="sign">{{ SIGNS[line.kind] }}</span><span v-for="(seg, s) in line.segs" :key="s" :class="{w: seg.changed}">{{ seg.text }}</span></div></template>
                    </template>
                  </div>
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
import {diffRows} from '../app/diff.js';
import Tip from './Tip.vue';
const props = defineProps({view: {type: Object, required: true}});
const emit = defineEmits(['select']);
const ACTIONS = {applied: '已采用', selected: '已选中', kept: '保留原版本'};
const open = ref(''), content = ref({state: 'idle'}), order = ref('round'), against = ref('parent'), unfolded = ref(new Set());
const SIGNS = {added: '+', removed: '−', same: ' '};
const SPLIT_ORDER = ['validation', 'dev', 'search', 'train'];
/** Evaluations of a version grouped by split, selection split first: methods such as GEPA score one version on many
 *  small batches, and a row of a dozen percentages says less than their mean and count (each value is in the tooltip). */
function groups(evals) {
  const by = new Map();
  for (const ev of evals) by.set(ev.split, [...(by.get(ev.split) || []), ev]);
  const rank = split => { const i = SPLIT_ORDER.indexOf(split); return i < 0 ? SPLIT_ORDER.length : i; };
  return [...by].sort((a, b) => rank(a[0]) - rank(b[0])).map(([split, list]) => ({split, evals: list, last: list.at(-1),
    mean: list.reduce((sum, ev) => sum + ev.value, 0) / list.length,
    title: list.length > 1 ? list.map(ev => metricText(props.view.primary.name, ev.value)).join(', ') : ''}));
}
function unfold(key) { unfolded.value = new Set([...unfolded.value, key]); }
const TARGETS = [['parent', '父版本'], ['initial', '初始版本'], ['selected', '已选版本']];
const versions = computed(() => {
  const snap = props.view.snap, list = Array.isArray(snap.versions) ? snap.versions : [];
  const byEval = new Map(props.view.evals.map(ev => [ev.evaluation_id, ev]));
  const selections = Array.isArray(snap.version_selections) ? snap.version_selections : [];
  return list.filter(version => typeof version.version_id === 'string').map(version => {
    const evals = (version.evaluation_ids || []).map(id => byEval.get(id)).filter(ev => ev && Number.isFinite(ev.value));
    return {...version, evals, groups: groups(evals),
    actions: [...new Set(selections.filter(row => row.version_id === version.version_id).map(row => row.action))]};
  });
});
/** Best score of a version on the selection split (dev when present), for sorting. */
const scoreOf = version => {
  const evs = version.evals.filter(ev => ev.split === 'dev' || ev.split === 'validation');
  const list = evs.length ? evs : version.evals;
  return list.length ? Math.max(...list.map(ev => ev.value)) : -Infinity;
};
const sorted = computed(() => order.value === 'score'
  ? [...versions.value].sort((a, b) => (props.view.primary.lower ? scoreOf(a) - scoreOf(b) : scoreOf(b) - scoreOf(a)))
  : versions.value);
const labelOf = computed(() => new Map(versions.value.map(version => [version.version_id, version.label])));
function parents(version) {
  if (!Array.isArray(version.parent_ids)) return t('未上报');
  if (!version.parent_ids.length) return t('无（起点）');
  return version.parent_ids.map(id => labelOf.value.get(id) || id.slice(0, 10)).join(', ');
}
const fetchVersion = async id => {
  const response = await fetch(`/api/runs/${encodeURIComponent(props.view.snap.run_id)}/versions/${encodeURIComponent(id)}`);
  if (response.status === 404) return null;
  if (!response.ok) throw new Error('HTTP ' + response.status);
  return response.json();
};
/** The version the reader chose to compare with: the reported parent, the first version, or the selected one.
 *  Only the parent is a reported relation; the other two are comparisons and are labelled as such. */
function comparisonId(data, id) {
  const initial = versions.value[0]?.version_id !== id ? versions.value[0]?.version_id : null;
  if (against.value === 'parent') return (data.parents || [])[0]?.version_id || initial;
  if (against.value === 'initial') return initial;
  const chosen = [...versions.value].reverse().find(version => version.actions.some(action => action !== 'kept'));
  return chosen && chosen.version_id !== id ? chosen.version_id : null;
}
async function load(id) {
  content.value = {state: 'loading'};
  try {
    const data = await fetchVersion(id);
    if (open.value !== id) return;
    if (!data) { content.value = {state: 'missing'}; return; }
    const otherId = comparisonId(data, id);
    const reported = (data.parents || []).find(row => row.version_id === otherId);
    const other = otherId === null ? null : reported || await fetchVersion(otherId).catch(() => null);
    if (open.value !== id) return;
    const name = otherId && (labelOf.value.get(otherId) || otherId.slice(0, 10));
    // Without a reported parent the parent view falls back to the initial version, and says so.
    const tag = reported ? t('父版本') : against.value === 'selected' ? t('已选版本')
      : against.value === 'parent' ? t('初始版本（没有上报父版本）') : t('初始版本');
    content.value = {state: 'ready', parts: Object.entries(data.components || {}).map(([part, text]) => {
      const before = other?.components?.[part];
      return {name: part, against: before !== undefined ? `${tag} ${name}` : '', same: before === text, diff: diffRows(before ?? '', text)};
    })};
  } catch (error) {
    if (open.value === id) content.value = {state: 'error', message: t('读取失败：{p0}', {p0: error.message})};
  }
}
function toggle(id) {
  if (open.value === id) { open.value = ''; return; }
  open.value = id;
  unfolded.value = new Set();
  load(id);
}
function reload() { if (open.value) load(open.value); }
</script>
<style scoped>
.controls { display: flex; flex-wrap: wrap; gap: 8px; padding: 4px 20px 0; }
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
.part h3 .count { font-family: var(--sans); font-weight: 500; margin-left: 10px; }
.good { color: var(--good); }
.diff { margin: 0; max-height: 420px; overflow: auto; font: 12px/1.5 var(--mono); background: var(--panel); border-radius: 8px; padding: 8px 0; }
.ln { position: relative; min-height: 1.5em; padding: 0 10px 0 22px; white-space: pre-wrap; overflow-wrap: anywhere; }
.sign { position: absolute; left: 0; width: 22px; text-align: center; color: var(--ink-3); user-select: none; }
.ln.added { color: var(--ink); background: var(--good-soft); }
.ln.removed { color: var(--ink-2); background: var(--crit-soft); }
.ln.added .sign { color: var(--good); }
.ln.removed .sign { color: var(--crit); }
.ln.same { color: var(--ink-3); }
.ln.added .w { background: color-mix(in srgb, var(--good) 28%, transparent); border-radius: 2px; }
.ln.removed .w { background: color-mix(in srgb, var(--crit) 24%, transparent); border-radius: 2px; text-decoration: line-through; text-decoration-color: color-mix(in srgb, var(--crit) 60%, transparent); }
.fold { display: block; width: 100%; text-align: left; padding: 2px 10px 2px 22px; color: var(--accent); font: 12px/1.5 var(--sans); background: var(--sunk); }
.fold:hover { text-decoration: underline; }
</style>
