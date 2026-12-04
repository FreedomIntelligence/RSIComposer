<template>
  <header class="top">
    <a class="brand" href="./">RSIMonitor</a>
    <span v-if="syncNote" class="sync" :class="{bad: store.error}" role="status"><i></i>{{ syncNote }}</span>
    <span class="space"></span>
    <button type="button" class="ghost" :title="t('立即同步')" :aria-label="t('立即同步')" @click="refresh"><Icon name="rotate-cw" /></button>
    <button v-if="canNotify" type="button" class="ghost" :aria-pressed="store.notify" :title="store.notify ? t('关闭提醒') : t('实验结束、停滞或 GPU 长时间空闲时提醒我')"
      :aria-label="t('实验结束、停滞或 GPU 长时间空闲时提醒我')" @click="toggleNotify"><Icon :name="store.notify ? 'bell-ring' : 'bell'" /></button>
    <button type="button" class="ghost" :title="t('主题')" :aria-label="t('主题')" @click="cycleTheme"><Icon :name="THEME_ICONS[store.theme]" /></button>
    <button type="button" class="ghost lang" :title="t('界面语言')" @click="setLanguage(language === 'zh' ? 'en' : 'zh')">{{ language === 'zh' ? 'EN' : '中' }}</button>
    <button type="button" class="ghost" :title="t('键盘快捷键')" :aria-label="t('键盘快捷键')" @click="store.help = !store.help"><Icon name="keyboard" /></button>
    <a class="ghost" href="https://github.com/FreedomIntelligence/RSIComposer" target="_blank" rel="noopener noreferrer" aria-label="GitHub" title="GitHub"><Icon name="github" /></a>
  </header>
  <div class="shell">
    <RunRail />
    <main id="main">
      <Compare v-if="store.view === 'compare'" />
      <template v-else-if="view">
        <RunHeader :view="view" />
        <component :is="PAGES[store.view] || Board" :key="view.snap.run_id" :view="view" />
      </template>
      <p v-else class="empty big">{{ store.runId ? t('正在读取实验快照…') : t('还没有实验。运行 rsicomposer run 后会出现在这里。') }}</p>
    </main>
  </div>
  <div v-if="store.help" class="help-backdrop" @click.self="store.help = false">
    <section class="help card" role="dialog" aria-modal="true" :aria-label="t('键盘快捷键')">
      <header><h2>{{ t('键盘快捷键') }}</h2></header>
      <dl class="body">
        <template v-for="[keys, text] in SHORTCUTS" :key="text"><dt><kbd v-for="key in keys" :key="key">{{ key }}</kbd></dt><dd>{{ t(text) }}</dd></template>
      </dl>
    </section>
  </div>
</template>
<script setup>
import {computed, onBeforeUnmount, onMounted, watch} from 'vue';
import Icon from './components/Icon.vue';
import RunRail from './components/RunRail.vue';
import RunHeader from './components/RunHeader.vue';
import Board from './pages/Board.vue';
import Metrics from './pages/Metrics.vue';
import Logs from './pages/Logs.vue';
import Compare from './pages/Compare.vue';
import {t, language, setLanguage} from './app/i18n.js';
import {ago, metricText, statusName, statusTone} from './app/format.js';
import {derive, resultSummary, selectionSplit} from './app/model.js';
import {refresh, setTheme, setView, snapshot, store, toggleNotify} from './app/store.js';
const PAGES = {board: Board, metrics: Metrics, logs: Logs};
const THEME_ICONS = {auto: 'sun-moon', light: 'sun', dark: 'moon'};
const SHORTCUTS = [[['1'], '看板'], [['2'], '指标'], [['3'], '日志'], [['4'], '对比'], [['/'], '搜索'],
  [['j', '↓'], '下一个操作'], [['k', '↑'], '上一个操作'], [['Esc'], '跟随最新 / 关闭'], [['?'], '显示快捷键']];
const view = computed(() => snapshot.value ? derive(snapshot.value) : null);
const cycleTheme = () => setTheme({auto: 'light', light: 'dark', dark: 'auto'}[store.theme]);
const canNotify = 'Notification' in window;

// Stay quiet while in sync; speak up only when the board may be showing old data.
const syncNote = computed(() => {
  if (store.error) return t(store.error.key, store.error.params);
  if (!store.syncedAt) return t('正在同步');
  return store.now - store.syncedAt > 10000 ? t('上次同步 {p0}', {p0: ago(store.now - store.syncedAt)}) : '';
});

// The tab says how the run is doing, so a background tab is enough to keep watch.
const COLORS = {good: '#34c759', bad: '#ff3b30', live: '#0a84ff', neutral: '#8e8e93'};
let favicon;
watch([view, language], () => {
  const current = view.value;
  if (!current) { document.title = 'RSIMonitor'; return; }
  const split = selectionSplit(current), best = resultSummary(current, split).best;
  const tone = statusTone(current.snap.status);
  document.title = [current.live ? '●' : tone === 'bad' ? '✕' : '✓', current.snap.experiment_name || current.snap.run_id,
    best ? metricText(current.primary.name, best.value) : '', statusName(current.snap.status)].filter(Boolean).join(' · ');
  favicon ||= Object.assign(document.querySelector('link[rel="icon"]') || document.head.appendChild(document.createElement('link')), {rel: 'icon'});
  favicon.href = 'data:image/svg+xml,' + encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><circle cx="8" cy="8" r="6" fill="${COLORS[tone]}"/></svg>`);
}, {immediate: true});

function onKey(event) {
  const target = event.target;
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  if (target instanceof HTMLElement && (target.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName))) {
    if (event.key === 'Escape') target.blur();
    return;
  }
  const views = {'1': 'board', '2': 'metrics', '3': 'logs', '4': 'compare'};
  if (views[event.key]) { setView(views[event.key]); event.preventDefault(); return; }
  if (event.key === '?') { store.help = !store.help; return; }
  if (event.key === 'Escape') { if (store.help) store.help = false; else store.selectedId = ''; return; }
  if (event.key === '/') {
    const box = document.querySelector('main input[type="search"]') || document.querySelector('#run-search');
    if (box) { event.preventDefault(); box.focus(); }
    return;
  }
  if (store.view === 'board' && view.value && ['j', 'k', 'ArrowDown', 'ArrowUp'].includes(event.key)) {
    // The feed lists newest first: "down" moves to an older operation.
    const ids = [...document.querySelectorAll('.feed tr[data-id]')].map(row => row.dataset.id);
    if (!ids.length) return;
    const current = ids.indexOf(store.selectedId || ids[0]);
    const next = ids[Math.min(ids.length - 1, Math.max(0, current + (['j', 'ArrowDown'].includes(event.key) ? 1 : -1)))];
    store.selectedId = next;
    document.querySelector(`.feed tr[data-id="${CSS.escape(next)}"]`)?.scrollIntoView({block: 'nearest'});
    event.preventDefault();
  }
}
onMounted(() => addEventListener('keydown', onKey));
onBeforeUnmount(() => removeEventListener('keydown', onKey));
</script>
<style scoped>
.help-backdrop { position: fixed; inset: 0; z-index: 40; display: grid; place-items: center; background: rgba(0, 0, 0, .25); padding: 16px; }
.help { width: min(380px, 100%); box-shadow: 0 20px 60px rgba(0, 0, 0, .25); }
.help dl { display: grid; grid-template-columns: auto 1fr; gap: 8px 16px; margin: 0; align-items: center; }
.help dt { display: flex; gap: 4px; }
.help dd { margin: 0; color: var(--ink-2); font-size: 13px; }
</style>
