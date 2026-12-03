<template>
  <header class="top">
    <a class="brand" href="./">RSIMonitor</a>
    <span class="sync" :class="{bad: store.error}" role="status">
      <i></i>{{ store.error ? t(store.error.key, store.error.params) : store.syncedAt ? t('已同步 · {p0}', {p0: ago(store.now - store.syncedAt)}) : t('正在同步') }}
    </span>
    <span class="space"></span>
    <button type="button" class="ghost" :title="t('立即同步')" :aria-label="t('立即同步')" @click="refresh"><Icon name="rotate-cw" /></button>
    <button type="button" class="ghost" :title="t('主题')" :aria-label="t('主题')" @click="cycleTheme"><Icon :name="THEME_ICONS[store.theme]" /></button>
    <button type="button" class="ghost lang" :title="t('界面语言')" @click="setLanguage(language === 'zh' ? 'en' : 'zh')">{{ language === 'zh' ? 'EN' : '中' }}</button>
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
</template>
<script setup>
import {computed} from 'vue';
import Icon from './components/Icon.vue';
import RunRail from './components/RunRail.vue';
import RunHeader from './components/RunHeader.vue';
import Board from './pages/Board.vue';
import Metrics from './pages/Metrics.vue';
import Logs from './pages/Logs.vue';
import Compare from './pages/Compare.vue';
import {t, language, setLanguage} from './app/i18n.js';
import {ago} from './app/format.js';
import {derive} from './app/model.js';
import {refresh, setTheme, snapshot, store} from './app/store.js';
const PAGES = {board: Board, metrics: Metrics, logs: Logs};
const THEME_ICONS = {auto: 'sun-moon', light: 'sun', dark: 'moon'};
const view = computed(() => snapshot.value ? derive(snapshot.value) : null);
const cycleTheme = () => setTheme({auto: 'light', light: 'dark', dark: 'auto'}[store.theme]);
</script>
