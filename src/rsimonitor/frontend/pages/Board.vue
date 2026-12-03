<template>
  <QualityPanel :view="view" :selected="store.selectedId" @select="select" />
  <section class="card">
    <header>
      <h2>{{ t('执行泳道') }}</h2>
      <span class="note">{{ t('竖线是 Controller 决策（浅色 = 没有上报理由），色块是操作；彩色块是评测，蓝色闪烁是正在运行') }}</span>
      <span class="space"></span>
      <div class="seg" role="group" :aria-label="t('横轴')">
        <button type="button" :aria-pressed="mode === 'seq'" @click="mode = 'seq'">{{ t('按顺序') }}</button>
        <button type="button" :aria-pressed="mode === 'time'" @click="mode = 'time'">{{ t('按时间') }}</button>
      </div>
    </header>
    <div class="body"><Swimlane :view="view" :mode="mode" :selected="store.selectedId" @select="select" /></div>
    <p v-if="view.decisions.derived && view.ops.length" class="foot-note">{{ t('这个快照没有 Controller 决策记录，决策线按操作的 decision_id 还原，不含 wait / finish 决策') }}</p>
  </section>
  <VersionTable :view="view" @select="select" />
  <div class="feed-split">
    <OperationFeed :view="view" :selected="store.selectedId" @select="select" />
    <ReceiptPanel :view="view" :selected="store.selectedId" @select="select" />
  </div>
</template>
<script setup>
import {ref} from 'vue';
import QualityPanel from '../components/QualityPanel.vue';
import Swimlane from '../components/Swimlane.vue';
import OperationFeed from '../components/OperationFeed.vue';
import ReceiptPanel from '../components/ReceiptPanel.vue';
import VersionTable from '../components/VersionTable.vue';
import {t} from '../app/i18n.js';
import {store} from '../app/store.js';
defineProps({view: {type: Object, required: true}});
const mode = ref('seq');
const select = id => { store.selectedId = id; };
</script>
<style scoped>
.feed-split { display: grid; grid-template-columns: minmax(0, 1.3fr) minmax(320px, 1fr); gap: 14px; align-items: start; }
.foot-note { margin: 0; padding: 0 14px 10px; font-size: 12px; color: var(--ink-3); }
@media (max-width: 1100px) { .feed-split { grid-template-columns: minmax(0, 1fr); } }
</style>
