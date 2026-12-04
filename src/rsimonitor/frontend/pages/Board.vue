<template>
  <QualityPanel :view="view" :selected="store.selectedId" @select="reveal" />
  <section class="card">
    <header>
      <h2>{{ t('执行泳道') }}</h2>
      <Tip :text="(view.decisions.derived ? t('这个快照没有 Controller 决策记录，竖线按操作还原，不含 wait / finish 决策。') + ' ' : '') + t('竖线是 Controller 的决策（浅色表示没有给出理由），色块是操作：绿色是评测，蓝色是正在运行，红色是失败。') + (view.snap.devices ? ' ' + t('最下面一行是本次运行所用 GPU 的平均利用率：按顺序时每列是该操作期间的平均值，按时间时是采样曲线。') : '')" />
      <span class="space"></span>
      <div class="seg" role="group" :aria-label="t('横轴')">
        <button type="button" :aria-pressed="mode === 'seq'" @click="mode = 'seq'">{{ t('按顺序') }}</button>
        <button type="button" :aria-pressed="mode === 'time'" @click="mode = 'time'">{{ t('按时间') }}</button>
      </div>
    </header>
    <div class="body"><Swimlane :view="view" :mode="mode" :selected="store.selectedId" @select="reveal" /></div>
  </section>
  <div class="feed-split">
    <OperationFeed :view="view" :selected="store.selectedId" @select="select" />
    <ReceiptPanel ref="receipt" :view="view" :selected="store.selectedId" @select="select" />
  </div>
  <VersionTable :view="view" @select="reveal" />
</template>
<script setup>
import {nextTick, ref} from 'vue';
import QualityPanel from '../components/QualityPanel.vue';
import Swimlane from '../components/Swimlane.vue';
import OperationFeed from '../components/OperationFeed.vue';
import ReceiptPanel from '../components/ReceiptPanel.vue';
import VersionTable from '../components/VersionTable.vue';
import Tip from '../components/Tip.vue';
import {t} from '../app/i18n.js';
import {store} from '../app/store.js';
defineProps({view: {type: Object, required: true}});
const mode = ref('seq'), receipt = ref(null);
const select = id => { store.selectedId = id; };
/** Selecting far from the receipt (lanes, chart, versions) brings the receipt into view and flashes it. */
async function reveal(id) {
  select(id);
  await nextTick();
  receipt.value?.reveal();
}
</script>
<style scoped>
.feed-split { display: grid; grid-template-columns: minmax(0, 1.4fr) minmax(340px, 1fr); gap: 16px; align-items: start; }
@media (max-width: 1100px) { .feed-split { grid-template-columns: minmax(0, 1fr); } }
</style>
