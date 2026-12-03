/** RSIMonitor: read-only dashboard for RSIComposer runs. */
import {createApp} from 'vue';
import App from './App.vue';
import {start} from './app/store.js';
import './app/app.css';

createApp(App).mount('#app');
start();
