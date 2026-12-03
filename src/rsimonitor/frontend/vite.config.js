import {defineConfig} from 'vite';
import vue from '@vitejs/plugin-vue';
import {attributions} from './attributions.mjs';

// One IIFE bundle and one stylesheet, served by rsimonitor/server.py from static/app.
export default defineConfig({
  define: {
    'process.env.NODE_ENV': JSON.stringify('production'),
    __VUE_OPTIONS_API__: false, __VUE_PROD_DEVTOOLS__: false, __VUE_PROD_HYDRATION_MISMATCH_DETAILS__: false,
  },
  plugins: [attributions(), vue()],
  build: {
    outDir: '../static/app', emptyOutDir: true,
    lib: {entry: 'main.js', formats: ['iife'], name: 'RSIMonitorApp', fileName: () => 'monitor.js', cssFileName: 'monitor'},
    rollupOptions: {output: {inlineDynamicImports: true}},
  },
});
