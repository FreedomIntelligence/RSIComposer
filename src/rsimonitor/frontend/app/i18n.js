/** UI copy is keyed by its Chinese source text; reported run text never passes through t(). */
import {ref} from 'vue';
import {english} from './messages.js';

const KEY = 'rsimonitor.language';
export const language = ref('zh');
try {
  const saved = localStorage.getItem(KEY);
  if (saved === 'zh' || saved === 'en') language.value = saved;
} catch { /* Storage is optional. */ }
document.documentElement.lang = language.value === 'zh' ? 'zh-CN' : 'en';

export function t(key, params = {}) {
  if (key === undefined || key === null) return '';
  const text = language.value === 'en' && Object.hasOwn(english, key) ? english[key] : String(key);
  return text.replace(/\{(\w+)\}/g, (token, name) => Object.hasOwn(params, name) ? String(params[name]) : token);
}
export function setLanguage(next) {
  if (next !== 'zh' && next !== 'en') return;
  language.value = next;
  document.documentElement.lang = next === 'zh' ? 'zh-CN' : 'en';
  try { localStorage.setItem(KEY, next); } catch { /* Keep the in-memory preference. */ }
}
