/** Number, time and label formatting shared by every view. */
import {t, language} from './i18n.js';

/** Axis tick for a ratio: as many decimals as the tick needs (97.5%, 95%), never a rounded label. */
export function pctTick(value) {
  return Number.isFinite(value) ? Number((value * 100).toFixed(2)) + '%' : '';
}
export function pct(value, digits = 1) {
  return Number.isFinite(value) ? (value * 100).toFixed(digits) + '%' : '—';
}
export function num(value) {
  if (!Number.isFinite(value)) return '—';
  if (Number.isInteger(value)) return value.toLocaleString('en-US');
  const abs = Math.abs(value);
  return abs !== 0 && (abs < 1e-3 || abs >= 1e6) ? value.toExponential(3) : Number(value.toPrecision(4)).toString();
}
const RATIO_NAME = /(accuracy|_rate$|^rate$|ratio|pass@|pass_rate|win_rate)/i;
/** Short axis tick text: 0.00008 -> 8e-5, 12500 -> 12.5k. */
export function tick(value) {
  if (!Number.isFinite(value)) return '';
  const abs = Math.abs(value);
  if (abs === 0) return '0';
  if (abs < 1e-3) return value.toExponential(0).replace('e-', 'e-');
  if (abs >= 1e6) return Number((value / 1e6).toPrecision(3)) + 'M';
  if (abs >= 1e4) return Number((value / 1e3).toPrecision(3)) + 'k';
  return String(Number(value.toPrecision(3)));
}
/** A metric value: ratios in [0, 1] whose name says so read as percentages. */
export function metricText(name, value) {
  return RATIO_NAME.test(name || '') && value >= 0 && value <= 1 ? pct(value) : num(value);
}
/** Chart y-format for a named metric: exact values in tooltips, short ticks on the axis. */
export function metricFormat(name) {
  return (value, exact) => exact ? metricText(name, value) : RATIO_NAME.test(name || '') && value >= 0 && value <= 1 ? pctTick(value) : tick(value);
}
export function duration(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return '—';
  if (seconds < 1) return Math.round(seconds * 1000) + ' ms';
  if (seconds < 60) return seconds.toFixed(seconds < 10 ? 1 : 0) + ' s';
  const whole = Math.round(seconds), h = Math.floor(whole / 3600), m = Math.floor(whole % 3600 / 60), s = whole % 60;
  return h ? `${h} h ${String(m).padStart(2, '0')} min` : `${m} min ${String(s).padStart(2, '0')} s`;
}
export function ago(ms) {
  if (!Number.isFinite(ms)) return '—';
  const s = Math.max(0, Math.round(ms / 1000));
  if (s < 60) return t('{p0} 秒前', {p0: s});
  if (s < 3600) return t('{p0} 分钟前', {p0: Math.floor(s / 60)});
  if (s < 86400) return t('{p0} 小时前', {p0: Math.floor(s / 3600)});
  return t('{p0} 天前', {p0: Math.floor(s / 86400)});
}
export function clock(iso) {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? '—' : date.toLocaleTimeString('en-GB', {hour12: false});
}
export function dateTime(iso) {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return '—';
  return new Intl.DateTimeFormat(language.value === 'zh' ? 'zh-CN' : 'en-US', {
    year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false}).format(date);
}
const SPLITS = {dev: '验证集', validation: '验证集', development: '验证集', search: '搜索集', train: '训练集',
  train_unlabeled: '无标注训练集', test: '封存集', heldout: '封存集', sealed: '封存集'};
export function splitName(split) {
  return split ? t(SPLITS[split] || split) : t('未标注');
}
const STATUSES = {completed: '完成', finished: '已结束', failed: '失败', running: '运行中', starting: '启动中',
  cancelled: '已取消', waiting: '等待中', pending: '排队中', rejected: '被拒绝', admitted: '已接受', unknown: '未知'};
export function statusName(status) {
  return t(STATUSES[status] || status || '未知');
}
export function statusTone(status) {
  return ({completed: 'good', finished: 'good', admitted: 'good', failed: 'bad', rejected: 'bad',
    running: 'live', starting: 'live', waiting: 'live', pending: 'live'})[status] || 'neutral';
}
