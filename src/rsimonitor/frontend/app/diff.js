/** Line diff for published version text: longest common subsequence, as runs of kept, added and removed lines. */
export function lineDiff(before, after) {
  const split = text => text === undefined || text === null || text === '' ? [] : String(text).split('\n');
  const a = split(before), b = split(after);
  if (a.length * b.length > 4e6) return [{kind: 'removed', lines: a}, {kind: 'added', lines: b}];
  const n = a.length, m = b.length, table = Array.from({length: n + 1}, () => new Uint32Array(m + 1));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--)
    table[i][j] = a[i] === b[j] ? table[i + 1][j + 1] + 1 : Math.max(table[i + 1][j], table[i][j + 1]);
  const out = [];
  const push = (kind, line) => {
    const last = out.at(-1);
    if (last && last.kind === kind) last.lines.push(line); else out.push({kind, lines: [line]});
  };
  let i = 0, j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) { push('same', a[i]); i++; j++; }
    else if (table[i + 1][j] >= table[i][j + 1]) push('removed', a[i++]);
    else push('added', b[j++]);
  }
  while (i < n) push('removed', a[i++]);
  while (j < m) push('added', b[j++]);
  return out;
}

const TOKENS = /\s+|[\p{L}\p{N}_]+|[^\s\p{L}\p{N}_]/gu;
const CJK = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/u;

/** Tokens of one line; CJK text has no spaces, so each of its characters is a token. */
function tokens(line) {
  return (line.match(TOKENS) || []).flatMap(token => CJK.test(token) ? [...token] : [token]);
}

/** Word-level diff of a removed and an added line, or null when they share too little to be worth marking. */
export function wordDiff(before, after) {
  const a = tokens(before), b = tokens(after), n = a.length, m = b.length;
  if (!n || !m || n * m > 250000) return null;
  const table = Array.from({length: n + 1}, () => new Uint32Array(m + 1));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--)
    table[i][j] = a[i] === b[j] ? table[i + 1][j + 1] + 1 : Math.max(table[i + 1][j], table[i][j + 1]);
  const left = [], right = [];
  const push = (side, text, changed) => {
    const last = side.at(-1);
    if (last && last.changed === changed) last.text += text; else side.push({text, changed});
  };
  let i = 0, j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) { push(left, a[i], false); push(right, b[j], false); i++; j++; }
    else if (table[i + 1][j] >= table[i][j + 1]) push(left, a[i++], true);
    else push(right, b[j++], true);
  }
  while (i < n) push(left, a[i++], true);
  while (j < m) push(right, b[j++], true);
  // Lines sharing under 40 % of their words were rewritten, not edited: marking scattered words would be noise.
  const words = list => list.filter(token => token.trim()).length;
  const kept = words(left.filter(seg => !seg.changed).flatMap(seg => tokens(seg.text)));
  if (2 * kept < 0.4 * (words(a) + words(b))) return null;
  return {before: joinGaps(left), after: joinGaps(right)};
}

/** Spaces between two changed stretches belong to the change, so a rewritten phrase reads as one mark. */
function joinGaps(segs) {
  const out = [];
  segs.forEach((seg, k) => {
    const gap = !seg.changed && !seg.text.trim() && segs[k - 1]?.changed && segs[k + 1]?.changed;
    const current = gap ? {...seg, changed: true} : seg, last = out.at(-1);
    if (last && last.changed === current.changed) last.text += current.text; else out.push({...current});
  });
  return out;
}

/** Rows for display: changed lines with word marks, and long unchanged stretches folded to `context` lines
 *  on each side of a change. A fold row carries the rows it hides so the reader can open it. */
export function diffRows(before, after, context = 2) {
  const chunks = lineDiff(before, after), rows = [];
  const plain = (kind, line) => ({kind, segs: [{text: line, changed: false}]});
  let added = 0, removed = 0;
  chunks.forEach((chunk, index) => {
    if (chunk.kind === 'same') {
      const lines = chunk.lines.map(line => plain('same', line));
      const head = index === 0 ? 0 : context, tail = index === chunks.length - 1 ? 0 : context;
      if (lines.length > head + tail + 3) {  // folding fewer than four lines saves nothing
        rows.push(...lines.slice(0, head), {kind: 'fold', rows: lines.slice(head, lines.length - tail)}, ...lines.slice(lines.length - tail));
      } else rows.push(...lines);
      return;
    }
    if (chunk.kind === 'removed') {
      removed += chunk.lines.length;
      const next = chunks[index + 1];
      if (next?.kind === 'added') {
        // A replaced block: pair lines in order and mark the words that changed inside each pair.
        const pairs = chunk.lines.map((line, k) => k < next.lines.length ? wordDiff(line, next.lines[k]) : null);
        chunk.marks = pairs;
        rows.push(...chunk.lines.map((line, k) => pairs[k] ? {kind: 'removed', segs: pairs[k].before} : plain('removed', line)));
        return;
      }
      rows.push(...chunk.lines.map(line => plain('removed', line)));
      return;
    }
    added += chunk.lines.length;
    const marks = chunks[index - 1]?.kind === 'removed' ? chunks[index - 1].marks || [] : [];
    rows.push(...chunk.lines.map((line, k) => marks[k] ? {kind: 'added', segs: marks[k].after} : plain('added', line)));
  });
  return {rows, added, removed};
}
