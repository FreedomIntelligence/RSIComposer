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
