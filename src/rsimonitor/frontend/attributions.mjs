import fs from 'node:fs';
import path from 'node:path';

/** Prepend the license files of every bundled npm package to the built script. */
export function attributions() {
  return {name: 'rsimonitor-third-party-notices', generateBundle(_options, bundle) {
    const roots = new Set();
    for (const output of Object.values(bundle)) if (output.type === 'chunk') for (const id of Object.keys(output.modules)) {
      const marker = '/node_modules/', index = id.lastIndexOf(marker);
      if (index < 0) continue;
      const rest = id.slice(index + marker.length).split('/');
      const name = rest[0].startsWith('@') ? rest.slice(0, 2).join('/') : rest[0];
      roots.add((id.slice(0, index + marker.length) + name).replaceAll('\0', ''));
    }
    let notice = 'RSIMonitor. Copyright RSIComposer contributors. Apache-2.0.\n\nBundled dependencies:\n';
    for (const root of [...roots].sort()) {
      const metadata = JSON.parse(fs.readFileSync(path.join(root, 'package.json'), 'utf8'));
      const files = fs.readdirSync(root).filter(name => /^(license|licence|copying|notice)(\.|$|-)/i.test(name));
      if (!files.length) throw new Error('Bundled package has no license file: ' + metadata.name);
      notice += `\n${metadata.name} ${metadata.version}\n`;
      for (const name of files) notice += fs.readFileSync(path.join(root, name), 'utf8') + '\n';
    }
    for (const output of Object.values(bundle)) if (output.type === 'chunk') output.code = '/*!\n' + notice.replaceAll('*/', '* /') + '\n*/\n' + output.code;
  }};
}
