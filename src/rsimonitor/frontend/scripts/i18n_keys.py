"""List UI strings (Chinese source keys) used by the monitor app and report missing or unused English entries.

Usage: python3 i18n_keys.py <frontend-dir>
Exit status 1 when an English entry is missing.
"""
import json
import pathlib
import re
import sys

root = pathlib.Path(sys.argv[1])
files = [root / 'App.vue', *sorted((root / 'pages').glob('*.vue')), *sorted((root / 'components').glob('*.vue')),
         *sorted(path for path in (root / 'app').glob('*.js') if path.name != 'messages.js')]
CJK = re.compile('[一-鿿]')
LITERAL = re.compile(r"'([^'\n]*)'")  # UI keys are always single-quoted, also inside templates
keys = {match.group(1) for path in files for match in LITERAL.finditer(path.read_text()) if CJK.search(match.group(1))}
body = (root / 'app/messages.js').read_text()
known = json.loads(body[body.index('{'):body.rindex('}') + 1])
missing, unused = sorted(keys - set(known)), sorted(set(known) - keys)
print('MISSING'); print(json.dumps(missing, ensure_ascii=False, indent=1))
print('UNUSED'); print(json.dumps(unused, ensure_ascii=False, indent=1))
sys.exit(1 if missing else 0)
