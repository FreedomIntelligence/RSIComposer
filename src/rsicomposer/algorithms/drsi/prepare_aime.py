"""Prepare the two pinned text editions for DRSI's AIME MathLab."""
import argparse
import csv
from hashlib import sha256
from http.client import HTTPException
from io import StringIO
import json
from pathlib import Path
import re
from urllib.request import urlopen

from rsicomposer.api import atomic_write


CONFIGS = Path(__file__).resolve().parent / 'configs'
# Fixed text transcriptions with diagram source, paired by exam and number with independent answer rows.
STATEMENTS = {
    2024: ('340c34a95ee2b4f6fb9decf10bc9ca9da1677026', '9d08f4af97e93a19ce3e4e4f0917f003785f2a44efe0713e2ac5a681c637e71f'),
    2025: ('ada46e3acee3935306317e06880c6e53841faa5a', '57bc12ae089c742d55af17a8985da5821df839a14262b857c7452777f3e00153'),
}
LABELS = {
    2024: ('90aca6b5d5293ef5079bc6aec0fa547a1c69b8ea', 'a5ae143b8318f35f0415880c8bff965c0858bd675717a692da1907b29b3a78bc'),
    2025: ('81709dbfdcd188eed90679811908581e5d6a91b9', '659f9a5dd2835c26189b94d99b93710a57f0be669fbb19ca01abb0bb553c316a'),
}
# Published keys at https://live.poshenloh.com/past-contests/aime/<year><part>/answers.
# Hash the 15 answers in question order, three ASCII digits and a newline apiece.
ANSWER_KEYS = {
    (2024, 'I'): '91c483e725a3a51b4f30e2939539129781e41a13a2f66a2669124c9b3ada1524',
    (2024, 'II'): '4eb158c087c7f545536bbf04d48897601b6b12a869ea1242fb1f1833f8e06a76',
    (2025, 'I'): 'eeea941d89c324ea72429274e637a6fab010ad243d54191608ddf6de6fa36d57',
    (2025, 'II'): 'b4c1e981102bf087a27dce0f103f1ba88e07af42ea95123f5fefbc17c9d08b27',
}


def read_source(year, owner, filename, pin, source_dir):
    revision, expected = pin
    if source_dir is None:
        url = f'https://huggingface.co/datasets/{owner}/AIME{year}/resolve/{revision}/{filename}'
        with urlopen(url, timeout=30) as stream:
            raw = stream.read(262144)
    else:
        raw = (source_dir / filename).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f'{filename} differs from the pinned upstream file')
    return raw


def convert(year, source_dir):
    questions = read_source(year, 'kumarjau1998', f'aime{year}.jsonl', STATEMENTS[year], source_dir)
    labels = read_source(year, 'lchen001', f'AIME{year}.csv', LABELS[year], source_dir)
    statements = {}
    for line in questions.splitlines():
        item = json.loads(line)
        ident = item['problem_id']
        if item['year'] != year or ident in statements or not item['statement'].strip():
            raise ValueError(f'Invalid or repeated statement: {ident}')
        statements[ident] = item['statement']
    locator = re.compile(rf'https://artofproblemsolving\.com/wiki/index\.php/{year}_AIME_(I|II)_Problems/Problem_(\d+)')
    papers = {'I': {}, 'II': {}}
    for row in csv.DictReader(StringIO(labels.decode('utf-8-sig'), newline='')):
        match = locator.fullmatch(row['Source'])
        if not match or row['Year'] != str(year) or row['Part'] != match[1]:
            raise ValueError(f'AIME {year} has inconsistent problem metadata')
        group, number = match[1], int(match[2])
        ident = f'AIME{year}-{group}-{number:02d}'
        prompt = statements.pop(ident, None)
        if prompt is None or not re.fullmatch(r'[0-9]{1,3}', row['Answer']):
            raise ValueError(f'Invalid or unmatched label for {ident}')
        papers[group][number] = {'id': ident, 'benchmark': f'aime{year}', 'group': group,
                                 'number': number, 'prompt': prompt, 'answer': int(row['Answer'])}
    if statements:
        raise ValueError(f'AIME {year} has statements without matching labels')

    lines = []
    for group, paper in papers.items():
        if paper.keys() != set(range(1, 16)):
            raise ValueError(f'AIME {year} {group} must contain problems 1 through 15')
        ordered = [paper[number] for number in range(1, 16)]
        key = ''.join(f"{item['answer']:03d}\n" for item in ordered).encode('ascii')
        if sha256(key).hexdigest() != ANSWER_KEYS[year, group]:
            raise ValueError(f'AIME {year} {group} differs from the published answer key')
        lines.extend(json.dumps(item, ensure_ascii=False, separators=(',', ':')) + '\n' for item in ordered)
    return ''.join(lines).encode('utf-8')


def prepare(destination, source_dir=None):
    manifest = (CONFIGS / 'manifest.json').read_bytes()
    splits = json.loads(manifest)['splits']
    bundle = (CONFIGS / 'benchmarks.json').read_bytes()
    if sha256(bundle).hexdigest() != splits['test']['sha256']:
        raise ValueError('The sealed benchmark manifest differs from the AIME split binding')
    files = {2024: splits['dev'], 2025: json.loads(bundle)['benchmarks']['aime2025']}
    for year, entry in files.items():
        target = destination / entry['file']
        if target.is_file() and sha256(target.read_bytes()).hexdigest() == entry['sha256']:
            continue
        data = convert(year, source_dir)
        if sha256(data).hexdigest() != entry['sha256']:
            raise ValueError(f'{target.name} differs from the frozen benchmark')
        atomic_write(target, data)
    dev_sources = [{**entry, 'benchmark': f'aime{year}', 'verifier': splits['dev']['verifier']}
                   for year, entry in files.items()]
    pooled = {'schema_version': 1, 'splits': {'dev': dev_sources}}
    pooled_bytes = (json.dumps(pooled, indent=2) + '\n').encode('utf-8')
    for name, data in (('benchmarks.json', bundle), ('manifest.json', manifest),
                       ('manifest-dev-2024-2025.json', pooled_bytes)):
        path = destination / name
        if not path.is_file() or path.read_bytes() != data:
            atomic_write(path, data)
    print(f'AIME ready in {destination} with 30 questions per year. '
          'Use manifest-dev-2024-2025.json for all 60 development questions, '
          'or manifest.json for 2024 development and 2025 sealed evaluation.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, default=Path('.local/drsi-aime'),
                        help='Write the prepared MathLab inputs here (default: .local/drsi-aime)')
    parser.add_argument('--source-dir', type=Path, help='Use local aime<year>.jsonl statements and AIME<year>.csv answer files')
    options = parser.parse_args()
    try:
        prepare(options.destination, options.source_dir)
    except (OSError, HTTPException, ValueError) as error:
        parser.exit(1, f'AIME preparation failed: {error}\n')
