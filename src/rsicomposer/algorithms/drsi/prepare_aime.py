"""Prepare the pinned AIME 2024, 2025 and 2026 text editions for DRSI's AIME MathLab."""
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
    2026: ('164ef934aec98931a0182b82494a0836f0bdb3bb', '26ff9483c7d5ff81ce0299a3f5c763c06eb182774a08ad1241ed6af3259dae0b'),
}
# Answer rows with the wiki page of each problem.
LABELS = {
    2024: ('90aca6b5d5293ef5079bc6aec0fa547a1c69b8ea', 'a5ae143b8318f35f0415880c8bff965c0858bd675717a692da1907b29b3a78bc'),
    2025: ('81709dbfdcd188eed90679811908581e5d6a91b9', '659f9a5dd2835c26189b94d99b93710a57f0be669fbb19ca01abb0bb553c316a'),
}
# AIME 2026 answers, rows numbered 1-30 in exam order (I, then II): repository, file, revision and hash.
NUMBERED_LABELS = {
    2026: ('math-ai/aime26', 'aime2026.jsonl', '79037aebdb6580008fb960d17cb21fd3099083e3',
           '52822957957a3f577d1e9706c36a66a8108a3f99b6aff424cfb72dff0094a9ee'),
}
# Published keys at https://live.poshenloh.com/past-contests/aime/<year><part>/answers.
# Hash the 15 answers in question order, three ASCII digits and a newline apiece.
# 2026 II differs from that page in problem 10: the statement here asks for the sum of all possible values
# of BC (850, as in math-ai/aime26 and MathArena/aime_2026); the page asks for the greatest value (340).
ANSWER_KEYS = {
    (2024, 'I'): '91c483e725a3a51b4f30e2939539129781e41a13a2f66a2669124c9b3ada1524',
    (2024, 'II'): '4eb158c087c7f545536bbf04d48897601b6b12a869ea1242fb1f1833f8e06a76',
    (2025, 'I'): 'eeea941d89c324ea72429274e637a6fab010ad243d54191608ddf6de6fa36d57',
    (2025, 'II'): 'b4c1e981102bf087a27dce0f103f1ba88e07af42ea95123f5fefbc17c9d08b27',
    (2026, 'I'): '48af5fa0946aa4bbde9c78affe356fd669f494f896f2d6df463f7163f3787898',
    (2026, 'II'): '4e48331a12a9c32a829faa00f14176ce890d834f7797280cec591f8d36f682bd',
}


def read_source(repository, filename, pin, source_dir, local=None):
    revision, expected = pin
    if source_dir is None:
        url = f'https://huggingface.co/datasets/{repository}/resolve/{revision}/{filename}'
        with urlopen(url, timeout=30) as stream:
            raw = stream.read(262144)
    else:
        raw = (source_dir / (local or filename)).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f'{local or filename} differs from the pinned upstream file')
    return raw


def read_labels(year, source_dir):
    """The answer text of each problem, as (paper, number, answer) in the order of the label file."""
    if year in NUMBERED_LABELS:
        repository, filename, *pin = NUMBERED_LABELS[year]
        rows = [json.loads(line) for line in read_source(
            repository, filename, pin, source_dir, f'aime{year}-answers.jsonl').splitlines()]
        if [row['id'] for row in rows] != list(range(1, 31)):
            raise ValueError(f'AIME {year} answers must be numbered 1 through 30')
        return [('I' if row['id'] <= 15 else 'II', (row['id'] - 1) % 15 + 1, str(row['answer'])) for row in rows]
    labels = read_source(f'lchen001/AIME{year}', f'AIME{year}.csv', LABELS[year], source_dir)
    locator = re.compile(rf'https://artofproblemsolving\.com/wiki/index\.php/{year}_AIME_(I|II)_Problems/Problem_(\d+)')
    found = []
    for row in csv.DictReader(StringIO(labels.decode('utf-8-sig'), newline='')):
        match = locator.fullmatch(row['Source'])
        if not match or row['Year'] != str(year) or row['Part'] != match[1]:
            raise ValueError(f'AIME {year} has inconsistent problem metadata')
        found.append((match[1], int(match[2]), row['Answer']))
    return found


def convert(year, source_dir):
    questions = read_source(f'kumarjau1998/AIME{year}', f'aime{year}.jsonl', STATEMENTS[year], source_dir)
    statements = {}
    for line in questions.splitlines():
        item = json.loads(line)
        ident = item['problem_id']
        if str(item['year']) != str(year) or ident in statements or not item['statement'].strip():
            raise ValueError(f'Invalid or repeated statement: {ident}')
        statements[ident] = item['statement']
    papers = {'I': {}, 'II': {}}
    for group, number, answer in read_labels(year, source_dir):
        ident = f'AIME{year}-{group}-{number:02d}'
        prompt = statements.pop(ident, None)
        if prompt is None or not re.fullmatch(r'[0-9]{1,3}', answer):
            raise ValueError(f'Invalid or unmatched label for {ident}')
        papers[group][number] = {'id': ident, 'benchmark': f'aime{year}', 'group': group,
                                 'number': number, 'prompt': prompt, 'answer': int(answer)}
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
    held_out = (CONFIGS / 'manifest-dev-2024-2025-test-2026.json').read_bytes()
    files = {2024: splits['dev'], 2025: json.loads(bundle)['benchmarks']['aime2025'],
             2026: json.loads(held_out)['splits']['test']}
    for year, entry in files.items():
        target = destination / entry['file']
        if target.is_file() and sha256(target.read_bytes()).hexdigest() == entry['sha256']:
            continue
        data = convert(year, source_dir)
        if sha256(data).hexdigest() != entry['sha256']:
            raise ValueError(f'{target.name} differs from the frozen benchmark')
        atomic_write(target, data)
    dev_sources = [{**files[year], 'benchmark': f'aime{year}', 'verifier': splits['dev']['verifier']}
                   for year in (2024, 2025)]
    if json.loads(held_out)['splits']['dev'] != dev_sources:
        raise ValueError('The AIME 2026 test manifest differs from the frozen development files')
    pooled = {'schema_version': 1, 'splits': {'dev': dev_sources}}
    pooled_bytes = (json.dumps(pooled, indent=2) + '\n').encode('utf-8')
    for name, data in (('benchmarks.json', bundle), ('manifest.json', manifest),
                       ('manifest-dev-2024-2025.json', pooled_bytes),
                       ('manifest-dev-2024-2025-test-2026.json', held_out)):
        path = destination / name
        if not path.is_file() or path.read_bytes() != data:
            atomic_write(path, data)
    print(f'AIME ready in {destination} with 30 questions per year. '
          'Use manifest-dev-2024-2025-test-2026.json for 60 development questions (2024 and 2025) and '
          'the 2026 test split, manifest-dev-2024-2025.json for the development questions alone, '
          'or manifest.json for 2024 development and 2025 sealed evaluation.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, default=Path('.local/drsi-aime'),
                        help='Write the prepared MathLab inputs here (default: .local/drsi-aime)')
    parser.add_argument('--source-dir', type=Path, help='Use local aime<year>.jsonl statements and AIME<year>.csv answer files, '
                             'and aime2026-answers.jsonl for the 2026 answers')
    options = parser.parse_args()
    try:
        prepare(options.destination, options.source_dir)
    except (OSError, HTTPException, ValueError) as error:
        parser.exit(1, f'AIME preparation failed: {error}\n')
