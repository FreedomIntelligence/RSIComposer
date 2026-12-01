"""Network-free tests for the opt-in MetaRSI AIME data preparation command."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

from rsicomposer.algorithms.meta_rsi import prepare_aime as aime
from rsicomposer.labs.math.tasks import load_splits
from rsicomposer.loops.contracts.profiles import SPLIT_ROLES


PARENT_ROLES = {'train': 'train', 'search': 'dev', 'validation': 'dev', 'test': 'sealed'}
META_ROLES = {'train': 'train', 'meta_search': 'dev', 'meta_validation': 'dev'}
FIGURE = r'[asy] draw((0, 0)--(1, 1)); [/asy]'


class MockTable:
    def __init__(self, rows):
        self.rows = rows
        self.num_rows = len(rows)

    def to_pylist(self):
        return self.rows


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


class PrepareAIMETests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.raw = self.root / 'raw'
        self.sources = dict(aime._SOURCES)
        self.enterContext(patch.object(aime, '_SOURCES', self.sources))
        self.reader = self.enterContext(patch.object(aime, '_parquet_reader', return_value=self.decode))
        self.sealed = {year: [{'problem_idx': n, 'problem': f'Fixture sealed {year}, number {n}.',
                               'answer': n - 1} for n in range(1, 31)] for year in (2025, 2026)}
        self.sealed[2026][16]['problem'] += '\n' + FIGURE
        variant = self.sealed[2026][24]
        self.canonical_prompt = variant['problem'] + ' greatest'
        variant['problem'] += ' sum'
        variant['answer'] = 850
        start = len(variant['problem']) - len('sum')
        self.variant_spec = {'pinned_answer': '850', 'published_answer': '340',
                             'pinned_prompt_sha256': sha256(variant['problem'].encode()).hexdigest(),
                             'canonical_prompt_sha256': sha256(self.canonical_prompt.encode()).hexdigest(),
                             'replace_codepoints': [start, start + len('sum')], 'replacement': 'greatest'}
        self.enterContext(patch.object(aime, '_KEY_VARIANTS', {'aime-2026-ii-10': self.variant_spec}))
        key = {}
        for year, rows in self.sealed.items():
            self.store(f'aime_{year}', rows)
            for name, exam in (('i', rows[:15]), ('ii', rows[15:])):
                answers = [340 if row is variant else row['answer'] for row in exam]
                content = ''.join(f'{answer:03d}\n' for answer in answers).encode('ascii')
                key[f'aime-{year}-{name}'] = sha256(content).hexdigest()
        self.enterContext(patch.object(aime, '_KEY_SHA256', key))
        self.dev = []
        for year in (2022, 2023, 2024):
            for exam in ('I', 'II'):
                for n in range(1, 16):
                    self.dev.append({'id': len(self.dev), 'problem': f'Fixture historical {year} {exam} #{n}.',
                                     'answer': str(n), 'url': 'https://artofproblemsolving.com/wiki/index.php/'
                                     f'{year}_AIME_{exam}_Problems/Problem_{n}'})
        self.store('aime_dev', self.dev)
        self.train = [{'problem': f'Fixture MATH problem #{n}.', 'solution': fr'Consider \boxed{{{n}}}.'}
                      for n in range(1, 25)]
        self.train.extend([dict(self.train[0]), {'problem': 'signed negative', 'solution': r'\boxed{-2}'},
                           {'problem': self.sealed[2026][16]['problem'].removesuffix('\n' + FIGURE),
                            'solution': r'\boxed{123}'},
                           {'problem': 'fixture historical 2024 II #2.', 'solution': r'\boxed{123}'},
                           {'problem': variant['problem'], 'solution': r'\boxed{850}'},
                           {'problem': self.canonical_prompt, 'solution': r'\boxed{340}'}])
        self.store('math_train', self.train)

    @staticmethod
    def decode(buffer, *, columns):
        return MockTable([{key: row[key] for key in columns} for row in json.load(buffer)])

    def store(self, name, rows):
        payload = json.dumps(rows).encode('utf-8')
        source = self.sources[name] = replace(self.sources[name], count=len(rows), size=len(payload),
                                              sha256=sha256(payload).hexdigest())
        path = self.raw / source.offline_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return path

    def test_default_is_relocatable_disjoint_and_preserves_full_sealed_exam(self):
        first, second = self.root / 'generated', self.root / 'repeated'
        with patch.object(aime, 'urlopen') as network:
            parent, meta = aime.prepare(first, source_dir=self.raw)
            aime.prepare(second, source_dir=self.raw)
            network.assert_not_called()
        self.assertEqual((parent, meta), (first / 'manifest.json', first / 'meta-manifest.json'))
        self.assertEqual({p.name for p in first.iterdir()}, {p.name for p in second.iterdir()})
        for file in first.iterdir():
            self.assertEqual(file.read_bytes(), (second / file.name).read_bytes())
        relocated = first.rename(self.root / 'relocated')
        mounts = {}
        for manifest, roles in (('manifest.json', PARENT_ROLES), ('meta-manifest.json', META_ROLES)):
            mounted, bindings, _, _ = load_splits(relocated / manifest,
                                                  {split: SPLIT_ROLES[role] for split, role in roles.items()},
                                                  role_names=roles, budgets=False)
            self.assertEqual({binding.split: binding.role for binding in bindings}, roles)
            if 'train' in mounts:
                self.assertEqual([row.id for row in mounts['train']], [row.id for row in mounted['train']])
            mounts.update(mounted)
        all_rows = [row for rows in mounts.values() for row in rows]
        self.assertEqual(len(all_rows), 100)
        self.assertEqual(len({row.id for row in all_rows}), len(all_rows))
        self.assertEqual(len({aime._identity(row.prompt) for row in all_rows}), len(all_rows))
        self.assertEqual(len(mounts['test']), 60)
        self.assertEqual({row.benchmark for row in mounts['test']}, set(aime._KEY_SHA256))
        self.assertEqual({row.answer for row in mounts['test'][:2]}, {'000', '001'})
        sealed = read_rows(relocated / 'test-aime-2026-ii.jsonl')
        self.assertEqual(sealed[1]['prompt'], self.sealed[2026][16]['problem'])
        self.assertEqual(sealed[1]['competition'], 'aime-2026-ii')
        self.assertEqual(sealed[1]['problem_number'], 2)
        self.assertEqual(sealed[1]['source_id'], 17)
        self.assertEqual((sealed[9]['prompt'], sealed[9]['answer'], sealed[9]['statement_variant']),
                         (self.canonical_prompt, '340', 'published-wording-restored'))
        self.assertTrue(all('solution' not in row for file in relocated.glob('*.jsonl') for row in read_rows(file)))
        provenance = json.loads((relocated / 'provenance.json').read_bytes())
        self.assertEqual(provenance['figures']['by_id']['aime-2026-ii-02'], ['asymptote-source'])
        self.assertEqual(provenance['selection']['train_stats'], {'eligible': 24, 'duplicate_train_prompt': 1,
                                                                  'overlap_with_historical_or_sealed': 4,
                                                                  'non_aime_integer': 1})
        audit = provenance['answer_key_audit']
        self.assertEqual((audit['matches_before_normalization'], audit['matches_after_normalization']), (59, 60))
        self.assertEqual(provenance['selection']['sealed']['mode'], 'full_public_aime_2025_2026')
        self.assertEqual(provenance['manifests']['manifest.json'], sha256(
            (relocated / 'manifest.json').read_bytes()).hexdigest())

    def test_fetch_only_on_explicit_request_and_pilot_is_not_the_full_benchmark(self):
        output = self.root / 'pilot'
        payload = {source.url: (self.raw / source.offline_path).read_bytes() for source in self.sources.values()}
        with patch.object(aime, 'urlopen', side_effect=lambda url, timeout: BytesIO(payload[url])) as network:
            with redirect_stdout(StringIO()):
                self.assertEqual(aime.main(['--fetch', '--output-dir', str(output), '--train-count', '2',
                                            '--dev-count', '3', '--pilot-sealed-count', '5']), 0)
            self.assertEqual(network.call_args_list, [call(source.url, timeout=30) for source in self.sources.values()])
        test = json.loads((output / 'manifest.json').read_bytes())['splits']['test']
        self.assertEqual([source['count'] for source in test], [2, 1, 1, 1])
        self.assertTrue(all(source['benchmark'].startswith('pilot-aime-') for source in test))
        provenance = json.loads((output / 'provenance.json').read_bytes())
        self.assertEqual({k: provenance['selection']['sealed'][k] for k in ('count', 'full_count', 'mode')},
                         {'count': 5, 'full_count': 60, 'mode': 'pilot_subset'})
        self.assertEqual(len(provenance['row_ids']['search']), 3)
        self.assertEqual(len(provenance['row_ids']['meta_search']), 3)

    def test_listing_requires_neither_conversion_nor_network(self):
        stdout = StringIO()
        with redirect_stdout(stdout), patch.object(aime, 'urlopen') as network:
            self.assertEqual(aime.main(['--list-sources']), 0)
            network.assert_not_called()
        self.reader.assert_not_called()
        sources = json.loads(stdout.getvalue())
        self.assertIn('CC-BY-NC-SA-4.0', {value['dataset_card_license'] for value in sources['sources'].values()})
        self.assertTrue(all(value['revision'] in value['url'] for value in sources['sources'].values()))

    def test_validation_fails_before_reading_any_data(self):
        output = self.root / 'absent'
        for options in ({}, {'fetch': True, 'source_dir': self.raw}, {'fetch': True, 'train_count': False},
                        {'fetch': True, 'dev_count': 23}, {'fetch': True, 'pilot_sealed_count': 60}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                aime.prepare(output, **options)
        self.reader.assert_not_called()
        self.assertFalse(output.exists())
        output.mkdir()
        with self.assertRaises(FileExistsError):
            aime.prepare(output, fetch=True)
        self.reader.assert_not_called()

    def test_invalid_bytes_rejected_before_conversion_and_no_partial_output(self):
        source = self.sources['math_train']
        path = self.raw / source.offline_path
        path.write_bytes(b'X' + path.read_bytes()[1:])
        output = self.root / 'missing' / 'output'
        stderr = StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as failure:
            aime.main(['--output-dir', str(output), '--source-dir', str(self.raw)])
        self.assertEqual(failure.exception.code, 1)
        self.assertIn('SHA-256 mismatch', stderr.getvalue())
        self.assertFalse(output.parent.exists())
        with patch.object(aime, 'urlopen') as network:
            stream = network.return_value.__enter__.return_value
            stream.read.return_value = b'x' * (source.size + 1)
            with self.assertRaisesRegex(ValueError, 'exceeds its .*byte limit'):
                aime.prepare(output, fetch=True)
            stream.read.assert_called_once_with(source.size + 1)

    def test_normalization_fails_on_unexpected_pinned_text_even_for_a_pilot(self):
        output = self.root / 'output'
        self.sealed[2026][24]['problem'] += ' changed'
        self.store('aime_2026', self.sealed[2026])
        with self.assertRaisesRegex(ValueError, 'unexpected pinned wording or answer'):
            aime.prepare(output, source_dir=self.raw, pilot_sealed_count=1)
        self.assertFalse(output.exists())

    def test_historical_and_sealed_ids_duplicates_and_key_checks_fail_closed(self):
        output = self.root / 'output'
        self.sealed[2025][0]['answer'] = 998
        self.store('aime_2025', self.sealed[2025])
        with self.assertRaisesRegex(ValueError, 'key fingerprint'):
            aime.prepare(output, source_dir=self.raw)
        self.sealed[2025][0]['answer'] = 0
        self.store('aime_2025', self.sealed[2025])
        self.dev[0]['url'] = self.dev[0]['url'].replace('2022', '2026')
        self.store('aime_dev', self.dev)
        with self.assertRaisesRegex(ValueError, 'official 2022–2024 exams'):
            aime.prepare(output, source_dir=self.raw)
        self.dev[0]['url'] = self.dev[0]['url'].replace('2026', '2022')
        self.dev[0]['problem'] = '  ＦＩＸＴＵＲＥ sealed 2026, number $17$. '
        self.store('aime_dev', self.dev)
        with self.assertRaisesRegex(ValueError, 'duplicate normalized prompt'):
            aime.prepare(output, source_dir=self.raw)
        self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
