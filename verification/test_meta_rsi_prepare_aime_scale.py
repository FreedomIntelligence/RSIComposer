"""Network-free tests of the development-only AIME scaling bundle."""

from contextlib import redirect_stdout
from dataclasses import replace
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

from rsicomposer.algorithms.meta_rsi import prepare_aime as aime, prepare_aime_scale as scale
from rsicomposer.labs.math.tasks import jsonl_problems


class DevSourcesOnly(dict):
    def __getitem__(self, name):
        if name not in ('math_train', 'aime_dev'):
            raise AssertionError(f'Unexpected source lookup: {name}')
        return super().__getitem__(name)

    def __iter__(self):
        raise AssertionError('Use targeted lookups, not traversal of the full source catalog')

    keys = items = values = __iter__


class FakeTable:
    def __init__(self, stream, *, columns):
        self.rows = [{key: row[key] for key in columns} for row in json.load(stream)]
        self.num_rows = len(self.rows)

    def to_pylist(self):
        return self.rows


def read_jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def hash_order(revision, ident):
    return sha256(f'{revision}:{ident}'.encode('ascii')).digest()


class PrepareAimeScaleTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.raw = self.root / 'raw'
        self.sources = DevSourcesOnly({name: aime._SOURCES[name] for name in ('math_train', 'aime_dev')})
        self.enterContext(patch.object(aime, '_SOURCES', self.sources))
        self.reader = self.enterContext(patch.object(aime, '_parquet_reader', return_value=FakeTable))
        for helper in ('_read_sources', '_pack', '_sealed', '_write_bundle'):
            self.enterContext(patch.object(aime, helper, side_effect=AssertionError(f'Unexpected {helper}()')))

        history = {
            f'aime-{year}-{exam.lower()}-{number:02d}': {
                'id': year * 100 + (20 if exam == 'II' else 0) + number,
                'problem': f'Fixture historical {year} {exam} #{number}.',
                'answer': str(number), 'url': 'https://artofproblemsolving.com/wiki/index.php/'
                f'{year}_AIME_{exam}_Problems/Problem_{number}',
            }
            for year in (2022, 2023, 2024) for exam in ('I', 'II') for number in range(1, 16)
        }
        self.history = history
        self.history_order = sorted(history, key=lambda ident: hash_order(self.sources['aime_dev'].revision, ident))
        self.store('aime_dev', list(reversed(history.values())))

        train = [{'problem': f'Fixture MATH problem #{i}.', 'solution': fr'Consider \boxed{{{i}}}.'}
                 for i in range(300)]
        train.append(dict(train[0]))
        train.append({'problem': 'Ineligible signed answer', 'solution': r'\boxed{-2}'})
        # Normalized matches to one selected and one unselected historical row.
        self.overlaps = [history[ident]['problem'] for ident in (self.history_order[0], self.history_order[-1])]
        for prompt in self.overlaps:
            train.append({'problem': '  ' + prompt.replace('Fixture', 'ＦＩＸＴＵＲＥ').replace('#', '$#$'),
                          'solution': r'\boxed{123}'})
        self.store('math_train', train)
        ids = [f'math-counting-and-probability-train-{i:04d}' for i in range(301)]
        self.train_order = sorted(ids, key=lambda ident: hash_order(self.sources['math_train'].revision, ident))
        twins = [ident for ident in self.train_order if ident in (ids[0], ids[-1])]
        self.train_order.remove(twins[-1])

    def store(self, name, rows):
        payload = json.dumps(rows).encode('utf-8')
        source = replace(self.sources[name], count=len(rows), size=len(payload), sha256=sha256(payload).hexdigest())
        self.sources[name] = source
        path = self.raw / source.offline_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return path

    def test_default_and_small_share_exact_hash_order_and_fixed_dev(self):
        large, small, all_eligible = (self.root / name for name in ('large', 'small', 'all-eligible'))
        with patch.object(aime, 'urlopen', side_effect=AssertionError('Offline preparation performed a fetch')):
            manifest_path = scale.prepare(large, source_dir=self.raw)
            scale.prepare(small, train_count=8, source_dir=self.raw)
            scale.prepare(all_eligible, train_count=300, source_dir=self.raw)
        self.assertEqual(manifest_path, large / 'manifest.json')
        self.assertEqual({p.name for p in large.iterdir()}, {'manifest.json', 'train.jsonl', 'dev.jsonl'})
        train_bytes = (large / 'train.jsonl').read_bytes()
        self.assertEqual((small / 'train.jsonl').read_bytes(), b''.join(train_bytes.splitlines(keepends=True)[:8]))
        train = read_jsonl(large / 'train.jsonl')
        self.assertEqual([r['id'] for r in train], self.train_order[:256])
        all_train = read_jsonl(all_eligible / 'train.jsonl')
        self.assertEqual([r['id'] for r in all_train], self.train_order)
        self.assertTrue(all('solution' not in r and len(r['answer']) == 3 for r in all_train))
        self.assertFalse({aime._identity(r['prompt']) for r in all_train}
                         & {aime._identity(r['problem']) for r in self.history.values()})
        dev = read_jsonl(large / 'dev.jsonl')
        self.assertEqual([r['id'] for r in dev], self.history_order[:60])
        self.assertEqual([r['prompt'] for r in dev], [self.history[ident]['problem'] for ident in self.history_order[:60]])
        for output in (small, all_eligible):
            self.assertEqual((large / 'dev.jsonl').read_bytes(), (output / 'dev.jsonl').read_bytes())

    def test_manifest_binds_local_content_and_rejects_tampering(self):
        manifest_path = scale.prepare(self.root / 'original', source_dir=self.raw)
        root = manifest_path.parent.rename(self.root / 'relocated')
        raw = json.loads((root / 'manifest.json').read_bytes())
        self.assertEqual(set(raw), {'schema_version', 'splits'})
        self.assertEqual(raw['schema_version'], 1)
        self.assertEqual(set(raw['splits']), {'train', 'dev'})
        for split, count, topic, benchmark in (
            ('train', 256, 'counting_and_probability', 'math-counting-and-probability-train'),
            ('dev', 60, 'mixed', 'aime-2022-2024-dev'),
        ):
            with self.subTest(split=split):
                entry = dict(raw['splits'][split])
                path = root / f'{split}.jsonl'
                self.assertEqual(entry, {'file': path.name, 'sha256': sha256(path.read_bytes()).hexdigest(),
                                         'count': count, 'benchmark': benchmark, 'verifier': aime._VERIFIER.spec,
                                         'topics': {topic: count}})
                # The scale-only topic metadata is not part of the generic math reader's schema.
                del entry['topics']
                rows, mounted, _ = jsonl_problems(root, entry, budgets=False)
                self.assertEqual((len(rows), mounted), (count, path))
                with path.open('ab') as stream:
                    stream.write(b'\n')
                with self.assertRaisesRegex(ValueError, 'hash does not match'):
                    jsonl_problems(root, entry, budgets=False)

    def test_source_listing_fetch_and_cli_stay_inside_allowlist(self):
        listing = StringIO()
        with redirect_stdout(listing), patch.object(aime, 'urlopen') as network:
            self.assertEqual(scale.main(['--list-sources']), 0)
            network.assert_not_called()
        self.reader.assert_not_called()
        pins = json.loads(listing.getvalue())['sources']
        self.assertEqual(pins, {name: self.sources[name].provenance() for name in ('math_train', 'aime_dev')})

        payload = {pin['url']: (self.raw / pin['offline_path']).read_bytes() for pin in pins.values()}
        output = self.root / 'fetched'
        with patch.object(aime, 'urlopen', side_effect=lambda url, *, timeout: BytesIO(payload[url])) as network:
            with redirect_stdout(StringIO()):
                self.assertEqual(scale.main(['--fetch', '--output-dir', str(output), '--train-count', '8']), 0)
            self.assertEqual(network.call_args_list, [call(pins[name]['url'], timeout=30)
                                                      for name in ('math_train', 'aime_dev')])
        self.assertEqual(len(read_jsonl(output / 'train.jsonl')), 8)

    def test_verifies_pins_before_publishing_and_preserves_existing_bundles(self):
        existing = self.root / 'existing'
        manifest_path = scale.prepare(existing, source_dir=self.raw)
        original = {path.name: path.read_bytes() for path in existing.iterdir()}
        self.reader.reset_mock()
        with self.assertRaises(FileExistsError):
            scale.prepare(existing, fetch=True)
        self.reader.assert_not_called()
        self.assertEqual(original, {path.name: path.read_bytes() for path in existing.iterdir()})
        self.assertTrue(manifest_path.is_file())

        output = self.root / 'absent' / 'bundle'
        with self.assertRaisesRegex(ValueError, r'Only 300 MATH rows qualify.*--train-count 300'):
            scale.prepare(output, train_count=301, source_dir=self.raw)
        self.assertFalse(output.parent.exists())

        source = self.sources['aime_dev']
        path = self.raw / source.offline_path
        path.write_bytes(b'!' + path.read_bytes()[1:])
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            scale.prepare(output, source_dir=self.raw)
        self.assertFalse(output.parent.exists())

    def test_duplicate_historical_prompts_or_source_count_mismatch_fail_closed(self):
        output = self.root / 'absent' / 'bundle'
        self.sources['math_train'] = replace(self.sources['math_train'], count=400)
        with self.assertRaisesRegex(ValueError, 'math_train row count mismatch'):
            scale.prepare(output, source_dir=self.raw)
        self.sources['math_train'] = replace(self.sources['math_train'], count=304)
        rows = [dict(row) for row in self.history.values()]
        rows[-1]['problem'] = rows[0]['problem']
        self.store('aime_dev', rows)
        with self.assertRaisesRegex(ValueError, 'duplicate normalized prompt'):
            scale.prepare(output, source_dir=self.raw)
        self.assertFalse(output.parent.exists())

    def test_invalid_options_fail_before_reading(self):
        output = self.root / 'absent' / 'bundle'
        for options in ({}, {'fetch': True, 'source_dir': self.raw}, {'fetch': True, 'train_count': False},
                        {'fetch': True, 'train_count': 7}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                scale.prepare(output, **options)
        self.reader.assert_not_called()
        self.assertFalse(output.parent.exists())


if __name__ == '__main__':
    unittest.main()
