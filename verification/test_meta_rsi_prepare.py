"""Network-free verification of the explicitly invoked MetaRSI GSM8K preparation."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch
from urllib.parse import urlparse

from rsicomposer.algorithms.meta_rsi import prepare_gsm8k as gsm8k
from rsicomposer.labs.math.tasks import load_splits
from rsicomposer.loops.contracts.profiles import SPLIT_ROLES


EXPECTED_FILES = {'manifest.json', 'meta-manifest.json', 'LICENSE', 'provenance.json',
                  'train.jsonl', 'search.jsonl', 'validation.jsonl', 'test.jsonl',
                  'meta_search.jsonl', 'meta_validation.jsonl'}
PARENT_ROLES = {'train': 'train', 'search': 'dev', 'validation': 'dev', 'test': 'sealed'}
META_ROLES = {'train': 'train', 'meta_search': 'dev', 'meta_validation': 'dev'}


def fixture_rows(split, count):
    # Include a unicode line separator: valid JSON prompt content, not a separate JSONL record.
    return [{'question': f'{split} question\u2028{index}?', 'answer': f'Reasoning.\n#### {index:,}'}
            for index in range(count)]


def jsonl(rows):
    return ''.join(json.dumps(row) + '\n' for row in rows).encode('utf-8')


class PrepareGSM8KTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.upstream = self.root / 'upstream'
        self.train, self.test = fixture_rows('train', 45), fixture_rows('test', 10)
        self.license = b'fixture license\n'
        self.sources = dict(gsm8k._SOURCES)
        self.enterContext(patch.object(gsm8k, '_SOURCES', self.sources))
        self.store('train', jsonl(self.train), len(self.train))
        self.store('test', jsonl(self.test), len(self.test))
        self.store('license', self.license, None)

    def store(self, split, data, count):
        self.sources[split] = replace(self.sources[split], sha256=sha256(data).hexdigest(), count=count)
        path = self.upstream / self.sources[split].path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def test_default_bundle_is_relocatable_deterministic_and_disjoint(self):
        first, second = self.root / 'first', self.root / 'second'
        with patch.object(gsm8k, 'urlopen') as network:
            parent, meta = gsm8k.prepare(first, source_dir=self.upstream)
            self.assertEqual((parent, meta), (first / 'manifest.json', first / 'meta-manifest.json'))
            gsm8k.prepare(second, source_dir=self.upstream)
            network.assert_not_called()
        self.assertEqual({file.name for file in first.iterdir()}, EXPECTED_FILES)
        self.assertEqual({file.name for file in second.iterdir()}, EXPECTED_FILES)
        for name in EXPECTED_FILES:
            self.assertEqual((first / name).read_bytes(), (second / name).read_bytes(), name)
        moved = first.rename(self.root / 'elsewhere')
        self.assertEqual((moved / 'LICENSE').read_bytes(), self.license)
        provenance = json.loads((moved / 'provenance.json').read_bytes())
        self.assertEqual(provenance['revision'], gsm8k.REVISION)
        self.assertEqual(provenance['selection']['index_base'], 0)
        self.assertEqual(provenance['sources']['license']['sha256'], sha256(self.license).hexdigest())

        outputs = {}
        shared_train = []
        for name, roles in (('manifest.json', PARENT_ROLES), ('meta-manifest.json', META_ROLES)):
            with self.subTest(manifest=name):
                path = moved / name
                self.assertTrue(path.is_absolute())
                self.assertEqual(provenance['manifests'][name]['sha256'], sha256(path.read_bytes()).hexdigest())
                manifest = json.loads(path.read_bytes())
                self.assertEqual(set(manifest), {'schema_version', 'splits'})
                self.assertEqual(set(manifest['splits']), set(roles))
                shared_train.append(manifest['splits']['train'])
                mounted, bindings, _, _ = load_splits(path, {split: SPLIT_ROLES[role] for split, role in roles.items()},
                                                      role_names=roles, budgets=False)
                self.assertEqual({item.split: item.role for item in bindings}, roles)
                for split, entry in manifest['splits'].items():
                    self.assertEqual(set(entry), {'file', 'count', 'sha256', 'benchmark', 'verifier'})
                    self.assertEqual(entry['count'], 8)
                    self.assertEqual(entry['file'], f'{split}.jsonl')
                    self.assertEqual(entry['verifier'], 'marked_numeric')
                    self.assertEqual(entry['sha256'], sha256((moved / entry['file']).read_bytes()).hexdigest())
                    outputs[split] = mounted[split]

        self.assertEqual(shared_train[0], shared_train[1])
        used_ids, used_prompts, used_train_indices = set(), set(), set()
        for split, rows in outputs.items():
            selection = provenance['splits'][split]
            expected_source = 'test' if split == 'test' else 'train'
            self.assertEqual(selection['source_split'], expected_source)
            upstream = self.test if split == 'test' else self.train
            indices = selection['source_indices']
            self.assertEqual(len(indices), len(set(indices)))
            if split != 'test':
                self.assertTrue(used_train_indices.isdisjoint(indices))
                used_train_indices.update(indices)
            for row, index in zip(rows, indices, strict=True):
                self.assertEqual(row.id, f'gsm8k-{expected_source}-{index:04d}')
                self.assertEqual((row.prompt, row.answer), (upstream[index]['question'], upstream[index]['answer']))
                self.assertNotIn(row.id, used_ids)
                self.assertNotIn(row.prompt, used_prompts)
                used_ids.add(row.id)
                used_prompts.add(row.prompt)
        self.assertEqual(len(used_train_indices), 40)
        self.assertEqual(len(used_ids), 48)

    def test_cli_fetches_only_pinned_sources_with_timeout_and_obeys_counts(self):
        output = self.root / 'download'
        payload = {source.url: (self.upstream / source.path).read_bytes() for source in self.sources.values()}
        with patch.object(gsm8k, 'urlopen', side_effect=lambda url, timeout: BytesIO(payload[url])) as network:
            stdout = StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(gsm8k.main(['--output-dir', str(output), '--train-count', '2',
                                             '--dev-count', '1', '--sealed-count', '3']), 0)
        self.assertEqual(network.call_args_list, [call(source.url, timeout=30) for source in self.sources.values()])
        for url in payload:
            self.assertEqual(urlparse(url).netloc, 'raw.githubusercontent.com')
            self.assertIn('/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/', url)
        self.assertEqual(stdout.getvalue().splitlines(), [f'Parent manifest: {output / "manifest.json"}',
                                                          f'Meta-trial manifest: {output / "meta-manifest.json"}'])
        provenance = json.loads((output / 'provenance.json').read_bytes())
        self.assertEqual({split: entry['count'] for split, entry in provenance['splits'].items()},
                         {'train': 2, 'search': 1, 'validation': 1, 'meta_search': 1, 'meta_validation': 1,
                          'test': 3})

    def test_invalid_counts_and_existing_destination_fail_before_fetching(self):
        output = self.root / 'out'
        with patch.object(gsm8k, 'urlopen') as network:
            for options in ({'train_count': False}, {'dev_count': 0}, {'sealed_count': -1},
                            {'sealed_count': 11}, {'train_count': 42, 'dev_count': 1}):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    gsm8k.prepare(output, **options)
            self.assertFalse(output.exists())
            output.mkdir()
            sentinel = output / 'sentinel'
            sentinel.write_text('unchanged', encoding='utf-8')
            with self.assertRaisesRegex(FileExistsError, 'already exists'):
                gsm8k.prepare(output)
            self.assertEqual(sentinel.read_text(encoding='utf-8'), 'unchanged')
            network.assert_not_called()

    def test_offline_digest_mismatch_is_a_clear_cli_failure_without_output(self):
        output = self.root / 'nested' / 'invalid'
        path = self.upstream / self.sources['test'].path
        path.write_bytes(path.read_bytes() + b' ')
        stderr = StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
            gsm8k.main(['--output-dir', str(output), '--source-dir', str(self.upstream)])
        self.assertEqual(caught.exception.code, 1)
        self.assertIn('SHA-256 mismatch', stderr.getvalue())
        self.assertIn('test.jsonl', stderr.getvalue())
        self.assertFalse(output.parent.exists())

    def test_oversized_response_is_read_only_to_limit_and_never_published(self):
        output = self.root / 'oversized'
        cap = 16
        self.sources['train'] = replace(self.sources['train'], max_bytes=cap)
        with patch.object(gsm8k, 'urlopen') as network:
            stream = network.return_value.__enter__.return_value
            stream.read.return_value = b'x' * (cap + 1)
            with self.assertRaisesRegex(ValueError, 'exceeds its .*byte limit'):
                gsm8k.prepare(output)
            network.assert_called_once()
            stream.read.assert_called_once_with(cap + 1)
        self.assertFalse(output.exists())

    def test_rejects_bad_row_count_answers_and_cross_split_prompt_duplicates(self):
        output = self.root / 'invalid'
        train_data = jsonl(self.train)
        self.store('train', train_data, len(self.train) + 1)
        with self.assertRaisesRegex(ValueError, 'row count mismatch'):
            gsm8k.prepare(output, source_dir=self.upstream)
        self.store('train', train_data, len(self.train))
        bad_answer = [{'question': 'bad final answer', 'answer': '#### eleven'}, *self.test[1:]]
        self.store('test', jsonl(bad_answer), len(self.test))
        with self.assertRaisesRegex(ValueError, 'marked numeric answer'):
            gsm8k.prepare(output, source_dir=self.upstream)
        duplicate = dict(self.test[0], question='  ＴＲＡＩＮ question 0?  ')
        self.store('test', jsonl([duplicate, *self.test[1:]]), len(self.test))
        with self.assertRaisesRegex(ValueError, 'duplicate normalized prompt'):
            gsm8k.prepare(output, source_dir=self.upstream)
        self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
