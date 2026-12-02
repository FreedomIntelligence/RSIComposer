"""Synthetic, offline tests for wide-loop bundle conversion."""
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsicomposer.algorithms.meta_rsi import aime_scale_probe as probe, prepare_aime_scale as scale
from rsicomposer.algorithms.meta_rsi import prepare_aime_wide_loop as wide
from rsicomposer.algorithms.meta_rsi.engine import digest
from rsicomposer.algorithms.meta_rsi.lab import validate_trial_cohorts
from rsicomposer.labs.math.tasks import load_splits
from rsicomposer.loops.contracts.profiles import SPLIT_ROLES


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


class PrepareAimeWideLoopTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.root / 'scale'
        self.source.mkdir()
        self.manifest = self.source / scale.MANIFEST
        self.run = self.root / 'run-wide-bsz16'
        self.owned = self.run / 'owned'
        self.owned.mkdir(parents=True)
        self.train = sorted([
            {'id': f'math-counting-and-probability-train-{i:04d}', 'prompt': f'Synthetic MATH original {i}.',
             'answer': f'{i:03d}', 'competition': None, 'source': 'math_train', 'source_id': i}
            for i in range(256)
        ], key=lambda row: digest(row['id']))
        self.dev = []
        for index, count in enumerate((15, 12, 11, 9, 8, 5)):
            year, exam = 2022 + index // 2, ('I', 'II')[index % 2]
            exam_id = f'aime-{year}-{exam.lower()}'
            for number in range(1, count + 1):
                self.dev.append({'id': f'{exam_id}-{number:02d}', 'prompt': f'Synthetic exam {exam_id} #{number}.',
                                 'answer': f'{number:03d}', 'competition': exam_id, 'source': 'aime_dev',
                                 'source_id': len(self.dev), 'problem_number': number,
                                 'source_url': f'https://artofproblemsolving.com/wiki/index.php/'
                                               f'{year}_AIME_{exam}_Problems/Problem_{number}'})
        scale._write_bundle(self.source, self.train, self.dev)
        cohorts, manifest_sha, split_shas = probe.load_bundle(self.manifest)
        self.plan = {'profile': probe.PROFILE, 'dev_only': True, 'mode': 'wide_only', 'manifest_sha256': manifest_sha,
                     'split_sha256': split_shas, 'base_sha256': probe.BASE_SHA256, 'wide_unique_questions': 256,
                     'rollouts_per_arm': 256, 'worker_chunk': 64, 'dev_count': 60, 'training_world_size': 4,
                     'training_global_batch_size': 16, 'source_rollout_plan_sha256': 'e' * 64}
        self.values = {}
        for i, name in enumerate(wide.RECEIPTS):
            group = cohorts['train'][i * 64:(i + 1) * 64]
            rows = []
            for position, (problem, prompt) in enumerate(zip(group, probe.prompts(group), strict=True)):
                if position in (0, 4, 6, 30, 42, 55, 63):
                    continue
                completion = fr'Fixture reasoning. \boxed{{{problem.answer}}}'
                rows.append({'problem_id': problem.id, 'id': digest([problem.id, completion]),
                             'prompt': prompt['prompt'], 'completion': completion})
            self.values[name] = {'rows': rows, 'attempts': 64,
                                 'stats': {'correct': 58, 'storage_reject': 1, 'incorrect': 4, 'length': 2}}
        self.freeze()

    def freeze(self):
        self.plan['reused_rollout_value_sha256'] = {name: digest(value) for name, value in self.values.items()}
        key = digest(self.plan)
        (self.run / 'plan.json').write_text(json.dumps(self.plan), encoding='utf-8')
        for name, value in self.values.items():
            (self.owned / f'{name}.json').write_text(json.dumps({'key': key, 'value': value, 'value_sha256': digest(value)}),
                                                    encoding='utf-8')

    def prepare(self, name='output', **kwargs):
        return wide.prepare(self.root / name, manifest=self.manifest, rollouts_from=self.run, **kwargs)

    def test_ordinary_manifests_keep_exact_train_and_stratify_disjoint_dev(self):
        parent, meta, _ = self.prepare()
        self.assertEqual((parent.name, meta.name), ('manifest.json', 'meta-manifest.json'))
        self.assertEqual((parent.parent / 'train.jsonl').read_bytes(), (self.source / 'train.jsonl').read_bytes())
        p_roles = {'train': 'train', 'search': 'search', 'validation': 'validation'}
        m_roles = {**p_roles, 'search': 'meta_search', 'validation': 'meta_validation'}
        validate_trial_cohorts({'manifest': str(parent), 'split_roles': p_roles},
                               {'manifest': str(meta), 'split_roles': m_roles})
        train_entries = [json.loads(path.read_bytes())['splits']['train'] for path in (parent, meta)]
        self.assertEqual(train_entries[0], train_entries[1])
        files = []
        for path, role_map, expected in ((parent, p_roles, (256, 22, 23)), (meta, m_roles, (256, 7, 8))):
            roles = {name: SPLIT_ROLES['train' if role == 'train' else 'dev'] for role, name in role_map.items()}
            rows, _, _, _ = load_splits(path, roles, budgets=False)
            self.assertEqual(set(rows), set(role_map.values()))
            self.assertEqual([len(rows[name]) for name in role_map.values()], list(expected))
            files.extend(path.parent / f'{role_map[role]}.jsonl' for role in ('search', 'validation'))
        dev = [row for path in files for row in jsonl(path)]
        self.assertCountEqual(dev, self.dev)
        meta_exam_counts = Counter(row['competition'] for path in files[2:] for row in jsonl(path))
        self.assertEqual([meta_exam_counts[exam] for exam in sorted(meta_exam_counts)], [4, 3, 3, 2, 2, 1])
        p2, _, _ = self.prepare('second')
        self.assertEqual({p.name: p.read_bytes() for p in parent.parent.iterdir()},
                         {p.name: p.read_bytes() for p in p2.parent.iterdir()})

    def test_bootstrap_contains_all_verified_rows_and_exact_source_pins(self):
        reads = {self.manifest, self.source / 'train.jsonl', self.source / 'dev.jsonl', self.run / 'plan.json',
                 *(self.owned / f'{name}.json' for name in wide.RECEIPTS)}
        real_read = Path.read_bytes

        def audited_read(path):
            self.assertIn(path, reads)
            reads.remove(path)
            return real_read(path)

        with patch.object(Path, 'read_bytes', audited_read):
            _, _, path = self.prepare(source_plan_sha256=digest(self.plan))
        self.assertEqual(reads, set())
        raw = json.loads(path.read_bytes())
        self.assertEqual(raw['schema_version'], 1)
        expected_rows = [{'id': row['problem_id'], 'prompt': row['prompt'][1]['content'], 'completion': row['completion']}
                         for value in self.values.values() for row in value['rows']]
        self.assertEqual(raw['rows'], expected_rows)
        self.assertEqual(len(expected_rows), 228)
        accepted = {row['id'] for row in expected_rows}
        self.assertEqual(raw['failed_problem_ids'], [row['id'] for row in self.train if row['id'] not in accepted])
        self.assertEqual(len(raw['failed_problem_ids']), 28)
        self.assertEqual(raw['source'], {
            'manifest_sha256': file_sha(self.manifest), 'split_sha256': self.plan['split_sha256'],
            'plan_sha256': digest(self.plan), 'plan_file_sha256': file_sha(self.run / 'plan.json'),
            'base_sha256': probe.BASE_SHA256, 'upstream_rollout_plan_sha256': self.plan['source_rollout_plan_sha256'],
            'receipts': {name: {'file_sha256': file_sha(self.owned / f'{name}.json'), 'value_sha256': digest(value)}
                         for name, value in self.values.items()},
        })

    def test_manifest_failures_never_follow_other_splits_or_symlinks(self):
        source = json.loads(self.manifest.read_bytes())
        source['splits']['test'] = {'file': 'do-not-open.jsonl'}
        self.manifest.write_text(json.dumps(source), encoding='utf-8')
        read_bytes = Path.read_bytes

        def only_manifest(path):
            self.assertEqual(path, self.manifest)
            return read_bytes(path)

        with patch.object(Path, 'read_bytes', only_manifest), self.assertRaisesRegex(ValueError, 'no sealed role'):
            self.prepare()
        self.assertFalse((self.root / 'output').exists())
        scale._write_bundle(self.source, self.train, self.dev)
        self.manifest.rename(self.source / 'target.json')
        self.manifest.symlink_to(self.source / 'target.json')
        with patch.object(Path, 'read_bytes', side_effect=AssertionError('Followed symlink')):
            with self.assertRaisesRegex(ValueError, 'without symlinks'):
                self.prepare()

    def test_source_hash_and_normalized_overlap_are_rejected(self):
        (self.source / 'dev.jsonl').write_bytes(b'not the source')
        with self.assertRaisesRegex(ValueError, 'SHA-256 must match'):
            self.prepare()
        self.dev[0]['prompt'] = ' Ｓｙｎｔｈｅｔｉｃ $MATH$ original 0. '
        scale._write_bundle(self.source, self.train, self.dev)
        with self.assertRaisesRegex(ValueError, 'normalized prompts must be distinct'):
            self.prepare()
        self.assertFalse((self.root / 'output').exists())

    def test_receipt_disagrees_with_pinned_value_or_plan(self):
        name = wide.RECEIPTS[0]
        receipt = self.owned / f'{name}.json'
        value = json.loads(receipt.read_bytes())
        value['value']['rows'][0]['completion'] += 'changed'
        value['value_sha256'] = digest(value['value'])
        receipt.write_text(json.dumps(value), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'receipt does not match its frozen identity'):
            self.prepare()
        with self.assertRaisesRegex(ValueError, 'canonical SHA-256 pin'):
            self.prepare(source_plan_sha256='0' * 64)
        self.plan['manifest_sha256'] = '0' * 64
        self.freeze()
        with self.assertRaisesRegex(ValueError, 'bound to this prepared bundle'):
            self.prepare()
        self.assertFalse((self.root / 'output').exists())

    def test_incorrect_or_misassigned_trajectories_fail_even_if_rehashed(self):
        first, second, *_ = self.values.values()
        row = first['rows'][0]
        original = row.copy()
        row['completion'] = r'Bad reasoning. \boxed{999}'
        row['id'] = digest([row['problem_id'], row['completion']])
        self.freeze()
        with self.assertRaisesRegex(ValueError, 'answer verification'):
            self.prepare()
        row.update(original)
        row['prompt'] = [{**message, 'content': 'Different prompt'} for message in original['prompt']]
        self.freeze()
        with self.assertRaisesRegex(ValueError, 'prompt or answer verification'):
            self.prepare()
        row.update(second['rows'][0])
        self.freeze()
        with self.assertRaisesRegex(ValueError, 'original in its receipt chunk'):
            self.prepare()
        row.update(original)
        first['rows'][1].update(original)
        self.freeze()
        with self.assertRaisesRegex(ValueError, 'failed order'):
            self.prepare()
        self.assertFalse((self.root / 'output').exists())

    def test_inconsistent_accounting_and_missing_valid_trajectory_fail(self):
        first, *_ = self.values.values()
        first['stats']['correct'] -= 1
        self.freeze()
        with self.assertRaisesRegex(ValueError, 'rollout accounting'):
            self.prepare()
        first['stats']['incorrect'] += 1
        first['rows'].pop()
        self.freeze()
        with self.assertRaisesRegex(ValueError, 'Expected 228 distinct verified wide trajectories, got 227'):
            self.prepare()
        self.assertFalse((self.root / 'output').exists())

    def test_cli_prints_pin_and_does_not_overwrite(self):
        data, stdout = self.root / 'output', StringIO()
        args = ['--manifest', str(self.manifest), '--rollouts-from', str(self.run), '--output-dir', str(data),
                '--source-plan-sha256', digest(self.plan)]
        with redirect_stdout(stdout):
            self.assertEqual(wide.main(args), 0)
        self.assertIn(f'SHA-256: {file_sha(data / wide.BOOTSTRAP)}', stdout.getvalue())
        before = {p.name: p.read_bytes() for p in data.iterdir()}
        with patch.object(Path, 'read_bytes', side_effect=AssertionError('Read before checking output')):
            with self.assertRaisesRegex(FileExistsError, 'already exists'):
                self.prepare()
        self.assertEqual({p.name: p.read_bytes() for p in data.iterdir()}, before)


if __name__ == '__main__':
    unittest.main()
