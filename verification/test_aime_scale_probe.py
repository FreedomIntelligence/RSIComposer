"""Regression checks for the dev-only, matched pool-scaling probe."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rsicomposer.algorithms.meta_rsi import aime_scale_probe as probe
from rsicomposer.algorithms.meta_rsi.aime_scale_receipt import verify_training_receipt


class AimeScaleProbeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def bundle(self, *, sealed=False, duplicate=False):
        sources = {}
        for role, count, topic, benchmark in (
                ('train', 128, 'counting_and_probability', 'math-counting-and-probability-train'),
                ('dev', 60, 'mixed', 'aime-2022-2024-dev')):
            def make(i):
                ident = (f'math-counting-and-probability-train-{i:04}' if role == 'train'
                         else f'aime-{2022 + i // 30}-{("i", "ii")[(i // 15) % 2]}-{1 + i % 15:02}')
                return dict(id=ident, prompt=f'{role} {i}' if not duplicate or role == 'train' or i else 'train 0', answer='3')
            raw = ''.join(json.dumps(make(i)) + '\n' for i in range(count)).encode()
            name = role + '.jsonl'
            (self.root / name).write_bytes(raw)
            sources[role] = dict(file=name, sha256=sha256(raw).hexdigest(), count=count, benchmark=benchmark,
                                 topics={topic: count}, verifier={'name': 'competition_integer', 'maximum': 999})
        if sealed:
            sources['test'] = 'no test file may be read'
        output = self.root / 'manifest.json'
        output.write_text(json.dumps({'schema_version': 1, 'splits': sources}))
        return output

    def test_bundle_and_blind_prompt(self):
        cohorts, _, _ = probe.load_bundle(self.bundle())
        self.assertEqual([len(cohorts[k]) for k in ('train', 'dev')], [128, 60])
        (p, _), = [probe.prompts(cohorts['dev'][:1])[0]['prompt']]
        self.assertIn('999', p['content'])
        self.assertEqual(set(probe.prompts(cohorts['dev'][:1])[0]), {'prompt'})
        p = cohorts['dev'][0]
        self.assertEqual(probe.grade(p, r'\boxed{003}'), 'correct')
        self.assertEqual(probe.grade(p, r'\boxed{321}'), 'incorrect')
        self.assertEqual(probe.grade(p, {'status': 'truncated', 'finish_reason': 'length', 'completion': r'\boxed{003}'}),
                         'length')

    def test_untrusted_inputs_rejected(self):
        with self.assertRaisesRegex(ValueError, 'no sealed role'):
            probe.load_bundle(self.bundle(sealed=True))
        with self.assertRaisesRegex(ValueError, 'must be distinct'):
            probe.load_bundle(self.bundle(duplicate=True))
        p = self.bundle()
        (self.root / 'dev.jsonl').write_bytes(b'integrity error')
        with self.assertRaises(ValueError):
            probe.load_bundle(p)

    def test_distinct_first_then_one_more_per_question(self):
        ids = ['a', 'b', 'a', 'c', 'b', 'a', 'd']
        rows = [dict(id=str(i), problem_id=p) for i, p in enumerate(ids)]
        result, facts = probe.select_training_rows(rows + [rows[0]], [8, 9, 7, 4, 9, 11, 14, 8], minimum=5,
                                                  maximum=12, steps=4)
        self.assertEqual([r['id'] for r in result], ['0', '1', '2', '4'])
        self.assertEqual(facts, {'duplicate_rollouts': 1, 'outside_label_length_window': 2,
                                 'eligible_distinct_problems': 2, 'eligible_rollouts': 5})
        with self.assertRaisesRegex(ValueError, 'Too few'):
            probe.select_training_rows(rows, [0] * len(rows))

    def test_full_wide_order_uses_one_per_problem_and_counts_all_labels(self):
        rows = [dict(id=str(i), problem_id=problem) for i, problem in enumerate(('a', 'b', 'a', 'c'))]
        selected, labels = probe.select_all_distinct(rows, [2, 170, 245, 81])
        self.assertEqual([row['id'] for row in selected], ['0', '1', '3'])
        self.assertEqual(labels, 253)
        with self.assertRaisesRegex(ValueError, 'positive assistant labels'):
            probe.select_all_distinct(rows, [2, 0, 3, 4])

    def test_length_bucketing_preserves_optimizer_batch_membership(self):
        rows = list(range(20))
        lengths = [1, 3, 2, 1] * 4 + [5, 9, 7, 9]
        ordered = probe.bucket_waves(rows, lengths, 16)
        self.assertEqual(set(ordered[:16]), set(rows[:16]))
        self.assertEqual(ordered[:4], [1, 5, 9, 13])
        self.assertEqual(ordered[16:], [17, 19, 18, 16])

    def test_global_schedule_receipt_verifies_tail_without_dropping_rows(self):
        path = self.root / 'training.json'
        rows = [dict(id=str(i), problem_id=str(i)) for i in range(20)]
        receipt = dict(steps=2, microsteps=5, samples=20, last_loss=0.8, token_weighted_loss=0.7, elapsed_seconds=3,
                       world_size=4, effective_batch_size=16, final_batch_size=4, examples_seen=20,
                       microsteps_unit='global_waves', loss_normalization='global_completion_tokens',
                       rank_weights_identical=True, completion_tokens_seen=113,
                       supervision_label_selection='full-causal-assistant-including-eos-v1',
                       coverage=dict(distinct_problem_ids_seen=20, distinct_problem_ids_available=20,
                                     distinct_rollout_ids_seen=20, distinct_rollout_ids_available=20, input_tokens_seen=140))
        path.write_text(json.dumps(receipt))
        self.assertEqual(verify_training_receipt(path, rows, 'large', steps=2, full_token_count=113,
                         world_size=4, global_batch_size=16)['final_batch_size'], 4)
        receipt['microsteps'] = 4
        path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, 'did not execute'):
            verify_training_receipt(path, rows, 'large', steps=2, full_token_count=113,
                                    world_size=4, global_batch_size=16)

    def test_stage_cannot_rebind_or_use_corrupt_value(self):
        self.assertEqual(probe.stage(self.root, 'sample', 'A', lambda: [1]), [1])
        self.assertEqual(probe.stage(self.root, 'sample', 'A', self.fail), [1])
        with self.assertRaisesRegex(ValueError, 'changed'):
            probe.stage(self.root, 'sample', 'B', self.fail)
        file = self.root / 'sample.json'
        value = json.loads(file.read_text())
        value['value'] = [2]
        file.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, 'changed'):
            probe.stage(self.root, 'sample', 'A', self.fail)

    def test_real_receipt_contract_and_paired_counts(self):
        path = self.root / 'training.json'
        rows = [dict(id='r1', problem_id='a'), dict(id='r2', problem_id='b')]
        summary = dict(steps=2, microsteps=2, samples=2, last_loss=0.8, token_weighted_loss=0.7, elapsed_seconds=3,
                       supervised_tokens_per_step=7, completion_tokens_seen=14,
                       supervision_label_selection='uniform-causal-assistant-including-eos-v1',
                       coverage=dict(distinct_problem_ids_seen=2, distinct_problem_ids_available=2,
                                     distinct_rollout_ids_seen=2, distinct_rollout_ids_available=2, input_tokens_seen=40))
        path.write_text(json.dumps(summary))
        self.assertEqual(verify_training_receipt(path, rows, 'checked', steps=2, labels=7)['checkpoint'], 'checked')
        summary['coverage']['distinct_problem_ids_seen'] = 1
        path.write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, 'did not execute'):
            verify_training_receipt(path, rows, 'checked', steps=2, labels=7)
        self.assertEqual(probe.paired({'correctness': [True, False, False, True], 'correct': 2},
                                      {'correctness': [False, True, True, True], 'correct': 3}),
                         {'gains': 2, 'losses': 1, 'delta_pp': 25.0})


if __name__ == '__main__':
    unittest.main()
