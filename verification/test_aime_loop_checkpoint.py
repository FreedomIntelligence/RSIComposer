"""Import an already-scored wide adapter, using a fake tokenizer and adapter bytes."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsicomposer.api import file_hash, json_bytes
from rsicomposer.algorithms.meta_rsi import aime_loop_checkpoint as owned, aime_scale_probe as probe
from rsicomposer.algorithms.meta_rsi.engine import ADAPTER_FILES, digest, read_checkpoint
from rsicomposer.labs.math.verifiers import CompetitionIntegerVerifier


class AimeLoopCheckpointTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.source = Path(temporary.name) / 'source'
        self.target = Path(temporary.name) / 'parent' / 'models'
        self.model_path = Path(temporary.name) / 'base'
        self.rows = []
        for i in range(228):
            problem, completion = f'math-counting-and-probability-train-{i:04d}', rf'proof {i} \boxed{{7}}'
            self.rows.append({'id': digest([problem, completion]), 'problem_id': problem, 'completion': completion,
                              'prompt': [{'role': 'system', 'content': 'Solve the problem. '
                                          + CompetitionIntegerVerifier(999).answer_format},
                                         {'role': 'user', 'content': f'Question {i}'}]})
        self.counts = [12_000 + i for i in range(228)]
        self.counts[-1] += 2_760_753 - sum(self.counts)
        self.options = dict(probe.OPTIONS, ordered_training_coverage=True, training_world_size=4,
                            training_global_batch_size=16)
        self.options.pop('supervised_tokens_per_step')
        self.evidence = {'manifest_sha256': 'a' * 64, 'split_sha256': {'train': 'b' * 64, 'dev': 'c' * 64},
                         'base_sha256': probe.BASE_SHA256, 'upstream_rollout_plan_sha256': 'd' * 64}
        values = {f'wide-rollout-{i:02d}': {'attempts': 64, 'rows': self.rows[i * 57:(i + 1) * 57]}
                  for i in range(4)}
        self.plan = {'profile': probe.PROFILE, 'dev_only': True, 'mode': 'wide_only', 'seed': 23,
                     'base_sha256': probe.BASE_SHA256, 'manifest_sha256': self.evidence['manifest_sha256'],
                     'split_sha256': self.evidence['split_sha256'], 'source_rollout_plan_sha256': 'd' * 64,
                     'code_sha256': 'e' * 64, 'physical_gpus': [0, 1, 2, 3], 'training_world_size': 4,
                     'training_global_batch_size': 16, 'dev_parallel_shards': 4, 'dev_count': 60,
                     'wide_unique_questions': 256, 'rollouts_per_arm': 256, 'worker_chunk': 64,
                     'options': self.options, 'per_rank_microbatch': 1, 'accumulation_waves': 4,
                     'selection': 'one full verified rollout per distinct question; no synthesis, no length masking',
                     'training_wave_order': 'stable descending assistant token length within each optimizer batch',
                     'reused_rollout_value_sha256': {name: digest(value) for name, value in values.items()}}
        self.pin_plan()
        self.evidence['receipts'] = {}
        for name, value in values.items():
            key = digest(value)
            path = self.source / 'owned' / f'{name}.json'
            self.record(path, {'key': digest(self.plan), 'value': value, 'value_sha256': key})
            self.evidence['receipts'][name] = {'file_sha256': file_hash(path), 'value_sha256': key}
        recipe = {'profile': probe.PROFILE, 'options': self.options, 'base_sha256': probe.BASE_SHA256,
                  'steps': 15, 'round': 0, 'arm': 'wide', 'plan_sha256': digest(self.plan),
                  'label_scope': 'assistant_only',
                  'training_rows_sha256': digest(probe.bucket_waves(self.rows, self.counts, 16))}
        self.checkpoint = digest(recipe)
        self.checkpoint_dir = self.source / 'models' / self.checkpoint
        adapter = self.checkpoint_dir / 'adapter'
        adapter.mkdir(parents=True)
        adapter_files = {}
        for name in ADAPTER_FILES:
            (adapter / name).write_bytes(name.encode())
            adapter_files[f'adapter/{name}'] = file_hash(adapter / name)
        self.payload = {'recipe': recipe, 'simulated': False, 'training_performed': True,
                        'steps': 15, 'samples': 228, 'adapter_files': adapter_files}
        self.record(self.checkpoint_dir / 'checkpoint.json', self.payload)
        self.evidence['checkpoint_sha256'] = digest(self.payload)
        self.training = {'steps': 15, 'microsteps': 57, 'samples': 228, 'last_loss': 0.8,
                         'token_weighted_loss': 0.7, 'elapsed_seconds': 3, 'world_size': 4,
                         'effective_batch_size': 16, 'final_batch_size': 4, 'examples_seen': 228,
                         'microsteps_unit': 'global_waves', 'loss_normalization': 'global_completion_tokens',
                         'rank_weights_identical': True, 'completion_tokens_seen': 2_760_753,
                         'supervision_label_selection': 'full-causal-assistant-including-eos-v1',
                         'coverage': {'distinct_problem_ids_seen': 228, 'distinct_problem_ids_available': 228,
                                      'distinct_rollout_ids_seen': 228, 'distinct_rollout_ids_available': 228,
                                      'input_tokens_seen': 2_800_000}}
        self.aggregate = {'plan': self.plan, 'plan_sha256': digest(self.plan),
                          'rollouts': {'wide': {'attempts': 256, 'distinct_questions': 256,
                                                'distinct_verified_questions': 228,
                                                'admitted_rollouts_before_dedup': 228,
                                                'eligible_distinct_problems': 228, 'eligible_rollouts': 228,
                                                'outcomes': {'length': 27, 'correct': 228, 'invalid_format': 1}}},
                          'historical_aime_dev': {'wide': {'count': 60, 'correct': 49, 'truncated': 10,
                                                           'invalid_format': 0, 'pass_at_1': 49 / 60}}}
        self.pin_training()
        count = patch.object(owned.LoRAEngine, 'count_supervised_tokens', return_value=self.counts)
        self.count = count.start()
        self.addCleanup(count.stop)

    @staticmethod
    def record(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(json_bytes(value))

    def pin_plan(self):
        path = self.source / 'plan.json'
        self.record(path, self.plan)
        self.evidence.update(plan_sha256=digest(self.plan), plan_file_sha256=file_hash(path))

    def pin_training(self):
        path = self.checkpoint_dir / 'training.json'
        self.record(path, self.training)
        self.aggregate['training'] = {'wide': {**self.training, 'checkpoint': self.checkpoint,
                                               'training_receipt_sha256': file_hash(path)}}
        path = self.source / 'aggregate.json'
        self.record(path, self.aggregate)
        self.evidence['aggregate_sha256'] = file_hash(path)

    def bootstrap(self, *, rows=None):
        return owned.bootstrap_checkpoint(self.source, self.target, self.model_path, probe.BASE_SHA256,
                                          self.rows if rows is None else rows, self.evidence)

    def test_copy_and_verify_same_inherited_identity(self):
        model = self.bootstrap()
        self.count.assert_called_once_with(self.model_path, self.rows)
        self.assertEqual(model, {'checkpoint': self.checkpoint, 'checkpoint_sha256': digest(self.payload)})
        restored = read_checkpoint(self.target, self.checkpoint, simulated=False)
        self.assertEqual(restored, self.payload)
        self.assertFalse((self.target / self.checkpoint / 'training.json').exists())
        args = (self.source, self.model_path, probe.BASE_SHA256, self.rows, self.evidence)
        self.assertEqual(owned.verify_bootstrap_recipe(restored, *args), model)
        forged = deepcopy(restored)
        forged['adapter_files']['adapter/adapter_model.safetensors'] = 'f' * 64
        with self.assertRaisesRegex(ValueError, 'exact already-scored'):
            owned.verify_bootstrap_recipe(forged, *args)

    def test_checks_source_order_before_bucketing_and_exact_label_total(self):
        rows = self.rows.copy()
        rows[0], rows[1] = rows[1], rows[0]
        with self.assertRaisesRegex(ValueError, 'source order'):
            self.bootstrap(rows=rows)
        self.count.assert_not_called()
        self.counts[0] += 1
        with self.assertRaisesRegex(ValueError, 'exact scored run assistant labels'):
            self.bootstrap()
        self.counts[0] -= 1
        self.counts[0], self.counts[1] = self.counts[1], self.counts[0]
        with self.assertRaisesRegex(ValueError, 'length-bucketed training recipe'):
            self.bootstrap()
        self.assertFalse(self.target.exists())

    def test_rank_sync_required_even_if_training_receipt_is_rehashed(self):
        self.training['rank_weights_identical'] = False
        self.pin_training()
        with self.assertRaisesRegex(ValueError, 'declared matched optimizer budget'):
            self.bootstrap()
        self.assertFalse(self.target.exists())

    def test_checks_hardware_and_authenticated_bytes(self):
        self.plan['physical_gpus'] = [1, 0, 2, 3]
        self.pin_plan()
        with self.assertRaisesRegex(ValueError, 'four-GPU global-batch-16 plan'):
            self.bootstrap()
        self.plan['physical_gpus'] = [0, 1, 2, 3]
        self.pin_plan()
        path = self.source / 'owned' / 'wide-rollout-00.json'
        path.write_bytes(path.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'evidence SHA-256 changed'):
            self.bootstrap()
        self.assertFalse(self.target.exists())

    def test_rejects_replacement_weights_even_with_matching_local_manifest(self):
        path = self.checkpoint_dir / 'adapter' / 'adapter_model.safetensors'
        path.write_bytes(b'other adapter bytes')
        self.payload['adapter_files']['adapter/adapter_model.safetensors'] = file_hash(path)
        self.record(self.checkpoint_dir / 'checkpoint.json', self.payload)
        with self.assertRaisesRegex(ValueError, 'pinned scored adapter'):
            self.bootstrap()
        self.count.assert_not_called()
        self.assertFalse(self.target.exists())


if __name__ == '__main__':
    unittest.main()
