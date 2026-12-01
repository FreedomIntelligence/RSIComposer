"""Verify MetaRSI wide hosting with real leases and offline worker responses."""
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsicomposer.algorithms.meta_rsi.engine import ADAPTER_FILES, TransformersEngine, fit_checkpoint
from rsicomposer.backends.training.lora import wide_ddp
from rsicomposer.component_context import LabContext
from rsicomposer.runtime.execution.budget import HostBudget
from rsicomposer.runtime.execution.resources import ResourceManager, ResourceRequest
from rsicomposer.runtime.observation import suppress_observations
from rsicomposer.runtime.observation.client import INBOX_ENV


OPTIONS = {'device': 'cuda', 'rollout_shards': 4, 'training_world_size': 4,
           'training_global_batch_size': 16, 'ordered_training_coverage': True,
           'model_kind': 'qwen3_5_moe', 'seed': 73, 'learning_rate': 2e-4}


def _config():
    return {'pools': {'train': {'gpus': [0, 1, 2, 3], 'cpus_per_node': 8},
                      **{f'lane{i}': {'gpus': [i], 'cpus_per_node': 8} for i in range(4)}},
            'placement': {'math.trainer': {'pool': 'train'},
                          **{f'math.rollout_{i}': {'pool': f'lane{i}', 'timeout': 5} for i in range(4)}}}


def _rows(count):
    return [{'id': f'row{i}', 'problem_id': f'problem{i}', 'prompt': f'p{i}', 'completion': f'a{i}'}
            for i in range(count)]


def _answer(prompt, request_index):
    if prompt == 'p4' and request_index == 1:
        return {'status': 'truncated', 'finish_reason': 'length', 'completion': prompt}
    return f'{prompt}/{request_index}'


class _Executor:
    """Stand in for subprocess execution, not admission or the hosted request format."""
    def __init__(self, root):
        self.root = root
        self.root.mkdir()
        self.calls, self.completion_order = [], []
        self.lock = Lock()
        self.barrier = None
        self.completed = tuple(Event() for _ in range(4))
        self.bad_lane = None

    def run(self, spec, lease):
        request = json.loads(Path(spec.command[-1]).read_text())
        with self.lock:
            self.calls.append((lease.role, lease.devices, tuple(spec.command), request, INBOX_ENV in spec.environment))
        if lease.released or spec.devices is not None:
            raise AssertionError('Hosted worker must use its live lease for physical device selection')
        if request['mode'] == 'generate':
            output = [[_answer(row['prompt'], i) for i in range(request['options']['count'])] for row in request['rows']]
            if self.barrier is not None:
                lane, = lease.devices
                self.barrier.wait(timeout=5)
                if lane < 3 and not self.completed[lane + 1].wait(timeout=5):
                    raise AssertionError('Expected the higher-numbered rollout to finish first')
                with self.lock:
                    self.completion_order.append(lane)
                self.completed[lane].set()
            if lease.role == self.bad_lane:
                output.pop()
        else:
            steps = wide_ddp._validate_request(request)
            target = Path(request['options']['output'])
            (target / 'adapter').mkdir()
            for name in ADAPTER_FILES:
                (target / 'adapter' / name).write_text(name)
            (target / 'training.json').write_text(json.dumps({'steps': steps, 'samples': len(request['rows'])}))
            output = {'completed': True}
        Path(request['output']).write_text(json.dumps(output))
        return 0


class WideHostTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.base = self.root / 'base'
        self.base.mkdir()

    def _host(self, config, *, lab_context=False):
        budget = HostBudget(self.root / 'budget')
        manager = ResourceManager(config, budget=budget, lock_dir=self.root / 'locks')
        self.addCleanup(manager.close)
        executor = _Executor(self.root / 'workers')
        context = LabContext.__new__(LabContext) if lab_context else SimpleNamespace()
        context.resources, context.executor = manager.component('math'), executor
        return manager, context, executor

    def _generate(self, engine, count, *, size, sample=False, adapter=None, round_number=9):
        prompts = [{'prompt': f'p{i}', 'question': 'not sent to the worker'} for i in range(size)]
        return engine.generate(prompts, count, model={'checkpoint': adapter}, harness={'instruction': 'seed'},
            round_number=round_number, sample=sample, temperature=0.7 if sample else 0.0)

    def test_hosted_rollouts_use_disjoint_leases_preserve_input_order_and_observation_scope(self):
        manager, context, executor = self._host(_config(), lab_context=True)
        with patch.object(manager, 'declare', wraps=manager.declare) as declare:
            engine = TransformersEngine(context, self.base, OPTIONS)
            # Invoke the same hook used by LabGroup for a registered Lab.
            self.assertEqual(declare.call_count, 0)
            context.resources.declare(engine.resource_roles())
            self.assertEqual(declare.call_count, 5)
        self.assertEqual(engine.resource_roles(), {'trainer': ResourceRequest(gpus=4),
            **{f'rollout_{i}': ResourceRequest(gpus=1) for i in range(4)}})
        manager.validate_roles()
        executor.barrier = Barrier(4)
        adapter = self.root / 'selected-adapter'
        with patch.dict(os.environ, {INBOX_ENV: 'unused-test-path'}), suppress_observations():
            answers = self._generate(engine, 2, size=11, sample=True, adapter=adapter)
        self.assertEqual(answers, [[_answer(f'p{i}', n) for n in range(2)] for i in range(11)])
        self.assertEqual(executor.completion_order, [3, 2, 1, 0])
        lanes = sorted(executor.calls)
        self.assertEqual([item[:2] for item in lanes], [(f'math.rollout_{i}', (i,)) for i in range(4)])
        self.assertEqual([len(item[3]['rows']) for item in lanes], [3, 3, 3, 2])
        self.assertEqual(len({item[3]['config']['seed'] for item in lanes}), 4)
        for _, _, _, request, inbox in lanes:
            self.assertFalse(inbox)
            self.assertEqual(request['round_number'], 9)
            self.assertNotIn('rollout_shards', request['config'])
            self.assertTrue(all(set(row) == {'prompt'} for row in request['rows']))
            self.assertEqual(request['options'], {'adapter': str(adapter), 'count': 2, 'sample': True, 'temperature': 0.7})
        manager.validate_snapshot()

    def test_scoring_and_synthesis_skip_empty_lanes_and_surface_worker_mismatch(self):
        manager, context, executor = self._host(_config())
        engine = TransformersEngine(context, self.base, OPTIONS)
        manager.validate_roles()
        self.assertEqual(self._generate(engine, 1, size=0), [])
        self.assertEqual(executor.calls, [])
        self.assertEqual(self._generate(engine, 1, size=1), [['p0/0']])
        self.assertEqual(self._generate(engine, 1, size=2, sample=True, round_number=10), [['p0/0'], ['p1/0']])
        self.assertEqual(self._generate(engine, 1, size=2, sample=True, round_number=11), [['p0/0'], ['p1/0']])
        self.assertEqual(sorted((call[0], call[3]['round_number']) for call in executor.calls),
                         [('math.rollout_0', 9), ('math.rollout_0', 10), ('math.rollout_0', 11),
                          ('math.rollout_1', 10), ('math.rollout_1', 11)])
        executor.bad_lane = 'math.rollout_1'
        with self.assertRaisesRegex(RuntimeError, 'incomplete generation shard') as error:
            self._generate(engine, 1, size=2)
        self.assertIn('[1, 2)', error.exception.__notes__[0])
        manager.validate_snapshot()

    def test_wide_fit_calls_original_ddp_worker_once_and_binds_learning_rate_in_recipe(self):
        manager, context, executor = self._host(_config())
        engine = TransformersEngine(context, self.base, OPTIONS)
        recipe = {'round': 3, 'steps': 2, 'options': deepcopy(OPTIONS),
                  'fit_overrides': {'learning_rate': 1e-4}}
        rows = _rows(20)
        with patch.object(manager, 'declare', wraps=manager.declare) as declare:
            overridden = fit_checkpoint(self.root / 'models', engine, recipe, rows)
            self.assertEqual(fit_checkpoint(self.root / 'models', engine, recipe, rows), overridden)
            baseline = fit_checkpoint(self.root / 'models', engine, {k: v for k, v in recipe.items()
                                      if k != 'fit_overrides'}, rows)
            self.assertNotEqual(baseline, overridden)
            declare.assert_not_called()
        self.assertEqual(engine.backend.config['learning_rate'], 2e-4)
        self.assertEqual(len(executor.calls), 2)
        for rate, (role, devices, command, request, _) in zip((1e-4, 2e-4), executor.calls, strict=True):
            self.assertEqual((role, devices), ('math.trainer', (0, 1, 2, 3)))
            self.assertEqual(command[1:-1], ('-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
                '--nproc-per-node=4', '--module', 'rsicomposer.backends.training.lora.wide_ddp'))
            self.assertEqual(request['config']['learning_rate'], rate)
            self.assertEqual(request['options']['steps'], 2)
            self.assertEqual(request['rows'], rows)
        for invalid in ({'learning_rate': True}, {'learning_rate': float('nan')}, {'device': 'cpu'}):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'only a finite, positive learning_rate'):
                engine.fit(rows, output=self.root / 'unused', round_number=3, steps=2, overrides=invalid)
        self.assertEqual(len(executor.calls), 2)
        manager.validate_snapshot()

    def test_serial_default_retains_legacy_role_and_call(self):
        manager, context, executor = self._host({})
        engine = TransformersEngine(context, self.base, {'device': 'cpu'})
        self.assertEqual(engine.resource_roles(), {'rollout': ResourceRequest(), 'trainer': ResourceRequest()})
        self.assertEqual(self._generate(engine, 2, size=3), [[_answer(f'p{i}', j) for j in range(2)] for i in range(3)])
        self.assertEqual([item[:2] for item in executor.calls], [('math.rollout', ())])
        manager.validate_snapshot()

    def test_requires_explicit_distinct_singleton_placement_for_every_lane(self):
        for invalid in (True, 2, '4'):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'rollout_shards must be'):
                TransformersEngine(None, self.base, {**OPTIONS, 'rollout_shards': invalid})
        with self.assertRaisesRegex(ValueError, 'rollout_shards must be'):
            TransformersEngine(None, self.base, {**OPTIONS, 'device': 'cpu'})
        for entry in (None, {'pool': 'lane0'}, {'pool': 'train'}, {'pool': 'lane3', 'gpus': 0}):
            cfg = _config()
            if entry is None:
                del cfg['placement']['math.rollout_3']
            else:
                cfg['placement']['math.rollout_3'] = entry
            manager = ResourceManager(cfg, lock_dir=self.root / 'locks')
            self.addCleanup(manager.close)
            context = SimpleNamespace(resources=manager.component('math'), executor=object())
            with self.subTest(entry=entry), self.assertRaisesRegex(ValueError, 'math.rollout_3 requires explicit placement'):
                TransformersEngine(context, self.base, OPTIONS)


if __name__ == '__main__':
    unittest.main()
