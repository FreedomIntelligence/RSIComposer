"""Verify the MetaRSI Transformers engine with real leases and offline worker responses."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from rsicomposer.algorithms.meta_rsi.engine import ADAPTER_FILES, TransformersEngine, fit_checkpoint
from rsicomposer.runtime.execution.budget import HostBudget
from rsicomposer.runtime.execution.resources import ResourceManager, ResourceRequest
from rsicomposer.runtime.observation.client import INBOX_ENV


OPTIONS = {'device': 'cpu', 'seed': 73, 'learning_rate': 2e-4}


def _answer(prompt, request_index):
    return f'{prompt}/{request_index}'


class _Executor:
    """Stand in for subprocess execution, not admission or the hosted request format."""
    def __init__(self, root):
        self.root = root
        self.root.mkdir()
        self.calls = []

    def run(self, spec, lease):
        request = json.loads(Path(spec.command[-1]).read_text())
        self.calls.append((lease.role, lease.devices, tuple(spec.command), request, INBOX_ENV in spec.environment))
        if lease.released or spec.devices is not None:
            raise AssertionError('Hosted worker must use its live lease for physical device selection')
        if request['mode'] == 'generate':
            output = [[_answer(row['prompt'], i) for i in range(request['options']['count'])] for row in request['rows']]
        else:
            target = Path(request['options']['output'])
            (target / 'adapter').mkdir()
            for name in ADAPTER_FILES:
                (target / 'adapter' / name).write_text(name)
            (target / 'training.json').write_text(json.dumps({'steps': request['options']['steps'],
                                                              'samples': len(request['rows'])}))
            output = {'completed': True}
        Path(request['output']).write_text(json.dumps(output))
        return 0


class HostedEngineTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.base = self.root / 'base'
        self.base.mkdir()

    def _host(self, config):
        budget = HostBudget(self.root / 'budget')
        manager = ResourceManager(config, budget=budget, lock_dir=self.root / 'locks')
        self.addCleanup(manager.close)
        executor = _Executor(self.root / 'workers')
        context = SimpleNamespace(resources=manager.component('math'), executor=executor)
        return manager, context, executor

    def _generate(self, engine, count, *, size, sample=False, adapter=None, round_number=9):
        prompts = [{'prompt': f'p{i}', 'question': 'not sent to the worker'} for i in range(size)]
        return engine.generate(prompts, count, model={'checkpoint': adapter}, harness={'instruction': 'seed'},
            round_number=round_number, sample=sample, temperature=0.7 if sample else 0.0)

    def test_generation_uses_the_rollout_lease_and_sends_only_prompts(self):
        manager, context, executor = self._host({})
        engine = TransformersEngine(context, self.base, {'device': 'cpu'})
        self.assertEqual(engine.resource_roles(), {'rollout': ResourceRequest(), 'trainer': ResourceRequest()})
        adapter = self.root / 'selected-adapter'
        self.assertEqual(self._generate(engine, 2, size=3, sample=True, adapter=adapter),
                         [[_answer(f'p{i}', j) for j in range(2)] for i in range(3)])
        [(role, devices, _, request, _)] = executor.calls
        self.assertEqual((role, devices), ('math.rollout', ()))
        self.assertEqual(request['round_number'], 9)
        self.assertTrue(all(set(row) == {'prompt'} for row in request['rows']))
        self.assertEqual(request['options'], {'adapter': str(adapter), 'count': 2, 'sample': True, 'temperature': 0.7})
        manager.validate_snapshot()

    def test_fit_binds_the_learning_rate_override_in_the_recipe(self):
        manager, context, executor = self._host({})
        engine = TransformersEngine(context, self.base, OPTIONS)
        recipe = {'round': 3, 'steps': 2, 'options': dict(OPTIONS), 'fit_overrides': {'learning_rate': 1e-4}}
        rows = [{'prompt': f'p{i}', 'completion': f'a{i}'} for i in range(5)]
        overridden = fit_checkpoint(self.root / 'models', engine, recipe, rows)
        self.assertEqual(fit_checkpoint(self.root / 'models', engine, recipe, rows), overridden)
        baseline = fit_checkpoint(self.root / 'models', engine, {k: v for k, v in recipe.items()
                                  if k != 'fit_overrides'}, rows)
        self.assertNotEqual(baseline, overridden)
        self.assertEqual(engine.backend.config['learning_rate'], 2e-4)
        self.assertEqual(len(executor.calls), 2)
        for rate, (role, devices, command, request, _) in zip((1e-4, 2e-4), executor.calls, strict=True):
            self.assertEqual((role, devices), ('math.trainer', ()))
            self.assertEqual(command[1:-1], ('-m', 'rsicomposer.backends.training.lora.hosted'))
            self.assertEqual(request['config']['learning_rate'], rate)
            self.assertEqual((request['round_number'], request['options']['steps']), (3, 2))
            self.assertEqual(request['rows'], rows)
        for invalid in ({'learning_rate': True}, {'learning_rate': float('nan')}, {'device': 'cpu'}):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'only a finite, positive learning_rate'):
                engine.fit(rows, output=self.root / 'unused', round_number=3, steps=2, overrides=invalid)
        self.assertEqual(len(executor.calls), 2)
        manager.validate_snapshot()


if __name__ == '__main__':
    unittest.main()
