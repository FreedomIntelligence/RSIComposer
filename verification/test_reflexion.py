"""Reflexion presets end to end with a stand-in author generator, tasks, executor and model.

The pinned author checkout is not needed: the stand-in generator calls the model
the way the author's does, and the real Controller, Lab, Host accounting and
durable recovery run unchanged.

    PYTHONPATH=src python -m unittest verification.test_reflexion
"""
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

from rsicomposer.api import Application, GenerationResponse, Registry
from rsicomposer.application import ApplicationConfig
from rsicomposer.algorithms.reflexion import controller as controller_module, lab as lab_module
from rsicomposer.backends.serving.chat_completions import MockModelBackend


CONFIGS = Path(__file__).resolve().parents[1] / 'src/rsicomposer/algorithms/reflexion/configs'
SRC = Path(__file__).resolve().parents[1] / 'src'
# Task 0 fails its internal tests on the first attempt and passes on the retry; task 1 passes at once.
TASKS = [{'task_id': f'HumanEval/{index}', 'prompt': f'def task_{index}():\n', 'entry_point': f'task_{index}',
          'test': 'def check(candidate): pass'} for index in range(2)]
_EXIT_IN_IMPLEMENT = 83


@dataclass
class Message:
    role: str
    content: str


class Generator:
    """Calls the model like the author's PyGenerator and records what each phase received."""

    def __init__(self, log, crash_marker=None):
        self.log, self.crash_marker = log, crash_marker

    def record(self, row):
        with self.log.open('a') as stream:
            stream.write(json.dumps(row) + '\n')

    def internal_tests(self, func_sig, model, max_num_tests):
        reply = model.generate_chat(messages=[Message('user', json.dumps({'phase': 'tests', 'prompt': func_sig}))])
        return [reply][:max_num_tests]

    def func_impl(self, func_sig, model, strategy, prev_func_impl=None, feedback=None, self_reflection=None):
        self.record({'phase': 'implement', 'prompt': func_sig, 'strategy': strategy, 'previous': prev_func_impl,
                     'feedback': feedback, 'reflection': self_reflection})
        if self.crash_marker is not None and self_reflection and not self.crash_marker.exists():
            self.crash_marker.touch()
            os._exit(_EXIT_IN_IMPLEMENT)
        return model.generate_chat(messages=[Message('user', json.dumps(
            {'phase': 'implement', 'prompt': func_sig, 'retry': prev_func_impl is not None}))])

    def self_reflection(self, func, feedback, model):
        self.record({'phase': 'reflect', 'program': func, 'feedback': feedback})
        return model.generate_chat(messages=[Message('system', 'Reflect.'), Message('user', f'{func}\n{feedback}')])


class Executor:
    def execute(self, func, tests):
        return SimpleNamespace(is_passing='fixed' in func, feedback=f'failed: {func}')

    def evaluate(self, name, func, test, timeout=5):
        return 'fixed' in func


def reply(log):
    def generate(request):
        if request.role == 'decision_maker':
            # A fresh text on every call, so a repeated reflection call cannot go unnoticed.
            text = f'Reflection {uuid4().hex}: the first attempt is broken.'
        else:
            data = json.loads(request.messages[-1]['content'])
            if data['phase'] == 'tests':
                text = 'assert solution() is fixed'
            else:
                fixed = data['retry'] or data['prompt'] != TASKS[0]['prompt']
                text = data['prompt'] + ('    return "fixed"' if fixed else '    return "broken"')
        with log.open('a') as stream:
            stream.write(json.dumps({'role': request.role, 'model': request.model.model_id, 'seed': request.seed,
                                     'temperature': request.temperature, 'top_p': request.top_p,
                                     'max_output_tokens': request.max_output_tokens, 'text': text}) + '\n')
        return GenerationResponse(text, request.model, simulated=True)
    return generate


def stand_ins(root, *, crash=False):
    """Patches that replace only the author checkout, the sandbox and the model server."""
    stack = ExitStack()
    generator = Generator(root / 'generator.jsonl', root / 'crashed' if crash else None)
    for module in (controller_module, lab_module):
        stack.enter_context(patch.object(module, 'author_source', lambda source_dir: Path('/author/programming_runs')))
        stack.enter_context(patch.object(module, 'author_generator', lambda source: generator))
    stack.enter_context(patch.object(lab_module, 'load_tasks', lambda source, count: TASKS[:count]))
    stack.enter_context(patch.object(lab_module.HumanEvalLab, 'create_executor', lambda self: Executor()))
    stack.enter_context(patch.object(MockModelBackend, 'generate', side_effect=reply(root / 'requests.jsonl')))
    return stack


def launch(preset, root, *, durable=False):
    raw = json.loads((CONFIGS / preset).read_text())
    selection = raw.pop('framework')
    options = selection['method']['config']
    options['controller']['count'] = options['labs']['reflexion']['data']['count'] = len(TASKS)
    raw.update(backends={'local': {'kind': 'mock'}}, data_dir=str(root / 'run'))
    config = ApplicationConfig.from_dict(raw, base_dir=root)
    return Application(config, modules=Registry().build(selection), durable=durable)


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _crash(root):
    with stand_ins(root, crash=True), launch('reflection.json', root, durable=True) as app:
        app.run(wait_for_jobs=True)
    raise AssertionError('The run did not stop inside implement')


class ReflexionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()

    def run_preset(self, preset):
        with stand_ins(self.root), launch(preset, self.root) as app:
            self.assertEqual(app.run(wait_for_jobs=True).status, 'finished')
            self.policy = app.assembly.controller_host.active.policy
            self.lab = app.assembly.lab_execution._labs['reflexion']
            return app.controller_report()

    def events(self, kind):
        return [row['data'] for row in lines(self.root / 'run/reflexion-events.jsonl') if row['kind'] == kind]

    def operations(self):
        return [(row['request']['task'], row['request']['attempt'], row['operation'].split('.')[1])
                for row in self.events('decision') if row['operation']]

    def requests(self):
        return lines(self.root / 'requests.jsonl')

    def host_calls(self):
        return Counter(row['component'] for path in (self.root / 'run/model_accounts').glob('*/model_requests.jsonl')
                       for row in lines(path))

    def test_the_controller_reflects_and_the_lab_implements_with_that_reflection(self):
        report = self.run_preset('reflection.json')
        self.assertEqual(self.policy.required_operations(),
                         ('reflexion.tests', 'reflexion.implement', 'reflexion.execute', 'reflexion.hidden'))
        self.assertEqual({spec.name for spec in self.lab.describe()}, {'tests', 'implement', 'execute', 'hidden'})
        self.assertEqual(self.operations(), [
            (0, 1, 'tests'), (0, 1, 'implement'), (0, 1, 'execute'), (0, 2, 'implement'), (0, 2, 'execute'),
            (0, 2, 'hidden'), (1, 1, 'tests'), (1, 1, 'implement'), (1, 1, 'execute'), (1, 1, 'hidden')])
        self.assertEqual(report['task_results'], [{'task_id': 'HumanEval/0', 'attempts': 2, 'passed': True},
                                                  {'task_id': 'HumanEval/1', 'attempts': 1, 'passed': True}])

        # The Controller reflected on the failed program and its feedback with the decision_maker model ...
        requests = self.requests()
        reflection, = [row for row in requests if row['role'] == 'decision_maker']
        generator = lines(self.root / 'generator.jsonl')
        broken = TASKS[0]['prompt'] + '    return "broken"'
        self.assertEqual([row for row in generator if row['phase'] == 'reflect'],
                         [{'phase': 'reflect', 'program': broken, 'feedback': f'failed: {broken}'}])
        event, = self.events('reflection')
        self.assertEqual((event['task'], event['attempt'], event['text']), (0, 1, reflection['text']))
        self.assertEqual(event['reflection']['kind'], 'reflexion-reflection')
        # ... and the Lab's retry received exactly that text, with the program and feedback it reflected on.
        retry, = [row for row in generator if row['phase'] == 'implement' and row['strategy'] == 'reflexion']
        self.assertEqual((retry['previous'], retry['feedback'], retry['reflection']),
                         (broken, f'failed: {broken}', reflection['text']))
        retry_call, = [row for row in self.events('decision') if row['request'] and row['request']['attempt'] == 2
                       and row['operation'] == 'reflexion.implement']
        self.assertEqual(retry_call['request']['reflection'], event['reflection'])

        # Seeds follow seed + task * 100 + attempt * 5 + phase; the reflection keeps the author's decode.
        self.assertEqual([(row['role'], row['seed']) for row in requests], [
            ('actor', 22), ('actor', 23), ('decision_maker', 24), ('actor', 28), ('actor', 122), ('actor', 123)])
        self.assertEqual({(row['model'], row['top_p'], row['max_output_tokens']) for row in requests},
                         {('Qwen3.5-9B', 1, 1024)})
        self.assertEqual(reflection['temperature'], .2)

        # The Lab counts its own calls and the Controller its reflections; the Host accounts both.
        self.assertEqual((self.lab.calls.count, self.lab.calls.max_calls), (5, 192))
        self.assertEqual((self.policy.reflector.calls.count, self.policy.reflector.calls.max_calls), (1, 2))
        self.assertEqual(self.policy.state()['model_calls'], 1)
        calls = self.host_calls()
        self.assertEqual((calls['controller'], sum(calls.values())), (1, 6))

    def test_the_control_condition_retries_without_a_reflection(self):
        report = self.run_preset('control.json')
        self.assertEqual(self.operations(), [
            (0, 1, 'tests'), (0, 1, 'implement'), (0, 1, 'execute'), (0, 2, 'implement'), (0, 2, 'execute'),
            (0, 2, 'hidden'), (1, 1, 'tests'), (1, 1, 'implement'), (1, 1, 'execute'), (1, 1, 'hidden')])
        self.assertEqual(report['condition'], 'without_reflection')
        self.assertEqual(report['success_rate'], 1.)
        self.assertIsNone(self.policy.reflector)
        self.assertEqual(self.events('reflection'), [])
        generator = lines(self.root / 'generator.jsonl')
        self.assertNotIn('reflect', [row['phase'] for row in generator])
        retry, = [row for row in generator if row['phase'] == 'implement' and row['strategy'] == 'reflexion']
        self.assertEqual(retry['reflection'], '')
        # The calls both conditions share are sampled with the same seeds.
        self.assertEqual([(row['role'], row['seed']) for row in self.requests()],
                         [('actor', 22), ('actor', 23), ('actor', 28), ('actor', 122), ('actor', 123)])
        self.assertEqual(self.lab.calls.count, 5)
        self.assertEqual(self.host_calls()['controller'], 0)

    def test_a_reflection_survives_a_crash_before_its_implement_returns(self):
        child = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--crash', str(self.root)],
                               env={**os.environ, 'PYTHONPATH': str(SRC)}, capture_output=True, text=True,
                               timeout=120)
        self.assertEqual(child.returncode, _EXIT_IN_IMPLEMENT, child.stdout + child.stderr)
        reflection, = [row for row in self.requests() if row['role'] == 'decision_maker']
        with stand_ins(self.root), Application.resume(self.root / 'run') as app:
            self.assertIsNone(app.recovery.intervention)
            self.assertEqual(app.run(wait_for_jobs=True).status, 'finished')
            policy = app.assembly.controller_host.active.policy
            self.assertEqual(app.controller_report()['success_rate'], 1.)
        # The resumed Controller did not reflect again; the repeated implement received the original reflection.
        self.assertEqual([row for row in self.requests() if row['role'] == 'decision_maker'], [reflection])
        retries = [row['reflection'] for row in lines(self.root / 'generator.jsonl')
                   if row['phase'] == 'implement' and row['strategy'] == 'reflexion']
        self.assertEqual(retries, [reflection['text']] * 2)
        self.assertEqual(policy.reflector.calls.count, 1)
        self.assertEqual(len(self.events('reflection')), 1)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--crash':
        _crash(Path(sys.argv[2]))
    else:
        unittest.main()
