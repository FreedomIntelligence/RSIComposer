"""Reflexion presets end to end with a stand-in author generator, tasks, executor and model.

The pinned author checkout is not needed: the stand-in generator calls the model
the way the author's does, and the real Controller, Lab, Host accounting and
durable recovery run unchanged.

    PYTHONPATH=src python -m unittest verification.test_reflexion
"""
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, dataclass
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

from rsicomposer.api import Application, ArtifactRef, ExecutionStatus, GenerationResponse, OperationCall, Registry
from rsicomposer.application import ApplicationConfig
from rsicomposer.algorithms.reflexion import controller as controller_module, lab as lab_module
from rsicomposer.backends.serving.chat_completions import MockModelBackend


CONFIGS = Path(__file__).resolve().parents[1] / 'src/rsicomposer/algorithms/reflexion/configs'
SRC = Path(__file__).resolve().parents[1] / 'src'
# Task 0 fails its internal tests on the first attempt and passes on the retry; task 1 passes at once.
# Task 0 passes its hidden tests and task 1 fails them, so the Host's score is 1 of 2.
TASKS = [{'task_id': f'HumanEval/{index}', 'prompt': f'def task_{index}():\n', 'entry_point': f'task_{index}',
          'test': 'def check(candidate): ' + ('pass' if index == 0 else 'assert False')} for index in range(2)]
HIDDEN_SCORE = {'success_rate': .5, 'correct': 1, 'examples': 2}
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
        record(self.log, row)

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


def record(path, row):
    with path.open('a') as stream:
        stream.write(json.dumps(row) + '\n')


class Executor:
    def __init__(self, trace):
        self.trace = trace

    def execute(self, func, tests):
        return SimpleNamespace(is_passing='fixed' in func, feedback=f'failed: {func}')

    def evaluate(self, name, func, test, timeout=5):
        record(self.trace, {'event': 'hidden', 'name': name})
        return 'fixed' in func and 'assert False' not in test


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
    stack.enter_context(patch.object(lab_module.HumanEvalLab, 'create_executor',
                                     lambda self: Executor(root / 'trace.jsonl')))
    decide = controller_module.ReflexionController.decide

    def traced(self, window):
        record(root / 'trace.jsonl', {'event': 'decide', 'window': repr(window)})
        return decide(self, window)
    stack.enter_context(patch.object(controller_module.ReflexionController, 'decide', traced))
    stack.enter_context(patch.object(MockModelBackend, 'generate', side_effect=reply(root / 'requests.jsonl')))
    return stack


def launch(preset, root, *, durable=False, edit=lambda options: None):
    raw = json.loads((CONFIGS / preset).read_text())
    selection = raw.pop('framework')
    options = selection['method']['config']
    options['controller']['count'] = options['labs']['reflexion']['data']['count'] = len(TASKS)
    edit(options)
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

    def run_preset(self, preset, inspect=lambda app: None):
        with stand_ins(self.root), launch(preset, self.root) as app:
            self.result = app.run(wait_for_jobs=True)
            self.assertEqual(self.result.status, 'finished')
            self.policy = app.assembly.controller_host.active.policy
            self.lab = app.assembly.lab_execution._labs['reflexion']
            self.records = app.experience.retrieve(kinds=('evaluation',))
            inspect(app)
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

    def final(self):
        final, = [event for event in self.result.events if event.get('phase') == 'host_finish']
        return final

    def test_the_host_scores_the_selected_programs_after_the_controller_finishes(self):
        def unreadable(app):
            refs = [ArtifactRef(**value) for value in self.final()['receipt']['artifacts']]
            refs += [ArtifactRef(**value) for value in json.loads(app.artifacts.read(refs[0]))['artifacts']]
            self.evidence = [json.loads(app.artifacts.read(ref)) for ref in refs]
            for ref in refs:
                with self.assertRaises(PermissionError):
                    app.assembly.evidence_view().read(ref)

        report = self.run_preset('reflection.json', unreadable)
        # The Controller selected each task's last program; the Host ran the Lab's plan once, on the sealed split.
        programs = {row['request']['task']: row['request']['program'] for row in self.events('decision')
                    if row['operation'] == 'reflexion.select'}
        self.assertEqual(self.lab.selected, programs)
        plan, = self.lab.final_evaluations()
        self.assertEqual((plan.name, plan.arguments), ('evaluate', {'split': 'hidden'}))
        final = self.final()
        self.assertEqual((final['operation']['name'], final['operation']['arguments']),
                         ('reflexion.evaluate', {'split': 'hidden'}))
        self.assertEqual(final['receipt']['data'], {'quality_metrics': HIDDEN_SCORE, 'count': 2})
        record, = self.records
        self.assertEqual(record.details['receipt']['data']['quality_metrics'], HIDDEN_SCORE)
        # Per-task verdicts are only in the Lab's evidence artifact, inside the Host-only sealed receipt,
        # and the Controller's evidence view cannot read either.
        sealed, evidence = self.evidence
        self.assertEqual(sealed['data']['quality_metrics'], HIDDEN_SCORE)
        self.assertEqual(evidence, [{'task_id': 'HumanEval/0', 'program': programs[0]['digest'], 'passed': True},
                                    {'task_id': 'HumanEval/1', 'program': programs[1]['digest'], 'passed': False}])

        # The hidden tests ran only after the Controller's last decision, and nothing it saw or kept carries them.
        trace = lines(self.root / 'trace.jsonl')
        last = max(index for index, row in enumerate(trace) if row['event'] == 'decide')
        self.assertEqual([row['name'] for row in trace[last:] if row['event'] == 'hidden'], ['task_0', 'task_1'])
        self.assertNotIn('hidden', [row['event'] for row in trace[:last]])
        windows = [row['window'] for row in trace if row['event'] == 'decide']
        self.assertIn("'passed': True", windows[-2])  # The Controller's feedback does carry the internal verdict.
        seen = repr((windows, report, self.policy.state(), lines(self.root / 'run/reflexion-events.jsonl')))
        for marker in ('success_rate', "'correct'", 'reflexion-evaluation', 'Reflexion hidden tests'):
            self.assertNotIn(marker, seen)
        self.assertEqual(self.events('evaluation'), [])
        self.assertEqual([row['task'] for row in self.events('selection')], [0, 1])

    def test_the_host_refuses_the_sealed_split_and_the_lab_checks_selections(self):
        with stand_ins(self.root), launch('reflection.json', self.root) as app:
            group, lab = app.assembly.lab_execution, app.assembly.lab_execution._labs['reflexion']
            self.assertEqual(lab.final_evaluations(), ())
            refused = group.execute(OperationCall('reflexion.evaluate', {'split': 'hidden'}))
            self.assertEqual(refused.status, ExecutionStatus.FAILED)
            self.assertIn('sealed split', refused.error)

            def call(name, **arguments):
                return group.execute(OperationCall('reflexion.' + name, {'request_id': name, **arguments}))
            # The Lab refuses a call that does not name the split it reads, and checks each selection.
            for name, arguments, message in (
                    ('evaluate', {}, 'reads split hidden'), ('evaluate', {'split': 'prompts'}, 'reads split hidden'),
                    ('tests', {'task': 0, 'attempt': 1}, 'reads split prompts'),
                    ('select', {'task': 0, 'split': 'prompts'}, 'reads split None')):
                with self.subTest(name=name, arguments=arguments), self.assertRaisesRegex(ValueError, message):
                    call(name, **arguments)
            program = call('implement', task=0, attempt=1, split='prompts').data['program']
            with self.assertRaisesRegex(ValueError, 'not written for this task'):
                call('select', task=1, program=program)
            self.assertEqual(call('select', task=0, program=program).status, ExecutionStatus.COMPLETED)
            other = call('implement', task=0, attempt=2, split='prompts', program=program,
                         feedback=asdict(lab.put('failed', 'feedback')), reflection=None).data['program']
            with self.assertRaisesRegex(ValueError, 'already has a selected program'):
                call('select', task=0, program=other)
            self.assertEqual(lab.selected, {0: program})
            plan, = lab.final_evaluations()
            self.assertEqual((plan.name, plan.arguments), ('evaluate', {'split': 'hidden'}))
            # The Lab's own evaluation of the plan: one program selected, which fails its hidden tests.
            result = lab.execute(plan)
            self.assertEqual(result.data['quality_metrics'], {'success_rate': 0., 'correct': 0, 'examples': 1})
            rows = json.loads(app.artifacts.read(result.artifacts[0]))
            self.assertEqual(rows, [{'task_id': 'HumanEval/0', 'program': program['digest'], 'passed': False}])
        self.assertEqual([row for row in lines(self.root / 'trace.jsonl') if row['event'] == 'hidden'],
                         [{'event': 'hidden', 'name': 'task_0'}])

    def test_validators_reject_unknown_and_invalid_options(self):
        edits = {'Unknown option `retries`': lambda options: options['controller'].update(retries=1),
                 'Unknown option `source`': lambda options: options['labs']['reflexion']['data'].update(source='x'),
                 'max_iters': lambda options: options['controller'].update(max_iters=0),
                 'max_internal_tests': lambda options: options['labs']['reflexion']['parameters'].update(
                     max_internal_tests='6'),
                 'condition': lambda options: options['controller'].update(condition='other')}
        for message, edit in edits.items():
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                launch('reflection.json', self.root, edit=edit)

    def test_the_controller_reflects_and_the_lab_implements_with_that_reflection(self):
        report = self.run_preset('reflection.json')
        self.assertEqual(self.policy.required_operations(),
                         ('reflexion.tests', 'reflexion.implement', 'reflexion.execute', 'reflexion.select'))
        self.assertEqual({spec.name for spec in self.lab.describe()},
                         {'tests', 'implement', 'execute', 'select', 'evaluate'})
        self.assertEqual(self.operations(), [
            (0, 1, 'tests'), (0, 1, 'implement'), (0, 1, 'execute'), (0, 2, 'implement'), (0, 2, 'execute'),
            (0, 2, 'select'), (1, 1, 'tests'), (1, 1, 'implement'), (1, 1, 'execute'), (1, 1, 'select')])
        self.assertEqual(report['task_results'], [{'task': 0, 'attempts': 2, 'internal_passed': True},
                                                  {'task': 1, 'attempts': 1, 'internal_passed': True}])
        self.assertEqual(report['model_calls'], 1)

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
            (0, 2, 'select'), (1, 1, 'tests'), (1, 1, 'implement'), (1, 1, 'execute'), (1, 1, 'select')])
        self.assertEqual((report['condition'], report['tasks'], report['internal_passed']),
                         ('without_reflection', 2, 2))
        self.assertEqual(self.final()['receipt']['data']['quality_metrics'], HIDDEN_SCORE)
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
            run = app.run(wait_for_jobs=True)
            self.assertEqual(run.status, 'finished')
            policy = app.assembly.controller_host.active.policy
            self.assertEqual(app.controller_report()['internal_passed'], 2)
        final, = [event for event in run.events if event.get('phase') == 'host_finish']
        self.assertEqual(final['receipt']['data']['quality_metrics'], HIDDEN_SCORE)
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
