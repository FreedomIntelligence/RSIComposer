"""Sealed monitor evaluations: the Host measures each new incumbent on the sealed split for the run monitor only.

    PYTHONPATH=src python -m unittest verification.test_sealed_monitor
"""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsicomposer.algorithms.drsi.search import PromptSearchController
from rsicomposer.api import GenerationResponse
from rsicomposer.backends.serving.chat_completions import MockModelBackend
from rsicomposer.cli import main


PROBLEMS = {'dev': [('What is 3 plus 4?', 7), ('What is 6 minus 2?', 4), ('What is twice 6?', 12)],
            'test': [('What is 21 divided by 3?', 7), ('What is 9 plus 1?', 10)]}
TEST_QUESTIONS = [question for question, _ in PROBLEMS['test']]
FORMAT = r'Put the final integer from 0 through 999 in one terminal \boxed{...}.'
# The proposer's instructions in the order it writes them: two per round, control first.
# Round 1 keeps the starting solver, round 2 applies X, round 3 keeps X, round 4 applies Y.
PROPOSALS = ['P1', 'P2', 'X', 'P3', 'P4', 'P5', 'P6', 'Y']
# How many dev and test problems (the first ones of each split) each instruction answers correctly.
SOLVES = {'': (1, 0), 'X': (2, 1), 'Y': (3, 2)}


def write_manifest(directory):
    splits = {}
    for split, problems in PROBLEMS.items():
        data = ''.join(json.dumps({'id': f'{split}-{i}', 'prompt': prompt, 'answer': answer}) + '\n'
                       for i, (prompt, answer) in enumerate(problems)).encode()
        (directory / f'{split}.jsonl').write_bytes(data)
        splits[split] = {'file': f'{split}.jsonl', 'count': len(problems), 'sha256': sha256(data).hexdigest(),
                         'verifier': {'name': 'competition_integer', 'maximum': 999}}
    path = directory / 'manifest.json'
    path.write_text(json.dumps({'schema_version': 1, 'splits': splits}))
    return path


class Killed(BaseException):
    """The process dies: nothing after it runs, not even the interrupted step's own checkpoint."""


class Scenario:
    """The mock models and what the Controller was given, across the invocations of one run."""
    def __init__(self, root):
        self.root, self.requests, self.windows, self.proposals = root, [], [], iter(PROPOSALS)
        self.kill_at = None  # An actor request (instruction, question) that kills the process once.

    def reply(self, request):
        if request.role != 'actor':
            self.requests.append(('proposer', request.prompt))
            return GenerationResponse(json.dumps({'instruction': next(self.proposals)}), request.model, simulated=True)
        instruction = request.system.removesuffix(FORMAT).strip()
        split, index = next((split, i) for split, problems in PROBLEMS.items()
                            for i, (question, _) in enumerate(problems) if question in request.prompt)
        self.requests.append(('actor', instruction, request.prompt))
        if (instruction, request.prompt) == self.kill_at:
            self.kill_at = None
            raise Killed
        solved = SOLVES.get(instruction, (0, 0))[split == 'test']
        answer = PROBLEMS[split][index][1] + (index >= solved)
        return GenerationResponse(rf'\boxed{{{answer}}}', request.model, simulated=True)

    def cli(self, *argv):
        original = PromptSearchController.decide
        windows = self.windows

        def decide(controller, window):
            windows.append(repr(window))
            return original(controller, window)

        with (patch.object(sys, 'argv', ['rsicomposer', *argv]), redirect_stdout(StringIO()) as output,
              patch.object(MockModelBackend, 'generate', side_effect=self.reply),
              patch.object(PromptSearchController, 'decide', decide)):
            main()
        return json.loads(output.getvalue())

    def launch(self, *options, monitor_sealed=None, rounds=4):
        model = {'backend_id': 'fixture', 'model_id': 'fixture-model', 'revision': 'v1'}
        config = {
            'objective': 'Search question-answering instructions', 'data_dir': str(self.root / 'run'),
            'backends': {'fixture': {'kind': 'mock'}}, 'roles': {'actor': model, 'decision_maker': model},
            'framework': {'method': {'name': 'drsi', 'config': {
                'controller': {'mode': 'prompt_search', 'rounds': rounds, 'unlock': 'fixed', 'initial_instruction': '',
                               'task_description': 'Answer arithmetic questions with an integer.'},
                'labs': {'math': {'manifest': str(write_manifest(self.root)),
                                  'split_roles': {'dev': 'dev', 'test': 'sealed'}}}}}}}
        if monitor_sealed is not None:
            config['monitor_sealed'] = monitor_sealed
        (self.root / 'launch.json').write_text(json.dumps(config), encoding='utf-8')
        return self.cli('run', '--config', str(self.root / 'launch.json'), *options)

    def development_requests(self):
        """Every proposer request, in full, and every actor request outside the test split."""
        return [row for row in self.requests if row[0] == 'proposer' or row[2] not in TEST_QUESTIONS]

    def test_requests(self):
        return [(row[1], row[2]) for row in self.requests if row[0] == 'actor' and row[2] in TEST_QUESTIONS]

    def experience(self):
        with sqlite3.connect(self.root / 'run' / 'experience.sqlite3') as db:
            tables = [name for name, in db.execute("select name from sqlite_master where type = 'table'")]
            return json.dumps([list(row) for table in tables for row in db.execute(f'select * from "{table}"')],
                              default=str)


def monitor_events(result):
    return [event for event in result['events'] if event.get('phase') == 'host_monitor']


def without_call_ids(value):
    if isinstance(value, dict):
        return {key: without_call_ids(item) for key, item in value.items() if not key.endswith('call_id')}
    if isinstance(value, list):
        return [without_call_ids(item) for item in value]
    return value


class SealedMonitorTest(unittest.TestCase):
    def scenario(self):
        return Scenario(Path(self.enterContext(TemporaryDirectory())))

    def test_each_new_incumbent_is_measured_once_for_the_monitor_and_never_reaches_the_controller(self):
        off, on = self.scenario(), self.scenario()
        plain, monitored = off.launch('--no-monitor'), on.launch(monitor_sealed=True)
        report = monitored['controller_report']
        self.assertEqual([row['winner'] for row in report['rounds']], ['incumbent', 'control', 'incumbent', 'challenger'])
        seed, x, y = (report['baseline']['candidate_id'], report['rounds'][1]['control']['candidate_id'],
                      report['rounds'][3]['challenger']['candidate_id'])

        # One sealed measurement per incumbent, the starting solver included; keeping X again measures nothing.
        events = monitor_events(monitored)
        self.assertEqual([event['version_id'] for event in events], [seed, x, y])
        for event, correct in zip(events, (0, 1, 2)):
            arguments, data = event['operation']['arguments'], event['receipt']['data']
            self.assertEqual((event['operation']['name'], arguments['split'], arguments['candidate_id'],
                              arguments['label']), ('math.evaluate', 'test', event['version_id'], 'monitor'))
            self.assertTrue(event['operation']['call_id'].startswith('host-monitor-'))
            self.assertEqual((event['receipt']['status'], data['count'], data['quality_metrics']['correct']),
                             ('completed', 2, correct))
            self.assertNotIn('scores', data)
        self.assertEqual(on.test_requests(), [(instruction, question) for instruction in ('', 'X', 'Y', 'Y')
                                              for question in TEST_QUESTIONS])
        self.assertEqual(off.test_requests(), [('Y', question) for question in TEST_QUESTIONS])

        # The final Host evaluation is unchanged, and so is everything the Controller did.
        (final_on,), (final_off,) = ([e for e in result['events'] if e.get('phase') == 'host_finish']
                                     for result in (monitored, plain))
        self.assertEqual(final_on['operation']['arguments'], final_off['operation']['arguments'])
        self.assertEqual(final_on['receipt']['data']['quality_metrics'], final_off['receipt']['data']['quality_metrics'])
        self.assertEqual(without_call_ids(report), without_call_ids(plain['controller_report']))
        self.assertEqual(on.development_requests(), off.development_requests())

        # Nothing of a monitor measurement reaches the Controller or its evidence.
        secrets = [event['operation']['call_id'] for event in events] + [
            ref['artifact_id'] for event in events for ref in event['receipt']['artifacts']]
        received = json.dumps(report) + ''.join(on.windows) + ''.join(row[1] for row in on.requests
                                                                     if row[0] == 'proposer')
        for text in (*secrets, *TEST_QUESTIONS, 'host_monitor', 'host-monitor'):
            self.assertNotIn(text, received)
        experience = on.experience()
        for text in (*secrets, 'host_monitor'):
            self.assertNotIn(text, experience)

        # The monitor publishes each measurement as a test-split evaluation of its version.
        rows = [json.loads(line) for line in (on.root / 'run' / 'monitor-events.jsonl').read_text().splitlines()]
        evaluated = [row for row in rows if row['kind'] == 'host.evaluated' and row['fields'].get('split') == 'test']
        self.assertEqual([(row['subject'], row['call_id'], row['fields'].get('monitor')) for row in evaluated],
                         [(event['version_id'], event['operation']['call_id'], True) for event in events]
                         + [(final_on['operation']['call_id'], final_on['operation']['call_id'], None)])
        self.assertEqual([row['fields']['metrics']['correct'] for row in evaluated], [0, 1, 2, 2])
        snapshot = json.loads((on.root / 'run' / 'monitor.json').read_text())
        self.assertEqual([(row['version_id'], row['split']) for row in snapshot['evaluations'] if row.get('monitor')],
                         [(seed, 'test'), (x, 'test'), (y, 'test')])
        phases = {row['call_id']: row.get('phase') for row in snapshot['decisions'] if row.get('call_id')}
        self.assertEqual([phases[event['operation']['call_id']] for event in events], ['host_monitor'] * 3)

    def test_off_by_default_the_run_sends_the_same_model_requests(self):
        default, off = self.scenario(), self.scenario()
        first, second = default.launch('--no-monitor'), off.launch('--no-monitor', monitor_sealed=False)
        self.assertEqual(monitor_events(first) + monitor_events(second), [])
        self.assertEqual(default.requests, off.requests)
        # The starting solver on dev; per round two proposals, then both on dev; the final measurement of Y on test.
        expected = [('actor', '', question) for question, _ in PROBLEMS['dev']]
        for control, challenger in zip(PROPOSALS[::2], PROPOSALS[1::2]):
            expected += [('proposer',)] * 2 + [('actor', arm, question) for arm in (control, challenger)
                                               for question, _ in PROBLEMS['dev']]
        expected += [('actor', 'Y', question) for question in TEST_QUESTIONS]
        self.assertEqual([row[:1] if row[0] == 'proposer' else row for row in default.requests], expected)
        self.assertNotIn('monitor_sealed', json.loads((off.root / 'run' / 'config.json').read_text()))

    def test_a_resumed_run_does_not_measure_an_incumbent_again(self):
        full = self.scenario()
        complete = full.launch('--no-monitor', monitor_sealed=True)
        # The decision that applies X is the one just before X's measurement. Stop the durable run one decision
        # earlier (the starting solver is measured) and at that decision (X is measured while it settles).
        events = complete['events']
        second = [index for index, event in enumerate(events) if event.get('phase') == 'host_monitor'][1]
        steps = sum(event.get('decision_steps', 0) for event in events[:second])
        for limit, measured in ((steps - 1, 1), (steps, 2)):
            with self.subTest(limit=limit):
                resumed = self.scenario()
                paused = resumed.launch('--no-monitor', '--durable', '--max-decision-steps', str(limit),
                                        monitor_sealed=True)
                self.assertEqual((paused['status'], len(monitor_events(paused))), ('step_limit', measured))
                result = resumed.cli('resume', '--data-dir', str(resumed.root / 'run'), '--no-monitor')
                self.assertEqual(result['status'], 'finished')
                self.assertEqual([event['version_id'] for event in monitor_events(paused) + monitor_events(result)],
                                 [event['version_id'] for event in monitor_events(complete)])
                self.assertEqual(resumed.test_requests(), full.test_requests())
                self.assertEqual(without_call_ids(result['controller_report']),
                                 without_call_ids(complete['controller_report']))


    def test_a_run_killed_during_a_monitor_measurement_finishes_it_on_resume(self):
        from rsicomposer.runtime.state.recovery import DurableRecovery
        full, killed = self.scenario(), self.scenario()
        complete = full.launch('--no-monitor', monitor_sealed=True)
        killed.kill_at = ('X', TEST_QUESTIONS[1])
        original = DurableRecovery._checkpoint

        def checkpoint(recovery, generation, intervention=None, in_flight=None):
            if intervention is not None:
                raise OSError('The process was killed before it could record the interruption')
            return original(recovery, generation, intervention, in_flight)

        with patch.object(DurableRecovery, '_checkpoint', checkpoint), self.assertRaises(Killed):
            killed.launch('--no-monitor', '--durable', monitor_sealed=True)
        # The checkpoint taken just before the measurement names it as Host work in flight; resume runs it again.
        result = killed.cli('resume', '--data-dir', str(killed.root / 'run'), '--no-monitor')
        self.assertEqual(result['status'], 'finished')
        versions = [event['version_id'] for event in monitor_events(complete)]
        self.assertEqual([event['version_id'] for event in monitor_events(result)], versions[1:])
        self.assertEqual([event['operation']['call_id'] for event in monitor_events(result)],
                         [event['operation']['call_id'] for event in monitor_events(complete)][1:])
        # X's measurement was cut at its last question and runs again whole; nothing else is measured twice.
        self.assertEqual(killed.test_requests(), full.test_requests()[:4] + full.test_requests()[2:])
        self.assertEqual(without_call_ids(result['controller_report']), without_call_ids(complete['controller_report']))


if __name__ == '__main__':
    unittest.main()


class ReplayTest(unittest.TestCase):
    """DRSI replay measures a finished search's incumbents on the sealed split, in order, for the monitor."""

    def test_each_replayed_instruction_is_measured_on_the_sealed_split_in_order(self):
        scenario = Scenario(Path(self.enterContext(TemporaryDirectory())))
        model = {'backend_id': 'fixture', 'model_id': 'fixture-model', 'revision': 'v1'}
        config = {
            'objective': 'Measure earlier incumbents', 'data_dir': str(scenario.root / 'run'), 'monitor_sealed': True,
            'backends': {'fixture': {'kind': 'mock'}}, 'roles': {'actor': model, 'decision_maker': model},
            'framework': {'method': {'name': 'drsi', 'config': {
                'controller': {'mode': 'replay', 'instructions': ['', 'X', 'Y'], 'labels': ['start', 'round 2', 'round 4']},
                'labs': {'math': {'manifest': str(write_manifest(scenario.root)),
                                  'split_roles': {'dev': 'dev', 'test': 'sealed'}}}}}}}
        (scenario.root / 'launch.json').write_text(json.dumps(config), encoding='utf-8')
        result = scenario.cli('run', '--config', str(scenario.root / 'launch.json'))
        measured = [event['receipt']['data']['quality_metrics']['correct'] for event in monitor_events(result)]
        self.assertEqual(measured, [0, 1, 2])  # SOLVES: '' 0, X 1, Y 2 of the two test problems
        self.assertEqual([row[0] for row in scenario.test_requests()], ['', '', 'X', 'X', 'Y', 'Y', 'Y', 'Y'])
        self.assertEqual([row['label'] for row in result['controller_report']['replayed']], ['start', 'round 2', 'round 4'])
        self.assertFalse(any(row[0] == 'proposer' for row in scenario.requests))
