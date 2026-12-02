"""Exercise the multi-round preset, real child processes and Host swaps against localhost."""
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import tomllib
from typing import NamedTuple
import unittest

from rsicomposer.algorithms.drsi.proposer import SEED_RULE
from rsicomposer.runtime.storage.codec import decode
from verification.test_reflection_pair_cli import PLUGIN, PRESETS, ROOT, fixture_items, load


LOCAL_MANIFEST = Path('/tmp/rsicomposer-native-reflection.tnJLZaKz/cli-test-data/manifest-dev-2024-2025.json')
RULE_CALL = 'DRSI rule proposal'
SOLVER_CALL = 'DRSI solver proposal'
RULE_A = 'Add an independent arithmetic check.'
RULE_C = 'Check the derived bound before computing the integer.'
RULE_D = 'Test a possible equality case.'
ARMS = ('old', 'new')


class Round(NamedTuple):
    proposed_rule: str | None
    old_correct: int | None
    new_correct: int | None
    winner: str


def instruction(round_number, arm):
    return f'Use arithmetic check {round_number} from the {arm} trial.'


def point(solver, correct):
    return {'instruction': solver, 'score': correct / 60, 'count': 60, 'simulated': False}


class ModelFixture:
    """Script responses by proposal number so observations can independently check their inputs."""

    def __init__(self, config, items, rounds):
        self.actor = config['roles']['actor']
        seed = config['framework']['controller']['config']['initial_instruction']
        self.items = items
        self.actor_temperature = config['framework']['labs']['math']['config'].get('actor_temperature', 0.0)
        self.actor_draws = Counter()
        self.cutoffs = {seed: 6}
        self.rule_replies = [r.proposed_rule for r in rounds]
        self.solver_replies = []
        for number, row in enumerate(rounds, start=1):
            for arm, correct in zip(ARMS, (row.old_correct, row.new_correct)):
                solver = instruction(number, arm) if correct is not None else None
                self.solver_replies.append(solver)
                if solver is not None:
                    self.cutoffs[solver] = correct
        self.replies = {RULE_CALL: iter(self.rule_replies), SOLVER_CALL: iter(self.solver_replies)}
        self.proposals = []
        self.actor_calls = defaultdict(Counter)
        self.calls = 0
        self.errors = []

    def respond(self, request):
        self.calls += 1
        system, user = request['messages']
        label = system['content'].splitlines()[0]
        prompt = user['content']
        temperature = 0.7 if label in self.replies else self.actor_temperature
        if (system['role'], user['role'], request['model'], request['temperature'], request['max_tokens']) != (
                'system', 'user', self.actor['model_id'], temperature, 32768):
            raise ValueError(f'Unexpected model or generation settings for {label!r}')
        if label in self.replies:
            self.proposals.append((label, json.loads(prompt)))
            field = 'rule' if label == RULE_CALL else 'instruction'
            # JSON null for a required string is an invalid, billed model proposal.
            text = json.dumps({field: next(self.replies[label])})
        else:
            for key in ('n', 'best_of'):
                if type(request.get(key, 1)) is not int or request.get(key, 1) != 1:
                    raise ValueError(f'Expected one actor draw per question, received {key}={request[key]!r}')
            self.actor_draws[label, request['temperature'], request.get('n', 1)] += 1
            index, answer = self.items[prompt]
            self.actor_calls[label][index] += 1
            correct = index <= self.cutoffs[label]
            text = r'\boxed{' + str(answer if correct else (answer + 1) % 1000) + '}'
        return {'id': f'fixture-{self.calls}', 'model': request['model'], 'model_revision': self.actor['revision'],
                'usage': {'prompt_tokens': 10, 'completion_tokens': 8, 'total_tokens': 18},
                'choices': [{'message': {'role': 'assistant', 'content': text}, 'finish_reason': 'stop'}]}

    def handler(self):
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                try:
                    if self.path != '/v1/chat/completions':
                        raise ValueError(f'Unexpected model route {self.path}')
                    request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                    body = json.dumps(fixture.respond(request)).encode()
                except (ValueError, KeyError, StopIteration) as error:
                    fixture.errors.append(repr(error))
                    self.send_error(400, 'Unexpected fixture request')
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        return Handler


def durable_events(run):
    with sqlite3.connect((run / 'experience.sqlite3').as_uri() + '?mode=ro', uri=True) as db:
        rows = db.execute("select payload from experience where kind in ('controller_event', 'runtime_feedback') "
                          'order by seq')
        result = {}
        for (payload,) in rows:
            event = json.loads(payload)['details']['event']
            if '$map' in event:
                event = decode(event)
            result[event['event_id']] = event
        return result


def raw_attempts(directory):
    return sum(load(path)['attempted'] for path in (directory / 'model_accounts').glob('*/model_calls.json'))


class ReflectionTenCLITest(unittest.TestCase):
    def run_cli(self, rounds):
        with (PRESETS / 'aime_reflection10.toml').open('rb') as stream:
            config = tomllib.load(stream)
        options = config['framework']['controller']['config']
        self.assertEqual(options['rounds'], 10)
        self.assertEqual(set(config['backends']), {'chat'})
        self.assertEqual(config['roles']['decision_maker'], config['roles']['actor'])
        supplied = os.environ.get('REFLECTION_AIME_MANIFEST')
        if supplied:
            manifest = Path(supplied).resolve()
            self.assertTrue(manifest.is_file(), f'REFLECTION_AIME_MANIFEST does not exist: {manifest}')
        else:
            manifest = next((p.resolve() for p in (LOCAL_MANIFEST, Path(options['trial_lab']['manifest'])) if p.is_file()), None)
            if manifest is None:
                self.skipTest('Set REFLECTION_AIME_MANIFEST to the prepared AIME 2024/2025 dev manifest')
        items = fixture_items(manifest)  # Verifies the pinned manifest and both cohort digests.
        self.assertEqual(len(items), 60)
        options['rounds'] = len(rounds)
        options['trial_lab']['manifest'] = str(manifest)
        config['framework']['labs']['math']['config']['manifest'] = str(manifest)
        fixture = ModelFixture(config, items, rounds)
        root = Path(self.enterContext(TemporaryDirectory(prefix='reflection-ten-cli-')))
        run = root / 'run'
        config['data_dir'] = str(run)
        with HTTPServer(('127.0.0.1', 0), fixture.handler()) as server:
            config['backends']['chat']['endpoint'] = f'http://127.0.0.1:{server.server_port}/v1'
            (root / 'config.json').write_text(json.dumps(config))
            thread = Thread(target=server.serve_forever, kwargs={'poll_interval': 0.05})
            thread.start()
            try:
                process = subprocess.run([sys.executable, '-B', '-m', 'rsicomposer', 'run', '--durable',
                                          '--config', 'config.json', '--plugin', str(PLUGIN), '--no-monitor'],
                                         cwd=root, env={**os.environ, 'PYTHONPATH': str(ROOT / 'src'),
                                                        'PYTHONDONTWRITEBYTECODE': '1', 'no_proxy': '127.0.0.1'},
                                         text=True, capture_output=True, timeout=360)
            finally:
                server.shutdown()
                thread.join()
        if fixture.errors or process.returncode:
            logs = [p.read_text()[-900:] for p in (run / 'nested_runs').glob('*/worker.log')]
            self.fail('\n'.join([f'HTTP errors {fixture.errors}, CLI exit {process.returncode}',
                                 process.stderr[-2800:], process.stdout[-1800:], *filter(None, logs)]))
        result = load(run / 'result.json')
        self.assertEqual((result['status'], result['stop_reason'], result['shutdown_complete']),
                         ('finished', 'researcher_finished', True))
        report = result['controller_report']
        self.assertEqual((report['phase'], report['total_rounds'], report['rounds_completed']),
                         ('finished', len(rounds), len(rounds)), report.get('reason'))
        self.assertEqual([row['round'] for row in report['rounds']], list(range(1, len(rounds) + 1)))
        return run, fixture, options, report

    def check_billing(self, run, fixture, rounds, expected_total, options, report):
        self.assertEqual(fixture.calls, expected_total)
        self.assertEqual(set(fixture.actor_calls), set(fixture.cutoffs))
        for solver, observed in fixture.actor_calls.items():
            self.assertEqual(observed, Counter(range(1, 61)), solver)
        budget = load(run / 'host_execution/budget.json')
        self.assertEqual(budget['model_calls'], expected_total)
        children = {p.parent.name: p.parent for p in (run / 'nested_runs').glob('*/worker_result.json')}
        child_ids = [arm['terminal']['child_run_id'] for row in report['rounds'] for arm in row['arms'].values()]
        self.assertEqual(len(child_ids), 2 * len(rounds))
        self.assertCountEqual(child_ids, children.keys())
        self.assertEqual(set(budget['allocations']), set(children))
        child_attempts = 0
        for row, planned in zip(report['rounds'], rounds):
            for key, correct in zip(ARMS, (planned.old_correct, planned.new_correct)):
                arm = row['arms'][key]
                terminal = arm['terminal']
                ident = terminal['child_run_id']
                child = children[ident]
                spent = 1 if correct is None else 61
                outcome = load(child / 'worker_result.json')
                self.assertEqual(outcome['status'], 'succeeded')
                self.assertEqual(outcome['parent_call_id'], arm['calls']['start'])
                self.assertEqual(outcome['validation']['allocated_budget'], options['trial_budget'])
                self.assertTrue(outcome['validation']['shutdown_complete'])
                self.assertEqual(set(load(child / 'child/module_assembly.json')['lab_profiles']), {'math'})
                allocation = budget['allocations'][ident]
                self.assertEqual((allocation['state'], allocation['used']['model_calls']), ('settled', spent))
                self.assertEqual(terminal['budget_used']['model_calls'], spent)
                self.assertEqual(load(child / 'budget/budget.json')['model_calls'], spent)
                attempts = raw_attempts(child / 'child')
                self.assertEqual(attempts, spent)
                child_attempts += attempts
        # Each delegated request has an additional child-side account entry.
        self.assertEqual(raw_attempts(run), expected_total)
        self.assertEqual(expected_total, 60 + len(rounds) + child_attempts)

    def test_four_rounds_carry_native_adoptions_and_improving_control(self):
        rounds = [Round(RULE_A, 12, 18, 'new'), Round(RULE_A, 24, 24, 'old'),
                  Round(RULE_C, 27, 36, 'new'), Round(RULE_D, None, 42, 'incumbent')]
        run, fixture, options, report = self.run_cli(rounds)
        self.check_billing(run, fixture, rounds, 492, options, report)
        events = durable_events(run)
        adoptions = [e for e in events.values() if e['kind'] == 'controller_adopted']
        self.assertEqual(len(adoptions), 2)
        self.assertEqual(sum(e['kind'] == 'reflection_handoff' for e in events.values()), 2)
        self.assertEqual(sum(e['kind'] == 'reflection_round' for e in events.values()), 4)
        self.assertEqual([label for label, _ in fixture.proposals], [RULE_CALL, SOLVER_CALL, SOLVER_CALL] * 4)
        solver = options['initial_instruction']
        rule = SEED_RULE
        correct = 6
        history = [point(solver, correct)]
        previous_selection = report['rounds'][0]['incumbent']
        version = report['rounds'][0]['parent_version']
        for number, (row, planned) in enumerate(zip(report['rounds'], rounds), start=1):
            with self.subTest(round=number):
                self.assertEqual(row['incumbent'], previous_selection)
                self.assertEqual(row['parent_version'], version)
                self.assertEqual(row['rule_proposal']['history'], history[-8:])
                for (_, payload), expected_rule in zip(fixture.proposals[(number - 1) * 3:number * 3],
                                                       (rule, rule, planned.proposed_rule)):
                    self.assertEqual(payload['mutation_rule'], expected_rule)
                    self.assertEqual(payload['incumbent'], solver)
                    self.assertEqual(payload['development_history'], history[-8:])
                comp = row['comparison']
                self.assertEqual((comp['baseline'], comp['old'], comp['new'], comp['winner']),
                                 (correct / 60, None if planned.old_correct is None else planned.old_correct / 60,
                                  planned.new_correct / 60, planned.winner))
                self.assertEqual(comp['strict_adoption_condition_fired'], planned.winner == 'new')
                for arm_name, hits in zip(ARMS, (planned.old_correct, planned.new_correct)):
                    arm = row['arms'][arm_name]
                    baseline = arm['config']['baseline']
                    self.assertEqual((baseline['instruction'], baseline['score'], baseline['call_id']),
                                     (solver, correct / 60, previous_selection['evaluation_call_id']))
                    self.assertEqual(arm['config']['rule'], rule if arm_name == 'old' else planned.proposed_rule)
                    if hits is None:
                        self.assertEqual(arm['status'], 'invalid')
                        self.assertIsNone(arm['development'])
                    else:
                        self.assertEqual(arm['status'], 'evaluated')
                        measured = point(instruction(number, arm_name), hits)
                        self.assertEqual({k: arm['development'][k] for k in measured}, measured)
                        history.append(measured)
                selected = row['selection']
                if planned.winner in ARMS:
                    arm = row['arms'][planned.winner]
                    solver = instruction(number, planned.winner)
                    correct = planned.old_correct if planned.winner == 'old' else planned.new_correct
                    self.assertEqual((selected['round'], selected['origin'], selected['run_id'],
                                      selected['controller_version'], selected['evaluation_call_id'],
                                      selected['selection_call_id']),
                                     (number, planned.winner, arm['terminal']['child_run_id'], arm['version_id'],
                                      arm['development']['evaluation_call_id'], arm['selection']['call_id']))
                else:
                    self.assertEqual(selected, previous_selection)
                if planned.winner == 'new':
                    challenger = row['arms']['new']
                    adoption = row['adoption']
                    ack, request, handoff = (events[adoption[k]] for k in ('event_id', 'request_event_id',
                                                                          'handoff_event_id'))
                    self.assertEqual((request['source'], request['request']['name'], request['request']['call_id'],
                                      request['identity']['issuing_controller_version'], request['output']['status']),
                                     ('operation', 'host.adopt_controller', adoption['call_id'], version, 'completed'))
                    self.assertEqual(request['request']['arguments'], {'version': challenger['candidate_ref']})
                    self.assertEqual(handoff['decision_id'], request['decision_id'])
                    self.assertEqual(handoff['kind'], 'reflection_handoff')
                    self.assertNotEqual(version, challenger['version_id'])
                    version, rule = challenger['version_id'], planned.proposed_rule
                    self.assertEqual((ack['kind'], ack['output']['controller_version'], ack['output']['adoption_id']),
                                     ('controller_adopted', version, adoption['adoption_id']))
                    self.assertEqual(adoption['status'], 'adopted')
                else:
                    self.assertEqual(row['adoption']['status'], 'not_requested')
                self.assertEqual((selected['instruction'], selected['score'], row['current_version'], row['current_rule']),
                                 (solver, correct / 60, version, rule))
                previous_selection = selected
        self.assertEqual((report['current_solver'], report['current_rule'], report['current_version'], report['selection']),
                         (instruction(3, 'new'), RULE_C, version, previous_selection))

    def test_ten_rounds_terminate_after_repeated_and_invalid_proposals(self):
        # Full release horizon with twenty inexpensive one-call children.
        rounds = [Round(None if i % 2 == 0 else SEED_RULE, None, None, 'incumbent') for i in range(10)]
        run, fixture, options, report = self.run_cli(rounds)
        self.check_billing(run, fixture, rounds, 90, options, report)
        events = durable_events(run)
        self.assertFalse(any(e['kind'] in {'reflection_handoff', 'controller_adopted'} for e in events.values()))
        self.assertEqual(sum(e['kind'] == 'reflection_round' for e in events.values()), 10)
        self.assertEqual([tag for tag, _ in fixture.proposals], [RULE_CALL, SOLVER_CALL, SOLVER_CALL] * 10)
        seed = options['initial_instruction']
        for _, payload in fixture.proposals:
            self.assertEqual((payload['incumbent'], payload['mutation_rule'], payload['development_history']),
                             (seed, SEED_RULE, [point(seed, 6)]))
        for row in report['rounds']:
            self.assertEqual({a['status'] for a in row['arms'].values()}, {'invalid'})
            self.assertTrue(all(a['development'] is None for a in row['arms'].values()))
            self.assertEqual(row['adoption']['status'], 'not_requested')
            self.assertEqual(row['selection']['origin'], 'parent_seed')
            self.assertEqual(row['current_version'], report['current_version'])
        self.assertEqual((report['selection']['instruction'], report['selection']['score'], report['current_rule']),
                         (seed, 6 / 60, SEED_RULE))


if __name__ == '__main__':
    unittest.main()
