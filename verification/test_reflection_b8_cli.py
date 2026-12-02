"""Measure concurrent root and delegated actors at the provider socket of a durable CLI run."""
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Condition, Thread
import tomllib
import unittest

from rsicomposer.api import ArtifactRef
from rsicomposer.runtime.storage.artifacts import FileArtifactStore
from verification import test_reflection_ten_cli as ten


# Only responses beyond every correct-answer cutoff are made unusable.
EMPTY, LENGTH, MALFORMED = 58, 59, 60


class FixtureServer(ThreadingHTTPServer):
    request_queue_size = 32


class OverlapFixture(ten.ModelFixture):
    def __init__(self, config, items, rounds, concurrency):
        super().__init__(config, items, rounds)
        self.limit = concurrency
        self.condition = Condition()
        self.active = Counter()
        self.peak = Counter()
        self.arrivals = defaultdict(list)
        self.finished = defaultdict(list)
        self.failed_gates = set()

    def gate(self, label, index):
        """Fill each wave before writing any replies, then complete it in reverse item order."""
        arrivals = self.arrivals[label]
        if label in self.failed_gates:
            return
        if self.limit == 1:
            if len(arrivals) == 1:
                self.condition.wait_for(lambda: len(arrivals) > 1, timeout=0.15)
            return
        start = (len(arrivals) - 1) // self.limit * self.limit
        end = min(start + self.limit, len(self.items))

        def ready():
            wave = arrivals[start:end]
            return (label in self.failed_gates or
                    (len(arrivals) >= end and all(i in self.finished[label] for i in wave if i > index)))

        if not self.condition.wait_for(ready, timeout=8):
            self.failed_gates.add(label)
            self.errors.append(f'{label}: actor wave stalled at peak={self.peak[label]}, arrivals={arrivals}')
            self.condition.notify_all()
        elif start == 0 and index == max(arrivals[:end]):
            # All eight are outstanding. An erroneously admitted ninth will increase the measured peak.
            self.condition.wait_for(lambda: len(arrivals) > end, timeout=0.15)
        elif start == 0 and index == min(arrivals[:end]):
            # Seven requests have finished. The scheduler must refill those slots while one item lags.
            if not self.condition.wait_for(lambda: len(arrivals) > end, timeout=8):
                self.errors.append(f'{label}: ninth request waited for the entire first wave')

    def serve(self, request, write_reply):
        label = request['messages'][0]['content'].splitlines()[0]
        with self.condition:
            # Use the serial fixture's deterministic solver/rule schedule and HTTP accounting.
            reply = super().respond(request)
            if label in self.replies:
                write_reply(reply)
                return
            index, answer = self.items[request['messages'][1]['content']]
            self.active[label] += 1
            self.peak[label] = max(self.peak[label], self.active[label])
            self.arrivals[label].append(index)
            self.condition.notify_all()
            try:
                self.gate(label, index)
                reply['usage'] = {'prompt_tokens': 100 + index, 'completion_tokens': index,
                                  'total_tokens': 100 + 2 * index}
                choice = reply['choices'][0]
                if index == EMPTY:
                    choice['message']['content'] = ''
                elif index == LENGTH:
                    # Contains the correct answer. A truncated result must still count as incorrect.
                    choice['finish_reason'] = 'length'
                    choice['message']['content'] = r'\boxed{' + str(answer) + '}'
                elif index == MALFORMED:
                    choice['message']['content'] = 'The fixture did not give an integer.'
                else:
                    # Unique text and usage catch swapped results even when gold answers coincide.
                    choice['message']['content'] = f'Fixture item {index}. ' + choice['message']['content']
                write_reply(reply)
                self.finished[label].append(index)
            finally:
                self.active[label] -= 1
                self.condition.notify_all()

    def handler(self):
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                try:
                    if self.path != '/v1/chat/completions':
                        raise ValueError(f'Unexpected model endpoint {self.path}')
                    fixture.serve(json.loads(self.rfile.read(int(self.headers['Content-Length']))), self.reply)
                except (KeyError, ValueError, StopIteration) as error:
                    fixture.errors.append(repr(error))
                    self.send_error(400, 'Unexpected fixture request')

            def reply(self, data):
                body = json.dumps(data).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()

            def log_message(self, *args):
                pass

        return Handler


def source_rows(manifest):
    return [dict(json.loads(line), benchmark=cohort['benchmark'])
            for cohort in ten.load(manifest)['splits']['dev']
            for line in (manifest.parent / cohort['file']).read_bytes().splitlines()]


class ReflectionB8CLITest(unittest.TestCase):
    def run_fixture(self, preset, rounds, concurrency):
        with (ten.PRESETS / preset).open('rb') as stream:
            config = tomllib.load(stream)
        options = config['framework']['controller']['config']
        labs = (config['framework']['labs']['math']['config'], options['trial_lab'])
        self.assertEqual([lab.get('evaluation_concurrency', 1) for lab in labs], [concurrency] * 2)
        self.assertEqual(set(config['backends']), {'chat'})
        supplied = os.environ.get('REFLECTION_AIME_MANIFEST')
        if supplied:
            manifest = Path(supplied).resolve()
            self.assertTrue(manifest.is_file(), f'Requested fixture manifest is missing: {manifest}')
        else:
            manifest = next((p.resolve() for p in (ten.LOCAL_MANIFEST, Path(labs[0]['manifest'])) if p.is_file()), None)
            if manifest is None:
                self.skipTest('Set REFLECTION_AIME_MANIFEST to the pinned AIME 2024/2025 dev manifest')
        items = ten.fixture_items(manifest)  # Verifies both cohort hashes and the manifest pin.
        self.assertEqual(len(items), 60)
        for lab in labs:
            lab['manifest'] = str(manifest)
        if concurrency == 8:
            self.assertEqual(options['rounds'], 10)
            options['rounds'] = len(rounds)
        fixture = OverlapFixture(config, items, rounds, concurrency)
        root = Path(self.enterContext(TemporaryDirectory(prefix='reflection-b8-cli-')))
        run = root / 'run'
        with FixtureServer(('127.0.0.1', 0), fixture.handler()) as server:
            config['backends']['chat']['endpoint'] = f'http://127.0.0.1:{server.server_port}/v1'
            config['data_dir'] = str(run)
            (root / 'config.json').write_text(json.dumps(config))
            thread = Thread(target=server.serve_forever, kwargs={'poll_interval': 0.05})
            thread.start()
            try:
                result = subprocess.run([sys.executable, '-B', '-m', 'rsicomposer', 'run', '--durable',
                                         '--config', 'config.json', '--plugin', str(ten.PLUGIN), '--no-monitor'],
                                        cwd=root, env={**os.environ, 'PYTHONPATH': str(ten.ROOT / 'src'),
                                                       'PYTHONDONTWRITEBYTECODE': '1', 'no_proxy': '127.0.0.1'},
                                        timeout=180, text=True, capture_output=True)
            finally:
                server.shutdown()
                thread.join()
        if result.returncode or fixture.errors:
            logs = [p.read_text()[-900:] for p in (run / 'nested_runs').glob('*/worker.log')]
            self.fail('\n'.join([f'CLI exit {result.returncode}, peaks {fixture.peak}, errors {fixture.errors}',
                                 result.stderr[-2400:], result.stdout[-1200:], *filter(None, logs)]))
        summary = ten.load(run / 'result.json')
        self.assertEqual((summary['status'], summary['stop_reason'], summary['shutdown_complete']),
                         ('finished', 'researcher_finished', True))
        report = summary['controller_report']
        self.assertEqual((report['phase'], report['rounds_completed']), ('finished', len(rounds)), report['reason'])
        expected_total = 60 + len(rounds) * (1 + 2 * 61)
        ten.ReflectionTenCLITest.check_billing(self, run, fixture, rounds, expected_total, options, report)
        self.assertEqual(fixture.peak, dict.fromkeys(fixture.cutoffs, concurrency))
        for label in fixture.cutoffs:
            for start in range(0, len(items), concurrency):
                wave = fixture.arrivals[label][start:start + concurrency]
                self.assertEqual([i for i in fixture.finished[label] if i in wave], sorted(wave, reverse=True))
        return run, report, fixture, source_rows(manifest)

    def check_trace(self, trace, rows, correct, concurrency, metrics):
        self.assertEqual(trace['binding']['runtime']['settings'].get('evaluation_concurrency', 1), concurrency)
        records = trace['records']
        self.assertEqual([r['id'] for r in records], [r['id'] for r in rows])
        for i, (record, source) in enumerate(zip(records, rows), start=1):
            gold = int(source['answer'])
            self.assertEqual((record['benchmark'], record['question'], record['expected']),
                             (source['benchmark'], source['prompt'], str(gold)))
            self.assertEqual(record['usage'], {'input_tokens': 100 + i, 'output_tokens': i}, source['id'])
            self.assertEqual(record['correct'], i <= correct, source['id'])
            self.assertEqual(record['finish_reason'], 'length' if i == LENGTH else 'stop')
            if i in (EMPTY, LENGTH, MALFORMED):
                self.assertEqual((record['status'], record['parsed'], record['predicted']),
                                 ('truncated' if i == LENGTH else 'invalid_format', False, None))
            else:
                predicted = gold if i <= correct else (gold + 1) % 1000
                self.assertEqual((record['completion'], record['predicted'], record['parsed']),
                                 (f'Fixture item {i}. ' + r'\boxed{' + str(predicted) + '}', str(predicted), True))
        self.assertEqual((metrics['num_samples'], metrics['truncated'], metrics['invalid_format']), (60, 1, 2))
        self.assertEqual((metrics['input_tokens'], metrics['output_tokens']), (7830, 1830))

    def check_actor_accounts(self, directory, scopes, rows):
        # Join physical and child model ledgers to their own operation IDs and original questions.
        observed = Counter()
        indexes = {row['prompt']: i for i, row in enumerate(rows, start=1)}
        for path in (directory / 'model_accounts').glob('*/model_requests.jsonl'):
            errors = path.with_name('model_errors.jsonl')
            rejected = {r['call']: r for r in map(json.loads, errors.read_bytes().splitlines())} if errors.exists() else {}
            for record in map(json.loads, path.read_bytes().splitlines()):
                request = record['request']
                messages = request.get('messages')
                system, question = ((messages[0]['content'], messages[1]['content']) if messages
                                    else (request['system'], request['prompt']))
                label = system.splitlines()[0]
                if label in (ten.RULE_CALL, ten.SOLVER_CALL):
                    continue
                i = indexes[question]
                self.assertEqual((record['component'], record['call_id']), scopes[label])
                self.assertEqual(record['response_attempt'], 1)
                observed[label, i] += 1
                if i == EMPTY or (i == LENGTH and record['component'] == 'lab:math'):
                    error = rejected[record['call']]
                    reasons = ('empty_response', 'empty_or_invalid_content') if i == EMPTY else ('output_truncated',)
                    self.assertIn(error['reason'], reasons)
                    self.assertEqual(error['finish_reason'], 'stop' if i == EMPTY else 'length')
                    self.assertEqual(error['usage'], {'input_tokens': 100 + i, 'output_tokens': i})
        self.assertEqual(observed, Counter((label, i) for label in scopes for i in indexes.values()))

    def test_batch_eight_root_and_children_preserve_item_order_and_host_carry(self):
        rounds = [ten.Round(ten.RULE_A, 12, 24, 'new'), ten.Round(ten.RULE_C, 36, 30, 'old')]
        run, report, fixture, rows = self.run_fixture('aime_reflection10_batch8.toml', rounds, 8)
        events = ten.durable_events(run)
        store = FileArtifactStore(run / 'artifacts')
        seed = report['baseline']
        seed_receipt, = (e for e in events.values() if (e.get('request') or {}).get('call_id') == seed['call_id'])
        self.check_trace(json.loads(store.read(ArtifactRef(**seed['trace']))), rows, 6, 8,
                         seed_receipt['output']['data']['execution_metrics'])
        physical_scopes = {seed['instruction']: ('lab:math', seed['call_id'])}
        for row in report['rounds']:
            for arm in row['arms'].values():
                solver = arm['development']['instruction']
                envelope = json.loads(store.read(ArtifactRef(**arm['development']['trace'])))
                child = run / 'nested_runs' / arm['terminal']['child_run_id']
                child_receipt, = (e for e in ten.load(child / 'worker_result.json')['evidence']
                                  if (e.get('request') or {}).get('name') == 'math.evaluate')
                self.assertEqual(child_receipt['request']['call_id'], arm['development']['evaluation_call_id'])
                self.assertEqual(envelope['content']['instruction'], solver)
                start = arm['calls']['start']
                physical_scopes[solver] = ('nested:' + start, start)
                self.check_actor_accounts(child / 'child', {solver: ('lab:math', child_receipt['request']['call_id'])}, rows)
                self.check_trace(envelope['content'], rows, fixture.cutoffs[solver], 8,
                                 child_receipt['output']['data']['execution_metrics'])
        self.check_actor_accounts(run, physical_scopes, rows)
        first, second = report['rounds']
        adopted, = (e for e in events.values() if e['kind'] == 'controller_adopted')
        self.assertEqual(first['adoption']['event_id'], adopted['event_id'])
        self.assertEqual(first['adoption']['candidate_ref'], first['arms']['new']['candidate_ref'])
        self.assertEqual(second['parent_version'], adopted['output']['controller_version'])
        self.assertEqual(second['incumbent'], first['selection'])
        self.assertEqual([tag for tag, _ in fixture.proposals], [ten.RULE_CALL, ten.SOLVER_CALL, ten.SOLVER_CALL] * 2)
        carry = ten.instruction(1, 'new')
        for (_, payload), rule in zip(fixture.proposals[3:], [ten.RULE_A, ten.RULE_A, ten.RULE_C]):
            self.assertEqual((payload['incumbent'], payload['mutation_rule']), (carry, rule))
            self.assertEqual(payload['development_history'][-1], ten.point(carry, 24))
        self.assertEqual(second['adoption']['status'], 'not_requested')
        self.assertEqual((report['current_rule'], report['current_solver'], report['selection']['score']),
                         (ten.RULE_A, ten.instruction(2, 'old'), 36 / 60))

    def test_default_pair_remains_serial_at_the_same_threaded_endpoint(self):
        self.run_fixture('aime_reflection_pair.toml', [ten.Round(ten.RULE_A, 12, 24, 'new')], 1)


if __name__ == '__main__':
    unittest.main()
