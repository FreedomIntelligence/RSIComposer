"""Monitor snapshot protocol, checked against real CPU quickstart runs (no GPU, network or keys)."""
from copy import deepcopy
from datetime import datetime
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import unittest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
CONFIG = SRC / 'rsicomposer' / 'algorithms' / 'rest_em' / 'configs' / 'cpu' / 'rest_em.json'
CONTRACT = json.loads((SRC / 'rsimonitor' / 'monitor_contract.json').read_text())
CJK = re.compile(r'[　-〿㐀-䶿一-鿿豈-﫿＀-￯]')


def cli(*args):
    # The preset's data paths are relative to the repository root.
    return subprocess.run([sys.executable, '-m', 'rsicomposer', *args], cwd=ROOT,
                          env={**os.environ, 'PYTHONPATH': str(SRC)}, capture_output=True, text=True, timeout=120)


def read(path):
    return json.loads(Path(path).read_text())


def journal(run):
    return [json.loads(line) for line in (run / 'monitor-events.jsonl').read_text().splitlines()]


class MonitorProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory(prefix='rsimonitor-protocol-')
        cls.addClassCleanup(temporary.cleanup)
        cls.runs = Path(temporary.name) / 'runs'
        cls.run_dir = cls.runs / 'rest'
        result = cli('run', '--config', str(CONFIG), '--data-dir', str(cls.run_dir))
        if result.returncode:
            raise AssertionError(result.stderr[-4000:])
        cls.snapshot = read(cls.run_dir / 'monitor.json')
        cls.result = read(cls.run_dir / 'result.json')

    def test_contract_copies_are_identical(self):
        producer = SRC / 'rsicomposer' / 'runtime' / 'orchestration' / 'monitor_contract.json'
        self.assertEqual(producer.read_bytes(), (SRC / 'rsimonitor' / 'monitor_contract.json').read_bytes())
        self.assertEqual(CONTRACT['schema_version'], 1)
        self.assertEqual(self.snapshot['schema_version'], 1)

    def test_operation_rows_name_their_actor_and_lab(self):
        rows = self.snapshot['decisions']
        self.assertTrue(rows)
        for row in rows:
            with self.subTest(operation=row['operation']):
                self.assertIn(row['actor'], CONTRACT['actors'])
                alias = row['operation'].split('.', 1)[0]
                if row.get('phase') == 'host_finish':
                    self.assertEqual((row['actor'], row['lab']), ('host', alias))
                elif row['operation'].startswith('host.'):
                    self.assertEqual(row['actor'], 'host')
                    self.assertNotIn('lab', row)
                else:
                    self.assertEqual((row['actor'], row['lab']), ('lab', alias))
        self.assertIn('lab', {row['actor'] for row in rows})
        self.assertIn(self.snapshot['current']['actor'], CONTRACT['actors'])

    def test_controller_decisions_match_operations(self):
        decisions = self.snapshot['controller_decisions']
        by_id = {row['decision_id']: row for row in decisions}
        self.assertEqual(len(by_id), len(decisions), 'one row per decision')
        for row in decisions:
            self.assertIn(row['kind'], CONTRACT['decision_kinds'])
            self.assertEqual(row['status'], 'admitted')
            self.assertNotIn('error', row)
            self.assertIsInstance(row['call_ids'], list)
            self.assertIsNotNone(datetime.fromisoformat(row['timestamp']).tzinfo)
            if 'reason' in row:
                self.assertTrue(row['reason'].strip())
            if 'controller_version' in row:
                self.assertIsInstance(row['controller_version'], str)
        operations = [row for row in self.snapshot['decisions'] if row.get('phase') != 'host_finish']
        for row in operations:
            self.assertIn(row['call_id'], by_id[row['decision_id']]['call_ids'])
        for row in decisions:
            issued = {op['call_id'] for op in operations if op['decision_id'] == row['decision_id']}
            self.assertEqual(set(row['call_ids']), issued)
            self.assertEqual(bool(row['call_ids']), row['kind'] == 'invoke')
        self.assertEqual(decisions[-1]['kind'], 'finish')
        # The journal keeps the full history beyond the snapshot window.
        facts = [row for row in journal(self.run_dir) if row['kind'] == 'host.decision']
        self.assertEqual([row['subject'] for row in facts], list(by_id))
        self.assertEqual({(row['category'], row['view']) for row in facts}, {('decision', 'timeline')})
        self.assertEqual([row['fields']['kind'] for row in facts], [row['kind'] for row in decisions])

    def test_budget_matches_runner_and_host_account(self):
        budget = self.snapshot['budget']
        self.assertEqual(budget['decision_steps'], {
            'used': self.result['decision_steps'],
            'limit': self.result['effective_run_limits']['max_decision_steps']})
        account = read(self.run_dir / 'host_execution' / 'budget.json')
        self.assertEqual(budget['model_calls'], {'attempted': account['model_calls'],
                                                 'limit': account['limits'].get('model_calls')})

    def test_producer_text_is_english(self):
        texts = [row['message'] for row in self.snapshot['logs']]
        texts += [row['summary'] for row in self.snapshot['events']]
        self.assertTrue(texts)
        self.assertEqual([text for text in texts if CJK.search(text)], [])
        self.assertIn(self.snapshot['decisions'][0]['operation'] + ' · started', texts)

    def test_viewer_projection_admits_and_validates_new_fields(self):
        from rsimonitor.server import project_snapshot
        projected = project_snapshot(self.snapshot, self.run_dir.name)
        self.assertEqual(projected['controller_decisions'], self.snapshot['controller_decisions'])
        self.assertEqual(projected['budget'], self.snapshot['budget'])
        self.assertEqual([(row.get('actor'), row.get('lab')) for row in projected['decisions']],
                         [(row.get('actor'), row.get('lab')) for row in self.snapshot['decisions']])
        self.assertEqual(projected['current'].get('actor'), self.snapshot['current'].get('actor'))

        # Malformed values are dropped rather than passed through.
        tampered = deepcopy(self.snapshot)
        tampered['decisions'][0].update(actor='robot', lab='../x')
        tampered['controller_decisions'][0]['kind'] = 'bogus'
        tampered['controller_decisions'][1]['call_ids'] = ['ok', '../no']
        tampered['budget'] = {'decision_steps': {'used': -1, 'limit': 3}, 'model_calls': {'attempted': 1, 'limit': 'x'}}
        projected = project_snapshot(tampered, self.run_dir.name)
        self.assertNotIn('actor', projected['decisions'][0])
        self.assertNotIn('lab', projected['decisions'][0])
        self.assertEqual(len(projected['controller_decisions']), len(self.snapshot['controller_decisions']) - 1)
        self.assertEqual(projected['controller_decisions'][0]['call_ids'], ['ok'])
        self.assertNotIn('budget', projected)

        older = {key: value for key, value in self.snapshot.items() if key not in ('controller_decisions', 'budget')}
        projected = project_snapshot(older, self.run_dir.name)
        self.assertNotIn('controller_decisions', projected)
        self.assertNotIn('budget', projected)

    def test_http_server_serves_snapshot_and_revalidates(self):
        from rsimonitor.server import MonitorServer
        server = MonitorServer(('127.0.0.1', 0), self.runs)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        def get(path, **headers):
            connection = HTTPConnection('127.0.0.1', server.server_port, timeout=10)
            try:
                connection.request('GET', path, headers=headers)
                response = connection.getresponse()
                return response.status, dict(response.getheaders()), response.read()
            finally:
                connection.close()

        status, _, body = get('/api/runs')
        self.assertEqual(status, 200)
        runs = {row['run_id']: row for row in json.loads(body)['runs']}
        self.assertEqual(runs[self.run_dir.name]['status'], self.snapshot['status'])
        summary = runs[self.run_dir.name]['summary']
        self.assertEqual(summary['method'], 'rest_em')
        self.assertEqual(summary['budget'], self.snapshot['budget'])
        dev = [row['metrics'][summary['primary_metric']] for row in self.snapshot['evaluations'] if row.get('split') == 'dev']
        self.assertEqual(summary['split'], 'dev')
        self.assertEqual(summary['trend'], dev[-24:])
        self.assertTrue(summary['trend'])

        status, headers, body = get(f'/api/runs/{self.run_dir.name}')
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertEqual(payload['controller_decisions'], self.snapshot['controller_decisions'])
        self.assertEqual(payload['budget'], self.snapshot['budget'])
        status, _, body = get(f'/api/runs/{self.run_dir.name}', **{'If-None-Match': headers['ETag']})
        self.assertEqual((status, body), (304, b''))

        status, _, body = get(f'/api/runs/{self.run_dir.name}/events?category=decision')
        self.assertEqual(status, 200)
        self.assertIn('host.decision', {row['kind'] for row in json.loads(body)['events']})

    def test_resume_continues_history_without_duplicates(self):
        run = self.runs / 'durable'
        first = cli('run', '--durable', '--max-decision-steps', '4', '--config', str(CONFIG), '--data-dir', str(run))
        self.assertEqual(first.returncode, 0, first.stderr[-4000:])
        before = read(run / 'monitor.json')
        self.assertEqual(before['budget']['decision_steps'], {'used': 4, 'limit': 4})
        resumed = cli('resume', '--data-dir', str(run))
        self.assertEqual(resumed.returncode, 0, resumed.stderr[-4000:])
        after, result = read(run / 'monitor.json'), read(run / 'result.json')

        ids = [row['decision_id'] for row in after['controller_decisions']]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids[:len(before['controller_decisions'])],
                         [row['decision_id'] for row in before['controller_decisions']])
        self.assertGreater(len(ids), len(before['controller_decisions']))
        self.assertTrue({row['decision_id'] for row in after['decisions']} <= set(ids))
        facts = [row for row in journal(run) if row['kind'] == 'host.decision']
        self.assertEqual([row['subject'] for row in facts], ids)
        # Decision steps count this Runner invocation, as the Runner enforces them.
        self.assertEqual(after['budget']['decision_steps'], {
            'used': result['decision_steps'], 'limit': result['effective_run_limits']['max_decision_steps']})


if __name__ == '__main__':
    unittest.main()
