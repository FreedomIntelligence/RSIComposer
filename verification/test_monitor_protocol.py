"""Monitor snapshot protocol, checked against real CPU quickstart runs (no GPU, network or keys)."""
from copy import deepcopy
from datetime import datetime
from http.client import HTTPConnection
import gzip
import json
import os
from pathlib import Path
import re
import stat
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

QUERY = ['nvidia-smi', '--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total,power.draw',
         '--format=csv,noheader,nounits']
# Real output of QUERY on the lion host (8x NVIDIA H20Z, driver 570.124.06), 2026-12-03T13:18:28Z.
NVIDIA_SMI = '''\
0, GPU-032f7000-bb3d-2d29-4e33-b39417e7c27d, NVIDIA H20Z, 100, 128642, 143771, 592.23
1, GPU-8dbabfbc-e76b-196d-b0ba-92b26698cbca, NVIDIA H20Z, 100, 128626, 143771, 545.64
2, GPU-dd458528-884b-5502-9e6f-d377915f75b2, NVIDIA H20Z, 100, 128552, 143771, 557.22
3, GPU-54b3ef93-1c3b-9113-2fb6-5bab13ab44b9, NVIDIA H20Z, 100, 128598, 143771, 539.61
4, GPU-eb45e2df-0799-81f4-ff9a-0059c1cac3fb, NVIDIA H20Z, 100, 128636, 143771, 584.86
5, GPU-bd32278a-a993-04a1-6466-103473bb579b, NVIDIA H20Z, 100, 128556, 143771, 573.90
6, GPU-955715c6-3395-4527-658f-3ebb3e6dd746, NVIDIA H20Z, 100, 128782, 143771, 571.21
7, GPU-2309494b-eb33-3237-4531-8c4599b222e3, NVIDIA H20Z, 100, 128514, 143771, 538.98
'''
# Real output from the same host, 2026-12-03T13:14:07Z, of the same columns with power.draw replaced by
# module.power.draw.instant, which this driver does not report: the form an unreported power column takes.
NVIDIA_SMI_NO_POWER = '''\
0, GPU-032f7000-bb3d-2d29-4e33-b39417e7c27d, NVIDIA H20Z, 0, 17870, 143771, [N/A]
1, GPU-8dbabfbc-e76b-196d-b0ba-92b26698cbca, NVIDIA H20Z, 0, 17870, 143771, [N/A]
'''
# The local resource pools of .local/showcase/configs/rest-em.json.
SHOWCASE_RESOURCES = {'executor': 'local', 'pools': {'gpu': {'nodes': 1, 'gpus': [0, 1], 'gpus_per_node': 2}}}


def cli(*args, env=None):
    # The preset's data paths are relative to the repository root. An env value of None unsets it.
    environment = {**os.environ, 'PYTHONPATH': str(SRC)}
    for key, value in (env or {}).items():
        if value is None:
            environment.pop(key, None)
        else:
            environment[key] = value
    return subprocess.run([sys.executable, '-m', 'rsicomposer', *args], cwd=ROOT,
                          env=environment, capture_output=True, text=True, timeout=120)


def device_block(lines, indices):
    """The `devices` block the producer builds from one reading, kept in memory (no run directory)."""
    from rsicomposer.runtime.orchestration import gpu_telemetry
    from rsicomposer.runtime.orchestration.monitor_snapshot import RunSnapshot
    with TemporaryDirectory() as directory:
        publisher = RunSnapshot(directory, 'devices', 'devices')
        publisher.publish = lambda *args, **kwargs: None
        publisher.observe_gpus(30, 'CUDA_VISIBLE_DEVICES',
                               gpu_telemetry.select(gpu_telemetry.parse(lines), indices))
        return publisher.data['devices']


class GpuTelemetryTest(unittest.TestCase):
    def setUp(self):
        from rsicomposer.runtime.orchestration import gpu_telemetry
        self.telemetry = gpu_telemetry

    def test_query_matches_the_sampler(self):
        self.assertEqual(list(self.telemetry.COMMAND), QUERY)

    def test_parses_real_output(self):
        rows = self.telemetry.parse(NVIDIA_SMI)
        self.assertEqual([row['index'] for row in rows], list(range(8)))
        self.assertEqual(rows[0], {'index': 0, 'uuid': 'GPU-032f7000-bb3d-2d29-4e33-b39417e7c27d',
                                   'name': 'NVIDIA H20Z', 'utilization_percent': 100, 'memory_used_mib': 128642,
                                   'memory_total_mib': 143771, 'power_w': 592.23})
        self.assertEqual([row['power_w'] for row in self.telemetry.parse(NVIDIA_SMI_NO_POWER)], [None, None])
        for broken in ('No devices were found', NVIDIA_SMI.replace(', 100,', ', 101,', 1),
                       NVIDIA_SMI.splitlines()[0].rsplit(',', 1)[0]):
            with self.subTest(broken=broken[:40]), self.assertRaises(ValueError):
                self.telemetry.parse(broken)

    def test_selects_only_the_runs_devices(self):
        rows = self.telemetry.parse(NVIDIA_SMI)

        def chosen(environ, resources=None):
            selection = self.telemetry.selection(environ, resources)
            return selection and (selection[0], [row['index'] for row in self.telemetry.select(rows, selection[1])])

        cases = [
            ({'CUDA_VISIBLE_DEVICES': '6,2'}, ('CUDA_VISIBLE_DEVICES', [6, 2])),
            ({'CUDA_VISIBLE_DEVICES': 'GPU-8dbabfbc-e76b-196d-b0ba-92b26698cbca, GPU-955715c6'},
             ('CUDA_VISIBLE_DEVICES', [1, 6])),
            ({'CUDA_VISIBLE_DEVICES': '3,-1,4'}, ('CUDA_VISIBLE_DEVICES', [3])),
            ({'CUDA_VISIBLE_DEVICES': '9,5'}, ('CUDA_VISIBLE_DEVICES', [5])),
            # MIG instances are not rows of --query-gpu, so their UUIDs select nothing.
            ({'CUDA_VISIBLE_DEVICES': 'MIG-0b1a7c34-d8d0-5a2c-9c42-6b2e8d0f5c11'}, ('CUDA_VISIBLE_DEVICES', [])),
            ({'CUDA_VISIBLE_DEVICES': ''}, None),
            ({'CUDA_VISIBLE_DEVICES': '-1'}, None),
            # The process's visibility wins over the config; without it the config's pools decide.
            ({'CUDA_VISIBLE_DEVICES': '7'}, ('CUDA_VISIBLE_DEVICES', [7])),
            ({}, ('resources', [0, 1])),
        ]
        for environ, expected in cases:
            with self.subTest(environ=environ):
                self.assertEqual(chosen(environ, SHOWCASE_RESOURCES), expected)
        self.assertEqual(chosen({}, {'pools': {'gpu': {'nodes': 1, 'gpus_per_node': 2}}}), ('resources', [0, 1]))
        self.assertIsNone(chosen({}, {}))
        self.assertIsNone(chosen({}, {'executor': 'ray', 'pools': {'gpu': {'bundles': [{'GPU': 1}]}}}))

    def test_controller_waits_are_not_operations(self):
        from rsicomposer.runtime.orchestration.monitor_snapshot import RunSnapshot
        with TemporaryDirectory() as directory:
            publisher = RunSnapshot(directory, 'waits', 'waits')
            publisher.publish = lambda *args, **kwargs: None
            job = {'job_id': 'research-job', 'kind': 'research'}
            for ident in ('wait-1', 'wait-2'):  # the Controller waiting on its own inference
                publisher.record({'kind': 'waiting', 'decision_id': ident, 'job': job, 'decision_steps': 0,
                                  'reason': 'Controller inference is generating'})
            self.assertEqual(publisher.stages, {})
            publisher.start('d1', 'lab.train', {})
            publisher.record({'kind': 'waiting', 'decision_id': 'd1', 'job': {'job_id': 'lab-job'}})
            row, = publisher.stages.values()
            self.assertEqual((row['operation'], row['job_id']), ('lab.train', 'lab-job'))

    def test_full_window_merges_instead_of_dropping(self):
        from rsicomposer.runtime.orchestration.monitor_snapshot import MAX_DEVICE_SAMPLES, add_gpu_sample
        samples = []
        for i in range(3 * MAX_DEVICE_SAMPLES):
            samples = add_gpu_sample(samples, [30.0 * i, 100 if i % 2 else 0, 1000 + i, 200.0])
            self.assertLessEqual(len(samples), MAX_DEVICE_SAMPLES)
        times = [row[0] for row in samples]
        self.assertEqual(times, sorted(times))
        self.assertLess(times[0], 0.02 * times[-1])  # the start of the run is still covered
        self.assertEqual(samples[-1], [30.0 * (3 * MAX_DEVICE_SAMPLES - 1), 100, 1000 + 3 * MAX_DEVICE_SAMPLES - 1, 200.0])
        self.assertEqual(samples[0][1], 50)  # alternating 0/100 averages out
        self.assertEqual(max(row[2] for row in samples), 1000 + 3 * MAX_DEVICE_SAMPLES - 1)
        self.assertEqual(add_gpu_sample([[0, 1, None, None]] * MAX_DEVICE_SAMPLES, [30, 2, None, None])[0], [0, 1, None, None])

    def test_interval_override(self):
        env = self.telemetry.INTERVAL_ENV
        self.assertEqual(self.telemetry.sampling_interval({}), (30, None))
        for value, expected in (('0', 0), ('2', 5), ('60', 60)):
            self.assertEqual(self.telemetry.sampling_interval({env: value}), (expected, None))
        interval, problem = self.telemetry.sampling_interval({env: 'fast'})
        self.assertEqual(interval, 30)
        self.assertIn(env, problem)

    def test_runs_without_readable_telemetry_finish_without_devices(self):
        with TemporaryDirectory(prefix='rsimonitor-gpu-') as temporary:
            failing = Path(temporary) / 'bin' / 'nvidia-smi'
            failing.parent.mkdir()
            # Exits non-zero without printing anything: it reports no GPU readings at all.
            failing.write_text('#!/bin/sh\nexit 9\n')
            failing.chmod(failing.stat().st_mode | stat.S_IXUSR)
            python_only = str(Path(sys.executable).parent)
            cases = {
                'disabled': ({'CUDA_VISIBLE_DEVICES': '0', 'RSICOMPOSER_MONITOR_GPU_INTERVAL': '0'}, None),
                'no_gpus': ({'CUDA_VISIBLE_DEVICES': '-1'}, None),
                'missing': ({'CUDA_VISIBLE_DEVICES': '0', 'PATH': python_only}, 'nvidia-smi was not found on PATH'),
                'failing': ({'CUDA_VISIBLE_DEVICES': '0', 'PATH': f'{failing.parent}:{python_only}'},
                            'nvidia-smi exited with status 9'),
            }
            for name, (env, warning) in cases.items():
                with self.subTest(name):
                    run = Path(temporary) / name
                    result = cli('run', '--config', str(CONFIG), '--data-dir', str(run),
                                 env={'RSICOMPOSER_MONITOR_GPU_INTERVAL': None, **env})
                    self.assertEqual(result.returncode, 0, result.stderr[-4000:])
                    snapshot = read(run / 'monitor.json')
                    self.assertEqual(snapshot['status'], read(run / 'result.json')['status'])
                    self.assertNotIn('devices', snapshot)
                    self.assertNotIn('observation_status', snapshot)
                    warnings = [row for row in snapshot['logs'] if row['level'] == 'WARNING']
                    self.assertEqual([(row['source'], row['message']) for row in warnings],
                                     [('observation', 'GPU telemetry stopped: ' + warning)] if warning else [])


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

        older = {key: value for key, value in self.snapshot.items()
                 if key not in ('controller_decisions', 'budget', 'devices')}
        projected = project_snapshot(older, self.run_dir.name)
        self.assertNotIn('controller_decisions', projected)
        self.assertNotIn('budget', projected)
        self.assertNotIn('devices', projected)

    def test_viewer_projection_validates_devices(self):
        from rsimonitor.server import project_snapshot, run_summary
        # The run itself used no GPU; its snapshot carries a block built in memory from a real reading.
        devices = device_block(NVIDIA_SMI, (4, 1))
        self.assertEqual(devices['source'], 'CUDA_VISIBLE_DEVICES')
        self.assertEqual([gpu['index'] for gpu in devices['gpus']], [1, 4])
        self.assertEqual(devices['gpus'][0]['samples'][0][1:], [100, 128626, 545.64])
        snapshot = {**deepcopy(self.snapshot), 'devices': devices}
        projected = project_snapshot(snapshot, self.run_dir.name)
        self.assertEqual(projected['devices'], devices)
        self.assertEqual(run_summary(projected)['devices'], [
            {'index': 1, 'name': 'NVIDIA H20Z', 'utilization_percent': 100, 'memory_used_mib': 128626,
             'memory_total_mib': 143771, 'device_key': devices['gpus'][0]['device_key']},
            {'index': 4, 'name': 'NVIDIA H20Z', 'utilization_percent': 100, 'memory_used_mib': 128636,
             'memory_total_mib': 143771, 'device_key': devices['gpus'][1]['device_key']}])
        unpowered = {**snapshot, 'devices': device_block(NVIDIA_SMI_NO_POWER, (0,))}
        self.assertIsNone(project_snapshot(unpowered, self.run_dir.name)['devices']['gpus'][0]['samples'][0][3])

        tampered = deepcopy(devices)
        first, second = tampered['gpus']
        sample = first['samples'][0]
        first['samples'] = [sample] * (CONTRACT['max_device_samples'] + 10) + [
            [sample[0], 101, sample[2], sample[3]], [sample[0], sample[1], -1, sample[3]],
            [sample[0], sample[1], sample[2], 'hot'], [-1, *sample[1:]], sample[:3]]
        second['name'] = 'x' * 101
        tampered['gpus'] += [{**deepcopy(first), 'index': index} for index in range(10, 40)]
        tampered['gpus'].append({**deepcopy(first), 'index': True})
        tampered.update(source='everything', interval_seconds=-30)
        projected = project_snapshot({**snapshot, 'devices': tampered}, self.run_dir.name)['devices']
        self.assertEqual(set(projected), {'gpus'})
        self.assertEqual(len(projected['gpus']), CONTRACT['max_devices'])
        self.assertNotIn(4, [gpu['index'] for gpu in projected['gpus']])
        self.assertEqual(projected['gpus'][0]['samples'], [sample] * (CONTRACT['max_device_samples'] - 5))
        for broken in ('nope', {'gpus': 'nope'},
                       {'gpus': [{'index': -1, 'name': 'x', 'memory_total_mib': 1, 'samples': []}]}):
            self.assertNotIn('devices', project_snapshot({**snapshot, 'devices': broken}, self.run_dir.name))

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

        # gzip is negotiated, carries its own validator, and decodes to the same snapshot.
        status, zipped_headers, zipped = get(f'/api/runs/{self.run_dir.name}', **{'Accept-Encoding': 'gzip, deflate'})
        self.assertEqual(status, 200)
        self.assertEqual(zipped_headers['Content-Encoding'], 'gzip')
        self.assertEqual(zipped_headers['Vary'], 'Accept-Encoding')
        self.assertEqual(json.loads(gzip.decompress(zipped)), payload)
        self.assertNotEqual(zipped_headers['ETag'], headers['ETag'])
        status, _, body = get(f'/api/runs/{self.run_dir.name}', **{'Accept-Encoding': 'gzip', 'If-None-Match': zipped_headers['ETag']})
        self.assertEqual((status, body), (304, b''))
        status, plain_headers, _ = get(f'/api/runs/{self.run_dir.name}', **{'Accept-Encoding': 'gzip;q=0, identity'})
        self.assertEqual(status, 200)
        self.assertNotIn('Content-Encoding', plain_headers)
        status, asset_headers, asset = get('/app/monitor.js', **{'Accept-Encoding': 'gzip'})
        self.assertEqual((status, asset_headers['Content-Encoding']), (200, 'gzip'))
        self.assertEqual(gzip.decompress(asset), (Path(__file__).resolve().parents[1] / 'src/rsimonitor/static/app/monitor.js').read_bytes())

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
