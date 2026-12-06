"""Nested runs on the Monitor, and GPUs that several runs read at once (CPU only, no network or keys)."""
from copy import deepcopy
from hashlib import sha256
from http.server import HTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import tomllib
import unittest

from verification.test_monitor_protocol import CONFIG, NVIDIA_SMI, ROOT, SRC, cli, device_block, read

JOB = 'a' * 32


class NestedRunStoreTest(unittest.TestCase):
    """A nested run's own snapshot, in the directory NestedRun gives it, is listed and served under its parent."""

    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory(prefix='rsimonitor-nested-')
        cls.addClassCleanup(temporary.cleanup)
        cls.runs = Path(temporary.name) / 'runs'
        cls.child = cls.runs / 'rest' / 'nested_runs' / JOB / 'child'
        for directory in (cls.runs / 'rest', cls.child):
            result = cli('run', '--config', str(CONFIG), '--data-dir', str(directory))
            if result.returncode:
                raise AssertionError(result.stderr[-4000:])
        # What nested_worker adds when it runs the child monitored (see NestedMonitorEndToEndTest).
        raw = read(cls.child / 'monitor.json')
        raw['parent_call_id'] = 'call-7'
        (cls.child / 'monitor.json').write_text(json.dumps(raw))

    def store(self):
        from rsimonitor.server import RunStore
        return RunStore(self.runs)

    def test_listed_after_its_parent(self):
        rows = self.store().list()
        self.assertEqual([row['run_id'] for row in rows], ['rest', 'rest~' + JOB])
        child = rows[1]
        self.assertEqual((child['parent_run_id'], child['parent_call_id'], child['status']), ('rest', 'call-7', 'finished'))
        self.assertNotIn('parent_call_id', rows[0])

    def test_served_under_its_monitor_id(self):
        from rsimonitor.server import SnapshotError
        store = self.store()
        snapshot = store.read('rest~' + JOB)
        self.assertEqual((snapshot['run_id'], snapshot['parent_run_id'], snapshot['parent_call_id']),
                         ('rest~' + JOB, 'rest', 'call-7'))
        self.assertTrue(store.events('rest~' + JOB, 0, None)['events'])
        for bad in ('rest~abc', f'rest~{JOB}~', f'rest~{JOB}~{JOB}', '../rest', 'rest/nested_runs', '~' + JOB, 'child'):
            with self.subTest(bad=bad):
                with self.assertRaises(SnapshotError) as caught:
                    store.read(bad)
                self.assertEqual(caught.exception.status, 404)

    def test_links_are_not_followed(self):
        from rsimonitor.server import SnapshotError
        link = self.runs / 'rest' / 'nested_runs' / ('b' * 32)
        link.symlink_to(self.child.parent, target_is_directory=True)
        self.addCleanup(link.unlink)
        store = self.store()
        self.assertNotIn('rest~' + 'b' * 32, [row['run_id'] for row in store.list()])
        with self.assertRaises(SnapshotError):
            store.read('rest~' + 'b' * 32)

    def test_a_snapshot_must_name_its_own_directory(self):
        from rsimonitor.server import SnapshotError, project_snapshot
        raw = read(self.child / 'monitor.json')
        with self.assertRaises(SnapshotError):
            project_snapshot({**raw, 'run_id': 'rest'}, 'rest~' + JOB)
        projected = project_snapshot({**raw, 'parent_call_id': 'bad id!'}, 'rest~' + JOB)
        self.assertNotIn('parent_call_id', projected)


class SharedGpuTest(unittest.TestCase):
    def test_device_key_names_the_physical_gpu(self):
        from rsicomposer.runtime.orchestration.monitor_snapshot import device_history
        from rsimonitor.server import devices_only
        devices = device_block(NVIDIA_SMI, (1,))
        key = sha256(b'GPU-8dbabfbc-e76b-196d-b0ba-92b26698cbca').hexdigest()[:16]
        self.assertEqual(devices['gpus'][0]['device_key'], key)
        self.assertEqual(device_history(devices)[0]['device_key'], key)
        self.assertEqual(devices_only(devices)['gpus'][0]['device_key'], key)
        tampered = deepcopy(devices)
        tampered['gpus'][0]['device_key'] = 'GPU-8dbabfbc'
        self.assertNotIn('device_key', devices_only(tampered)['gpus'][0])
        self.assertNotIn('device_key', device_history(tampered)[0])

    def test_runs_reading_one_gpu_at_once_are_marked(self):
        from rsimonitor.server import shared_gpus
        def row(run_id, keys, start, end):
            return {'run_id': run_id, 'started_at': f'2026-12-06T08:{start:02d}:00+00:00',
                    'updated_at': f'2026-12-06T08:{end:02d}:00+00:00',
                    'summary': {'devices': [{'index': 0, 'device_key': key} for key in keys]}}
        rows = [row('a', ['k1'], 0, 30), row('b', ['k1', 'k2'], 10, 40), row('later', ['k1'], 45, 50),
                row('other', ['k3'], 0, 50), row('a~' + JOB, ['k1'], 5, 20), {'run_id': 'broken', 'status': 'unavailable'}]
        marked = {item['run_id']: item.get('summary', {}).get('gpu_shared_with') for item in shared_gpus(rows)}
        self.assertEqual(marked, {'a': ['b'], 'b': ['a', 'a~' + JOB], 'later': None, 'other': None,
                                  'a~' + JOB: ['b'], 'broken': None})
        self.assertNotIn('gpu_shared_with', rows[0]['summary'])  # the cached rows are not changed


class NestedMonitorEndToEndTest(unittest.TestCase):
    """A monitored DRSI Self-Reflection round publishes each nested trial as its own run."""

    def test_children_of_a_monitored_run_publish_their_own_snapshots(self):
        from verification.test_reflection_pair_cli import PRESETS, fixture_items
        from verification.test_reflection_ten_cli import ModelFixture, Round, RULE_A
        config = tomllib.loads((PRESETS / "aime_reflection10.toml").read_text())
        options = config['framework']['controller']['config']
        manifest = Path(os.environ.get('REFLECTION_AIME_MANIFEST') or ROOT / options['trial_lab']['manifest']).resolve()
        if not manifest.is_file():
            self.skipTest('Set REFLECTION_AIME_MANIFEST to the prepared AIME 2024/2025 dev manifest')
        rounds = [Round(RULE_A, 12, 18, 'new')]
        options['rounds'] = 1
        options['trial_lab']['manifest'] = config['framework']['labs']['math']['config']['manifest'] = str(manifest)
        fixture = ModelFixture(config, fixture_items(manifest), rounds)
        root = Path(self.enterContext(TemporaryDirectory(prefix='rsimonitor-nested-e2e-')))
        run = root / 'runs' / 'reflect'
        config['data_dir'] = str(run)
        with HTTPServer(('127.0.0.1', 0), fixture.handler()) as server:
            config['backends']['chat']['endpoint'] = f'http://127.0.0.1:{server.server_port}/v1'
            (root / 'config.json').write_text(json.dumps(config))
            thread = Thread(target=server.serve_forever, kwargs={'poll_interval': 0.05})
            thread.start()
            try:
                process = subprocess.run([sys.executable, '-B', '-m', 'rsicomposer', 'run', '--durable', '--config', 'config.json'],
                                         cwd=root, env={**os.environ, 'PYTHONPATH': str(SRC), 'PYTHONDONTWRITEBYTECODE': '1',
                                                        'no_proxy': '127.0.0.1'}, text=True, capture_output=True, timeout=360)
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual((process.returncode, fixture.errors), (0, []), process.stderr[-3000:])
        from rsimonitor.server import RunStore
        rows = RunStore(root / 'runs').list()
        parent = read(run / 'monitor.json')
        starts = {row['call_id'] for row in parent['decisions'] if row.get('operation') == 'reflect.start'}
        children = [row for row in rows if row['run_id'].startswith('reflect~')]
        self.assertEqual(len(children), 2)  # the current-rule and revised-rule trials
        self.assertEqual({row['parent_call_id'] for row in children}, starts)
        for row in children:
            self.assertEqual((row['parent_run_id'], row['status']), ('reflect', 'finished'))
            child = read(run / 'nested_runs' / row['run_id'].split('~')[1] / 'child' / 'monitor.json')
            self.assertEqual(child['parent_run_id'], parent['engine_run_id'])
            self.assertEqual(len(child['evaluations']), 1)
        bootstrap = read(next((run / 'nested_runs').glob('*/bootstrap.json')))
        self.assertIs(bootstrap['monitor'], True)


if __name__ == '__main__':
    unittest.main()
