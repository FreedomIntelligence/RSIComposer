"""Offline CLI regression for the built-in DRSI static baseline."""
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import tomllib
import unittest


SRC = Path(__file__).resolve().parents[1] / 'src'
PRESET = SRC / 'rsicomposer/algorithms/drsi/configs/aime.toml'
PROBLEMS = {
    'dev': [('What is 3 plus 4?', 7), ('What is 6 minus 2?', 4), ('What is twice 6?', 12)],
    'test': [('What is 21 divided by 3?', 7), ('What is 9 plus 1?', 10)],
}


def write_manifest(directory):
    splits = {}
    for split, problems in PROBLEMS.items():
        rows = [{'id': f'{split}-{i}', 'prompt': prompt, 'answer': answer}
                for i, (prompt, answer) in enumerate(problems)]
        data = ''.join(json.dumps(row) + '\n' for row in rows).encode()
        source = directory / f'{split}.jsonl'
        source.write_bytes(data)
        splits[split] = {'file': source.name, 'count': len(rows), 'sha256': sha256(data).hexdigest(),
                         'verifier': {'name': 'competition_integer', 'maximum': 999}}
    manifest = directory / 'manifest.json'
    manifest.write_text(json.dumps({'schema_version': 1, 'splits': splits}), encoding='utf-8')
    return manifest


class DRSITest(unittest.TestCase):
    def test_native_run_scores_dev_once_and_seals_the_same_solver(self):
        requests = []

        class ConstantActor(BaseHTTPRequestHandler):
            def do_POST(self):
                if self.path != '/v1/chat/completions':
                    self.send_error(404)
                    return
                payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                requests.append(payload['messages'])
                body = json.dumps({'model': payload['model'], 'choices': [{
                    'message': {'role': 'assistant', 'content': r'\boxed{7}'}, 'finish_reason': 'stop'}]}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        with PRESET.open('rb') as source:
            config = tomllib.load(source)
        with TemporaryDirectory() as tmp, HTTPServer(('127.0.0.1', 0), ConstantActor) as server:
            root = Path(tmp)
            config['data_dir'] = str(root / 'run')
            config['backends'] = {'local': {'kind': 'chat_completions', 'json_mode': False,
                                            'endpoint': f'http://127.0.0.1:{server.server_port}/v1'}}
            config['roles'] = {'actor': {'backend_id': 'local', 'model_id': 'constant-seven', 'revision': 'v1'}}
            config['framework']['method']['config']['labs']['math']['manifest'] = str(write_manifest(root))
            (root / 'config.json').write_text(json.dumps(config), encoding='utf-8')
            worker = Thread(target=server.serve_forever)
            worker.start()
            try:
                outcome = subprocess.run(
                    [sys.executable, '-B', '-m', 'rsicomposer', 'run', '--config', 'config.json', '--no-monitor'],
                    cwd=root, env={**os.environ, 'PYTHONPATH': str(SRC), 'no_proxy': '127.0.0.1'},
                    capture_output=True, text=True, timeout=30)
            finally:
                server.shutdown()
                worker.join()
        self.assertEqual(outcome.returncode, 0, outcome.stderr)
        result = json.loads(outcome.stdout)
        self.assertEqual(result['stop_reason'], 'researcher_finished')
        selection = result['framework']['registry_selection']
        self.assertEqual(selection['framework']['method']['name'], 'drsi')
        self.assertEqual(selection['plugins'], [])

        dev, = [e['operation_result'] for e in result['events'] if e.get('operation_result')]
        final, = [e for e in result['events'] if e.get('phase') == 'host_finish']
        self.assertEqual(dev['data']['split'], 'dev')
        self.assertEqual(final['operation']['name'], 'math.evaluate')
        self.assertEqual(final['operation']['arguments']['split'], 'test')
        for receipt, count, accuracy in [(dev, 3, 1 / 3), (final['receipt'], 2, 1 / 2)]:
            self.assertEqual(receipt['status'], 'completed')
            self.assertIs(receipt['simulated'], False)
            self.assertEqual(receipt['data']['count'], count)
            self.assertEqual(receipt['data']['quality_metrics']['accuracy'], accuracy)

        report = result['controller_report']
        instruction = report['solver_instruction']
        self.assertTrue(instruction.strip())
        self.assertEqual(report['development']['call_id'], dev['call_id'])
        self.assertEqual(final['operation']['arguments']['instruction'], instruction)
        for messages in requests:
            self.assertEqual([message['role'] for message in messages], ['system', 'user'])
        systems = {messages[0]['content'] for messages in requests}
        self.assertEqual(len(systems), 1)
        self.assertTrue(systems.pop().startswith(instruction + '\n\n'))
        for split, batch in [('dev', requests[:3]), ('test', requests[3:])]:
            self.assertCountEqual([messages[-1]['content'] for messages in batch], [q for q, _ in PROBLEMS[split]])


if __name__ == '__main__':
    unittest.main()
