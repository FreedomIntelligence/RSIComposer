"""Exercise a rule win and a tie through the CLI, child processes and Host adoption."""
from collections import Counter
from hashlib import sha256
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
import unittest

ROOT = Path(__file__).resolve().parents[1]
DRSI = ROOT / 'src' / 'rsicomposer' / 'algorithms' / 'drsi'
PRESETS = DRSI / 'configs'
OLD = 'Verify the arithmetic in the fixture.'
NEW = 'Check each arithmetic result in the fixture.'
RULE = 'Add a second arithmetic check to the solver instruction.'


def load(path):
    return json.loads(path.read_bytes())


def fixture_items(manifest):
    digest = sha256(manifest.read_bytes()).hexdigest()
    if digest != 'e44484739311cf35c5547c6237845b043fe362c97bf3fb9e082cb527b8bb15ec':
        raise ValueError('Integration fixture needs the pinned AIME development manifest')
    items = {}
    for cohort in load(manifest)['splits']['dev']:
        data = (manifest.parent / cohort['file']).read_bytes()
        if sha256(data).hexdigest() != cohort['sha256']:
            raise ValueError('Unexpected AIME fixture cohort')
        for line in data.splitlines():
            item = json.loads(line)
            items[item['prompt']] = (len(items) + 1, int(item['answer']))
    return items


class ReflectionPairCLITest(unittest.TestCase):
    def run_pair(self, *, new_correct):
        with (PRESETS / 'aime_reflection_pair.toml').open('rb') as config_file:
            config = tomllib.load(config_file)
        options = config['framework']['controller']['config']
        seed = options['initial_instruction']
        calls = []
        manifest = Path(os.environ.get('REFLECTION_AIME_MANIFEST', options['trial_lab']['manifest'])).resolve()
        if not manifest.is_file():
            self.skipTest('Set REFLECTION_AIME_MANIFEST to the prepared AIME 2024/2025 manifest')
        items = fixture_items(manifest)
        self.assertEqual(len(items), 60)

        class Fixture(BaseHTTPRequestHandler):
            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                system, prompt = (m['content'] for m in request['messages'])
                label = system.splitlines()[0]
                if label == 'DRSI rule proposal':
                    content = json.dumps({'rule': RULE})
                elif label == 'DRSI solver proposal':
                    rule = json.loads(prompt)['mutation_rule']
                    content = json.dumps({'instruction': NEW if rule == RULE else OLD})
                else:
                    index, answer = items[prompt]
                    cutoff = {seed: 6, OLD: 18, NEW: new_correct}[label]
                    content = r'\boxed{' + str(answer if index <= cutoff else (answer + 1) % 1000) + '}'
                calls.append((label, prompt, request['temperature'], request['max_tokens']))
                reply = {'id': f'fixture-{len(calls)}', 'model': request['model'],
                         'model_revision': config['roles']['actor']['revision'],
                         'usage': {'prompt_tokens': 10, 'completion_tokens': 8, 'total_tokens': 18},
                         'choices': [{'message': {'role': 'assistant', 'content': content}, 'finish_reason': 'stop'}]}
                body = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        with TemporaryDirectory() as temp, HTTPServer(('127.0.0.1', 0), Fixture) as server:
            root = Path(temp)
            options['trial_lab']['manifest'] = str(manifest)
            config['framework']['labs']['math']['config']['manifest'] = str(manifest)
            config['backends']['chat']['endpoint'] = f'http://127.0.0.1:{server.server_port}/v1'
            run = root / 'run'
            config['data_dir'] = str(run)
            (root / 'config.json').write_text(json.dumps(config))
            server_thread = Thread(target=server.serve_forever)
            server_thread.start()
            try:
                process = subprocess.run([sys.executable, '-B', '-m', 'rsicomposer', 'run', '--durable',
                                          '--config', 'config.json'],
                                         cwd=root, env={**os.environ, 'PYTHONPATH': str(ROOT/'src'),
                                                        'PYTHONDONTWRITEBYTECODE': '1', 'no_proxy': '127.0.0.1'},
                                         text=True, capture_output=True, timeout=115)
            finally:
                server.shutdown()
                server_thread.join()
            def diagnostics():
                logs = []
                for path in sorted((run/'nested_runs').glob('*/worker.log')):
                    logs.append(path.read_text()[-1500:])
                return f'{process.stderr[-2800:]}\n{process.stdout[-1800:]}\n' + '\n'.join(logs)
            self.assertEqual(process.returncode, 0, diagnostics())
            result = load(run/'result.json')
            self.assertEqual(result['status'], 'finished', diagnostics())
            self.assertTrue(result['shutdown_complete'])
            self.assertEqual(Counter(label for label, *_ in calls),
                             {seed: 60, OLD: 60, NEW: 60, 'DRSI rule proposal': 1, 'DRSI solver proposal': 2},
                             (result.get('controller_report'), diagnostics()))
            histories = []
            for label, payload, temperature, cap in calls:
                self.assertEqual(cap, 32768)
                if label in (seed, OLD, NEW):
                    self.assertEqual(temperature, 0)
                else:
                    self.assertEqual(temperature, 0.7)
                    prompt = json.loads(payload)
                    self.assertEqual(prompt['incumbent'], seed)
                    histories.append(prompt['development_history'])
            self.assertEqual(histories, [[{'instruction': seed, 'score': 6/60, 'count': 60, 'simulated': False}]] * 3)
            children = list((run/'nested_runs').glob('*/worker_result.json'))
            self.assertEqual(len(children), 2, diagnostics())
            for path in children:
                outcome = load(path)
                self.assertEqual(outcome['status'], 'succeeded')
                self.assertEqual(outcome['validation']['allocated_budget'], options['trial_budget'])
                self.assertTrue(outcome['validation']['shutdown_complete'])
                self.assertEqual(set(load(path.parent/'child/module_assembly.json')['lab_profiles']), {'math'})
            with sqlite3.connect((run/'experience.sqlite3').as_uri()+'?mode=ro', uri=True) as db:
                events = [json.loads(record)['details']['event'] for record, in
                          db.execute("select payload from experience where kind = 'controller_event'")]
            self.assertEqual(sum(e['kind']=='controller_adopted' for e in events), int(new_correct > 18))
            report = result['controller_report']
            expected = 'new' if new_correct > 18 else 'old'
            self.assertEqual(report['comparison']['winner'], expected)
            self.assertEqual(report['selection']['origin'], expected)
            arm = report['arms'][expected]
            self.assertEqual(report['selection']['run_id'], arm['terminal']['child_run_id'])
            self.assertEqual(report['selection']['evaluation_call_id'], arm['development']['call_id'])
            self.assertEqual(report['selection']['score'], max(new_correct, 18)/60)
            self.assertEqual(report['current_rule'], arm['config']['rule'])
            self.assertEqual(report['current_solver'], arm['development']['instruction'])
            if expected == 'new':
                self.assertEqual(report['adoption']['candidate_ref'], arm['candidate_ref'])
                self.assertEqual(report['adoption']['status'], 'adopted')
            else:
                self.assertEqual(report['adoption']['status'], 'not_requested')
            # The parent's Monitor shows what each nested trial measured, linked to its solver.
            monitor = load(run/'monitor.json')
            arms = {key: report['arms'][key]['development'] for key in ('old', 'new')}
            self.assertEqual({row['evaluation_id']: (row['split'], row['metrics']['accuracy'])
                              for row in monitor['evaluations']},
                             {report['baseline']['call_id']: ('dev', 6/60), arms['old']['call_id']: ('dev', 18/60),
                              arms['new']['call_id']: ('dev', new_correct/60)})
            versions = {row['version_id']: (row['label'], row['evaluation_ids']) for row in monitor['versions']}
            self.assertEqual(versions, {
                report['baseline']['candidate_id']: ('Baseline', [report['baseline']['call_id']]),
                arms['old']['candidate_id']: ('Round 1 current rule', [arms['old']['call_id']]),
                arms['new']['candidate_id']: ('Round 1 revised rule', [arms['new']['call_id']])})
            self.assertEqual([(row['version_id'], row['step'], row['action']) for row in monitor['version_selections']],
                             [(report['selection']['candidate_id'], 1, 'applied')])

    def test_adopt_the_validated_challenger(self):
        self.run_pair(new_correct=36)

    def test_retain_the_rule_on_equal_scores(self):
        self.run_pair(new_correct=18)
