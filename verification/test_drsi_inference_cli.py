"""Exercise a settings-only change through HTTP, durable resume and final selection."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import tomllib
import unittest

from verification.test_drsi import PRESET, PROBLEMS, SRC, write_manifest


class InferenceSearchCLITest(unittest.TestCase):
    def test_same_instruction_two_decoders(self):
        with PRESET.with_name('aime_2024_2025_inference20.toml').open('rb') as f:
            config = tomllib.load(f)
        options = config['framework']['method']['config']
        instruction = options['controller']['initial_instruction']
        initial = {'temperature': 0.0, 'top_p': 1.0, 'enable_thinking': False, 'max_output_tokens': 32768}
        changed = {'temperature': 0.6, 'top_p': 0.9, 'enable_thinking': True, 'max_output_tokens': 512}
        rule = 'Try a different decoding configuration for the same instruction.'
        proposals = iter([{'rule': rule}, {'instruction': instruction, 'inference_settings': initial},
                          {'instruction': instruction, 'inference_settings': changed}])
        actor_requests, proposer_requests = [], []

        class Models(BaseHTTPRequestHandler):
            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if request['model'] == 'fixture-proposer':
                    proposer_requests.append(request)
                    message = {'role': 'assistant', 'content': json.dumps(next(proposals))}
                else:
                    actor_requests.append(request)
                    question = request['messages'][-1]['content']
                    numbers = [int(n) for n in re.findall('[0-9]+', question)]
                    answer = 7
                    if request['chat_template_kwargs']['enable_thinking']:
                        if 'twice' in question:
                            answer = 2 * numbers[0]
                        elif 'plus' in question:
                            answer = sum(numbers)
                        elif 'minus' in question:
                            answer = numbers[0] - numbers[1]
                        elif 'divided by' in question:
                            answer = numbers[0] // numbers[1]
                    message = {'role': 'assistant', 'content': r'\boxed{' + str(answer) + '}'}
                    if request['chat_template_kwargs']['enable_thinking']:
                        message['reasoning'] = 'Internal fixture text.'
                body = json.dumps({'model': request['model'], 'choices': [{'message': message, 'finish_reason': 'stop'}]}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        with TemporaryDirectory() as tmp, HTTPServer(('127.0.0.1', 0), Models) as server:
            temp = Path(tmp)
            config['roles']['actor'].update(model_id='fixture-actor', revision='v1')
            config['roles']['decision_maker'].update(model_id='fixture-proposer', revision='v1')
            config['backends']['chat']['endpoint'] = f'http://127.0.0.1:{server.server_port}/v1'
            config['data_dir'] = str(temp / 'run')
            options['controller']['rounds'] = 1
            options['labs']['math'].update(manifest=str(write_manifest(temp)), split_roles={'dev': 'dev', 'test': 'sealed'})
            (temp / 'config.json').write_text(json.dumps(config))

            def cli(*args):
                process = subprocess.run([sys.executable, '-B', '-m', 'rsicomposer', *args, '--no-monitor'],
                                         cwd=temp, env={**os.environ, 'PYTHONPATH': str(SRC), 'no_proxy': '127.0.0.1'},
                                         text=True, capture_output=True, timeout=45)
                self.assertEqual(process.returncode, 0, process.stderr)
                return json.loads(process.stdout)

            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                paused = cli('run', '--config', 'config.json', '--durable', '--max-decision-steps', '2')
                self.assertEqual(paused['status'], 'step_limit')
                result = cli('resume', '--data-dir', 'run')
            finally:
                server.shutdown()
                thread.join()

            report = result['controller_report']
            self.assertEqual((result['status'], report['mode']), ('finished', 'inference_search'))
            trial, = report['rounds']
            self.assertEqual((trial['control']['status'], trial['winner'], trial['rule_adopted']), ('reused', 'challenger', True))
            self.assertEqual(report['solver_instruction'], instruction)
            self.assertEqual(report['inference_settings'], changed)
            self.assertEqual(report['selection']['evaluation_call_id'], trial['challenger']['call_id'])
            self.assertEqual(len(proposer_requests), 3)
            self.assertTrue(all(p['temperature'] == 0.7 and p['max_tokens'] == 32768 for p in proposer_requests))
            self.assertEqual(len(actor_requests), 2*len(PROBLEMS['dev']) + len(PROBLEMS['test']))
            expected = [initial]*len(PROBLEMS['dev']) + [changed]*(len(PROBLEMS['dev']) + len(PROBLEMS['test']))
            for wire, settings in zip(actor_requests, expected, strict=True):
                self.assertEqual((wire['temperature'], wire['top_p'], wire['max_tokens'], wire['chat_template_kwargs']),
                                 (settings['temperature'], settings['top_p'], settings['max_output_tokens'],
                                  {'enable_thinking': settings['enable_thinking']}))
                if settings == changed:
                    self.assertIs(type(wire['seed']), int)
            final, = [e for e in result['events'] if e.get('phase') == 'host_finish']
            self.assertEqual(final['operation']['arguments']['candidate_id'], report['selection']['candidate_id'])
            self.assertEqual(final['receipt']['data']['quality_metrics']['accuracy'], 1.0)
            events = [*paused['events'], *result['events']]
            dev = next(e['operation_result'] for e in events if
                       (e.get('operation_result') or {}).get('call_id') == trial['challenger']['call_id'])
            artifact, = dev['artifacts']
            trace = json.loads((temp/'run'/'artifacts'/artifact['artifact_id']/'data').read_bytes())
            self.assertEqual(trace['candidate'], {'instruction': instruction, 'inference_settings': changed})
            self.assertTrue(all('Internal fixture text' not in row['completion'] for row in trace['records']))
