"""Offline CLI regressions for the built-in DRSI baseline and prompt search."""
from collections import Counter
from hashlib import sha256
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
                requests.append(payload)
                body = json.dumps({'model': payload['model'], 'choices': [{
                    'message': {'role': 'assistant', 'content': r'\boxed{7}'}, 'finish_reason': 'stop'}]}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        with PRESET.with_name('aime_chat.toml').open('rb') as source:
            config = tomllib.load(source)
        self.assertEqual(config['roles']['actor']['model_id'], 'Qwen/Qwen3.5-9B')
        with TemporaryDirectory() as tmp, HTTPServer(('127.0.0.1', 0), ConstantActor) as server:
            root = Path(tmp)
            config['data_dir'] = str(root / 'run')
            config['backends']['solver']['endpoint'] = f'http://127.0.0.1:{server.server_port}/v1'
            config['roles']['actor'].update(model_id='constant-seven', revision='v1')
            config['framework']['method']['config']['labs']['math']['manifest'] = str(write_manifest(root))
            (root / 'config.json').write_text(json.dumps(config), encoding='utf-8')
            def cli(*args):
                process = subprocess.run([sys.executable, '-B', '-m', 'rsicomposer', *args, '--no-monitor'],
                    cwd=root, env={**os.environ, 'PYTHONPATH': str(SRC), 'no_proxy': '127.0.0.1'},
                    capture_output=True, text=True, timeout=30)
                self.assertEqual(process.returncode, 0, process.stderr)
                return json.loads(process.stdout)

            worker = Thread(target=server.serve_forever)
            worker.start()
            try:
                # Register, then evaluate on dev.
                paused = cli('run', '--config', 'config.json', '--durable', '--max-decision-steps', '2')
                self.assertEqual(paused['status'], 'step_limit')
                self.assertEqual(len(requests), len(PROBLEMS['dev']))
                memory_path = root / 'run' / 'decision_memory.json'
                history = json.loads(memory_path.read_bytes())['history']
                self.assertIn('operation', [row['kind'] for row in history])
                result = cli('resume', '--data-dir', 'run')
            finally:
                server.shutdown()
                worker.join()
            memory = json.loads(memory_path.read_bytes())
            self.assertEqual(memory['owner'], 'decision_maker')
            self.assertEqual(memory['history'][:len(history)], history)
            self.assertTrue((root / 'run' / 'experience.sqlite3').is_file())
            self.assertGreater(result['experience_records'], 0)
        self.assertEqual(result['stop_reason'], 'researcher_finished')
        selection = result['framework']['registry_selection']
        self.assertEqual(selection['framework']['method']['name'], 'drsi')
        self.assertEqual(selection['plugins'], [])

        register, dev = [e['operation_result'] for e in paused['events'] if e.get('operation_result')]
        final, = [e for e in result['events'] if e.get('phase') == 'host_finish']
        self.assertEqual(dev['data']['split'], 'dev')
        self.assertEqual(dev['data']['request']['candidate_id'], register['data']['candidate_id'])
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
        self.assertEqual(final['operation']['arguments']['candidate_id'], register['data']['candidate_id'])
        for request in requests:
            self.assertEqual(request['temperature'], 0)
            self.assertEqual(request['max_tokens'], 32_768)
            self.assertEqual(request['model'], 'constant-seven')
            self.assertNotIn('response_format', request)
            self.assertEqual([message['role'] for message in request['messages']], ['system', 'user'])
        systems = {request['messages'][0]['content'] for request in requests}
        self.assertEqual(len(systems), 1)
        self.assertTrue(systems.pop().startswith(instruction + '\n\n'))
        for split, batch in [('dev', requests[:3]), ('test', requests[3:])]:
            self.assertCountEqual([request['messages'][-1]['content'] for request in batch],
                                  [q for q, _ in PROBLEMS[split]])


class PromptSearchTest(unittest.TestCase):
    def test_twenty_round_horizon(self):
        from rsicomposer.algorithms.drsi.search import PromptSearchController

        for name, unlock in [('fixed20', 'fixed'), ('open20', 'always')]:
            with self.subTest(preset=name):
                with PRESET.with_name(f'aime_2024_2025_{name}.toml').open('rb') as source:
                    config = tomllib.load(source)
                controller = config['framework']['method']['config']['controller']
                self.assertEqual((controller['rounds'], controller['unlock']), (20, unlock))
                PromptSearchController.validate_config({**controller, 'patience': 20, 'unlock_round': 20})
                for field in ('rounds', 'patience', 'unlock_round'):
                    with self.assertRaises(ValueError):
                        PromptSearchController.validate_config({**controller, field: 101})

    def test_unlock_schedules_keep_the_measured_seed_when_model_proposals_are_invalid(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = write_manifest(root)
            with PRESET.with_name('aime_search.toml').open('rb') as source:
                cfg = tomllib.load(source)
            cfg['backends'] = {'chat': {'kind': 'mock'}}
            options = cfg['framework']['method']['config']
            options['labs']['math']['manifest'] = str(manifest)
            for mode, expected in (('fixed', [False, False, False]), ('always', [True, True, True]),
                                   ('scheduled', [False, True, True]), ('adaptive', [False, False, True])):
                with self.subTest(mode=mode):
                    cfg['data_dir'] = str(root / mode)
                    options['controller'].update(unlock=mode, patience=2, unlock_round=2)
                    (root / 'launch.json').write_text(json.dumps(cfg))
                    proc = subprocess.run([sys.executable, '-B', '-m', 'rsicomposer', 'run',
                        '--config', 'launch.json', '--no-monitor'], cwd=root, env={**os.environ, 'PYTHONPATH': str(SRC)},
                        capture_output=True, text=True, timeout=30)
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    result = json.loads(proc.stdout)
                    report = result['controller_report']
                    self.assertEqual(result['status'], 'finished')
                    self.assertEqual([row['unlocked'] for row in report['rounds']], expected)
                    self.assertFalse(any(row['rule_adopted'] for row in report['rounds']))
                    self.assertTrue(report['development']['simulated'])
                    self.assertEqual(report['development'], report['baseline'])
                    self.assertEqual(report['selection']['evaluation_call_id'], report['baseline']['call_id'])
                    self.assertEqual(report['selection']['candidate_id'], report['baseline']['candidate_id'])
                    final, = [event for event in result['events'] if event.get('phase') == 'host_finish']
                    self.assertEqual(final['operation']['arguments']['candidate_id'], report['selection']['candidate_id'])

    def test_adaptive_rule_trial_survives_resume_and_seals_only_the_winner(self):
        # Local model doubles serve proposals and arithmetic answers; the real Lab grades every call.
        stalled = 'First estimate the answer.'
        control = 'Try a direct calculation.'
        winner = 'Identify the operation and verify it arithmetically.'
        new_rule = 'Ask the solver to calculate and verify the relevant operation.'
        proposals = iter((stalled, stalled, control, winner))
        research_requests, actor_requests, request_settings = [], [], []

        def reply(payload):
            system, user = (message['content'] for message in payload['messages'])
            request_settings.append((payload['model'], payload['max_tokens']))
            if system.startswith(('DRSI solver proposal', 'DRSI rule proposal')):
                research_requests.append((system, user))
                if system.startswith('DRSI rule proposal'):
                    return json.dumps({'rule': new_rule})
                return json.dumps({'instruction': next(proposals)})
            instruction = system.split('\n\n', 1)[0]
            actor_requests.append((instruction, user))
            answer = 7
            if instruction == winner:
                nums = [int(value) for value in re.findall(r'\d+', user)]
                if 'plus' in user:
                    answer = sum(nums)
                elif 'minus' in user:
                    answer = nums[0] - nums[1]
                elif 'twice' in user:
                    answer = 2 * nums[0]
                elif 'divided by' in user:
                    answer = nums[0] // nums[1]
            return rf'\boxed{{{answer}}}'

        class LocalModels(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                body = json.dumps({'model': payload['model'], 'choices': [{'finish_reason': 'stop',
                    'message': {'role': 'assistant', 'content': reply(payload)}}]}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        with TemporaryDirectory() as tmp, HTTPServer(('127.0.0.1', 0), LocalModels) as server:
            root = Path(tmp)
            with PRESET.with_name('aime_search.toml').open('rb') as source:
                config = tomllib.load(source)
            config['data_dir'] = str(root / 'run')
            config['backends']['chat']['endpoint'] = f'http://127.0.0.1:{server.server_port}/v1'
            self.assertEqual(config['roles']['actor'], config['roles']['decision_maker'])
            options = config['framework']['method']['config']
            options['controller'].update(rounds=2, patience=1)
            options['labs']['math']['manifest'] = str(write_manifest(root))
            (root / 'launch.json').write_text(json.dumps(config))

            def cli(*args):
                proc = subprocess.run([sys.executable, '-B', '-m', 'rsicomposer', *args],
                    cwd=root, env={**os.environ, 'PYTHONPATH': str(SRC), 'no_proxy': '127.0.0.1'},
                    text=True, capture_output=True, timeout=45)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                return json.loads(proc.stdout)

            worker = Thread(target=server.serve_forever)
            worker.start()
            try:
                paused = cli('run', '--config', 'launch.json', '--durable', '--max-decision-steps', '2')
                self.assertEqual(paused['status'], 'step_limit')
                self.assertFalse(any(question in dict(PROBLEMS['test']) for _, question in actor_requests))
                result = cli('resume', '--data-dir', 'run')
                monitor = json.loads((root / 'run' / 'monitor.json').read_text())
            finally:
                server.shutdown()
                worker.join()

        self.assertEqual(result['status'], 'finished')
        report = result['controller_report']
        self.assertEqual(report['mode'], 'prompt_search')
        self.assertEqual(report['solver_instruction'], winner)
        self.assertEqual(report['mutation_rule'], new_rule)
        self.assertEqual([row['unlocked'] for row in report['rounds']], [False, True])
        self.assertEqual([row['rule_adopted'] for row in report['rounds']], [False, True])
        self.assertEqual(report['development']['accuracy'], 1.0)
        self.assertEqual(report['development']['count'], len(PROBLEMS['dev']))
        self.assertEqual(len(research_requests), 5)
        self.assertEqual(set(request_settings), {('Qwen/Qwen3.5-9B', 32_768)})
        first_request = json.loads(research_requests[0][1])
        history = first_request['development_history']
        measured_seed = report['rounds'][0]['incumbent_before']
        self.assertEqual(first_request['task_description'], options['controller']['task_description'])
        self.assertEqual(first_request['metric'], {'name': 'accuracy', 'direction': 'maximize'})
        self.assertEqual(first_request['incumbent'], options['controller']['initial_instruction'])
        self.assertEqual(measured_seed['score'], measured_seed['accuracy'])
        self.assertEqual(history, [{key: measured_seed[key] for key in ('instruction', 'score', 'count', 'simulated')}])
        for _, prompt in research_requests:
            self.assertFalse(any(question in prompt for question, _ in PROBLEMS['test']))
        dev_counts = Counter(instruction for instruction, question in actor_requests if question in dict(PROBLEMS['dev']))
        self.assertEqual(len(dev_counts), 4)  # seed, one distinct stalled proposal, control, winning challenger
        self.assertEqual(set(dev_counts.values()), {len(PROBLEMS['dev'])})
        self.assertEqual([(instruction, q) for instruction, q in actor_requests if q in dict(PROBLEMS['test'])],
                         [(winner, q) for q, _ in PROBLEMS['test']])
        final, = [event for event in result['events'] if event.get('phase') == 'host_finish']
        self.assertEqual(final['operation']['arguments']['candidate_id'], report['selection']['candidate_id'])
        self.assertEqual(report['selection']['evaluation_call_id'], report['rounds'][1]['challenger']['call_id'])
        self.assertEqual(final['receipt']['data']['quality_metrics']['accuracy'], 1.0)
        # The Monitor shows each measured solver as a version with its evaluation and the round decisions.
        first, second = report['rounds']
        seed = first['incumbent_before']
        self.assertEqual({row['version_id']: (row['label'], row['round'], row.get('parent_ids'), row['evaluation_ids'])
                          for row in monitor['versions']}, {
            seed['candidate_id']: ('Baseline', 0, [], [seed['call_id']]),
            **{arm['candidate_id']: (f'Round {number} {name}', number, [seed['candidate_id']], [arm['call_id']])
               for number, name, arm in ((1, 'control', first['control']), (2, 'control', second['control']),
                                         (2, 'challenger', second['challenger']))}})
        chosen = second['challenger']['candidate_id']
        self.assertEqual([(row['version_id'], row['step'], row['action']) for row in monitor['version_selections']],
                         [(seed['candidate_id'], 0, 'kept'), (seed['candidate_id'], 1, 'kept'),
                          (chosen, 2, 'applied'), (chosen, 2, 'selected')])


if __name__ == '__main__':
    unittest.main()
