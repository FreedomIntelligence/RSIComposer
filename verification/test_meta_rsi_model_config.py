"""The AIME config emitter names the one MetaRSI method and selects the model-driven mode."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from rsicomposer.algorithms.meta_rsi import aime_run_config


SRC = Path(__file__).resolve().parents[1] / 'src'
MANIFEST = SRC / 'rsicomposer/algorithms/meta_rsi/configs/cpu/data/manifest.json'
ROLES = {'train': 'train', 'search': 'search', 'validation': 'validation'}


def model_config(run, *, paper_kernel=False):
    options = {'controller': {'order': ['data', 'model', 'harness'], 'campaign': {'track': 'adaptive'}},
               'labs': {'math': {'manifest': str(MANIFEST), 'split_roles': ROLES, 'aime': {}}, 'reflect': {}}}
    return aime_run_config.model_driven_config({
        'objective': 'Validate target-driven MetaRSI mechanisms on historical development only',
        'data_dir': str(run), 'framework': {
        'method': {'name': 'meta_rsi', 'config': options}}}, paper_kernel=paper_kernel)


class ModelDrivenConfigTest(unittest.TestCase):
    def test_emitted_config_names_the_one_method_and_runs(self):
        with TemporaryDirectory() as directory:
            run, path = Path(directory) / 'run', Path(directory) / 'launch.json'
            launch = model_config(run)
            self.assertEqual(launch['framework']['method']['name'], 'meta_rsi')
            path.write_text(json.dumps(launch))
            proc = subprocess.run([sys.executable, '-B', '-m', 'rsicomposer', 'run', '--config', str(path),
                '--durable', '--no-monitor', '--max-decision-steps', '1'], cwd=directory, capture_output=True,
                text=True, env={**os.environ, 'PYTHONPATH': str(SRC)}, timeout=45)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)['status'], 'step_limit')

    def test_cli_explains_runs_and_resumes_both_model_driven_modes_from_the_run_config(self):
        role = {'backend_id': 'math_engine', 'model_id': 'meta-rsi-arithmetic-fixture-v1', 'revision': 'base'}
        for paper_kernel in (False, True):
            with self.subTest(paper_kernel=paper_kernel), TemporaryDirectory() as directory:
                run, path = Path(directory) / 'run', Path(directory) / 'launch.json'
                launch = model_config(run, paper_kernel=paper_kernel)
                # The emitter declares the backend the Math Lab serves and binds the decision model to it.
                self.assertEqual((launch['backends'], launch['roles']),
                                 ({'math_engine': {'kind': 'lab'}}, {'decision_maker': role}))
                path.write_text(json.dumps(launch))

                def cli(*options):
                    done = subprocess.run([sys.executable, '-B', '-m', 'rsicomposer', *options], cwd=directory,
                                          capture_output=True, text=True, env={**os.environ, 'PYTHONPATH': str(SRC)},
                                          timeout=120)
                    self.assertEqual(done.returncode, 0, done.stderr)
                    return done.stdout

                self.assertEqual(json.loads(cli('explain', '--config', str(path)))['validation'], 'configuration_only')
                self.assertFalse(run.exists())
                # Seed, baseline and diagnosis; the first decision call is made after the resume.
                cli('run', '--config', str(path), '--durable', '--no-monitor', '--max-decision-steps', '3')
                self.assertEqual(json.loads((run / 'result.json').read_text())['status'], 'step_limit')
                self.assertFalse((run / 'model_accounts').exists())
                cli('resume', '--data-dir', str(run), '--no-monitor')
                result = json.loads((run / 'result.json').read_text())
                report = result['controller_report']
                self.assertEqual((result['status'], report['status']), ('finished', 'done'))
                # The arithmetic fixture cannot author a decision: the Controller called it for the route and for
                # the scheduler review, rejected both replies and kept the seed. No adapter was trained or admitted.
                self.assertEqual([(row['phase'], row['actor_candidate_id'], row['model'], row['outcome'])
                                  for row in report['policy_decisions']], [
                    (phase, report['initial'], role, {'accepted': False, 'reason': 'invalid_json'})
                    for phase in ('model_route', 'model_meta')])
                self.assertEqual((report['selected'], report['attempts'], report['admitted_models']),
                                 (report['initial'], [], []))
                # Both calls went through the host model service as the Controller's.
                account, = (run / 'model_accounts').iterdir()
                requests, responses = ([json.loads(line) for line in (account / name).read_text().splitlines()]
                                       for name in ('model_requests.jsonl', 'model_responses.jsonl'))
                self.assertEqual([(row['component'], row['request']['role'], row['request']['model'])
                                  for row in requests], [('controller', 'decision_maker', role)] * 2)
                self.assertEqual([(row['response']['text'], row['response']['simulated']) for row in responses],
                                 [('Unsupported fixture question.', True)] * 2)

    def test_paper_kernel_selects_the_model_driven_lab_and_controller(self):
        with TemporaryDirectory() as directory:
            method = model_config(Path(directory) / 'run', paper_kernel=True)['framework']['method']
            self.assertEqual(method['name'], 'meta_rsi')
            self.assertIs(method['config']['labs']['math']['model_driven'], True)
            self.assertIs(method['config']['controller']['paper_kernel'], True)
