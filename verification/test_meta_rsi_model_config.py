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

    def test_paper_kernel_selects_the_model_driven_lab_and_controller(self):
        with TemporaryDirectory() as directory:
            method = model_config(Path(directory) / 'run', paper_kernel=True)['framework']['method']
            self.assertEqual(method['name'], 'meta_rsi')
            self.assertIs(method['config']['labs']['math']['model_driven'], True)
            self.assertIs(method['config']['controller']['paper_kernel'], True)
