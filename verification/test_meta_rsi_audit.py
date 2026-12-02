"""Check the model-driven AIME audit against the launch name and operation mode."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from rsicomposer.algorithms.meta_rsi import aime_model_loop_audit as model_audit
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


class AimeMethodAuditTest(unittest.TestCase):
    def test_terminal_and_committed_reports_keep_the_selected_name(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'launch.json'
            for name in ('meta_rsi',):
                with self.subTest(name=name):
                    run = Path(directory) / name
                    launch = model_config(run)
                    method = launch['framework']['method']
                    self.assertEqual(method['name'], name)
                    path.write_text(json.dumps(launch))
                    proc = subprocess.run([sys.executable, '-B', '-m', 'rsicomposer', 'run', '--config', str(path),
                        '--durable', '--no-monitor', '--max-decision-steps', '1'], cwd=directory, capture_output=True,
                        text=True, env={**os.environ, 'PYTHONPATH': str(SRC)}, timeout=45)
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    self.assertEqual(model_audit.report(run, path)['provenance']['method'], name)
                    self.assertEqual(model_audit.report_progress(run, path)['committed']['provenance']['method'], name)
                    changed = deepcopy(launch)
                    changed['framework']['method']['config']['labs']['math']['max_concurrent'] = 2
                    method['name'] = 'meta_rsi_model'
                    for mismatch, reason in ((changed, 'launch name and config'), (launch, 'model-driven MetaRSI')):
                        path.write_text(json.dumps(mismatch))
                        for audit in (model_audit.report, model_audit.report_progress):
                            with self.assertRaisesRegex(ValueError, reason):
                                audit(run, path)

    def test_model_mode_and_development_only_gates(self):
        with TemporaryDirectory() as directory:
            run = Path(directory) / 'run'
            path = Path(directory) / 'launch.json'
            launch = model_config(run, paper_kernel=True)
            run.mkdir()
            method = launch['framework']['method']
            lab = method['config']['labs']['math']
            self.assertEqual(method['name'], 'meta_rsi')
            self.assertIs(lab['model_driven'], True)
            self.assertIs(method['config']['controller']['paper_kernel'], True)
            path.write_text(json.dumps(launch))
            self.assertIsNone(model_audit.report_progress(run, path)['committed'])
            for name, mode in (('meta_rsi', False), ('meta_rsi', 1), ('meta_rsi_model', True), ('other', True)):
                with self.subTest(name=name, mode=mode):
                    method['name'], lab['model_driven'] = name, mode
                    path.write_text(json.dumps(launch))
                    with self.assertRaisesRegex(ValueError, 'model-driven MetaRSI'):
                        model_audit.report_progress(run, path)
            method['name'], lab['model_driven'] = 'meta_rsi', True
            lab['split_roles']['test'] = 'test'
            path.write_text(json.dumps(launch))
            with self.assertRaisesRegex(ValueError, 'development-only'):
                model_audit.report_progress(run, path)
