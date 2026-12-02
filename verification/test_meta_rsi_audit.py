"""Check AIME report identity across the unified and historical model selectors."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from rsicomposer.algorithms.meta_rsi import aime_model_loop_audit as model_audit
from rsicomposer.algorithms.meta_rsi import aime_model_stage, aime_run_config, aime_wide_loop_audit
from rsicomposer.algorithms.meta_rsi.campaign import campaign_config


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
            for name, other in (('meta_rsi', 'meta_rsi_model'), ('meta_rsi_model', 'meta_rsi')):
                with self.subTest(name=name):
                    run = Path(directory) / name
                    launch = model_config(run)
                    method = launch['framework']['method']
                    self.assertEqual(method['name'], 'meta_rsi')
                    method['name'] = name
                    path.write_text(json.dumps(launch))
                    proc = subprocess.run([sys.executable, '-B', '-m', 'rsicomposer', 'run', '--config', str(path),
                        '--durable', '--no-monitor', '--max-decision-steps', '1'], cwd=directory, capture_output=True,
                        text=True, env={**os.environ, 'PYTHONPATH': str(SRC)}, timeout=45)
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    self.assertEqual(model_audit.report(run, path)['provenance']['method'], name)
                    self.assertEqual(model_audit.report_progress(run, path)['committed']['provenance']['method'], name)
                    changed = deepcopy(launch)
                    changed['framework']['method']['config']['labs']['math']['max_concurrent'] = 2
                    method['name'] = other
                    for mismatch in (launch, changed):
                        path.write_text(json.dumps(mismatch))
                        for audit in (model_audit.report, model_audit.report_progress):
                            with self.assertRaisesRegex(ValueError, 'launch name and config'):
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
            with self.assertRaisesRegex(ValueError, 'rule-driven'):
                aime_wide_loop_audit.report_progress(run, path)
            for name, mode in (('meta_rsi', False), ('meta_rsi', 1), ('meta_rsi_model', False), ('other', True)):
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

    def test_model_stage_accepts_only_the_rule_campaign_as_its_source(self):
        wide = {key: 'a' * 64 for key in ('bootstrap_sha256', 'checkpoint_sha256', 'aggregate_sha256')}
        parent = {'engine': 'transformers', 'aime': {'data_policy': 'affine'}, 'model_options': {'seed': 23},
                  'wide_loop': wide, 'split_roles': ROLES}
        child = {**parent, 'split_roles': {**ROLES, 'search': 'meta_search', 'validation': 'meta_validation'}}
        method = {'method': 'meta_rsi', 'config': {'controller': {'trial_lab': child, 'campaign': {}},
                                                   'labs': {'math': parent, 'reflect': {}}}}
        seed, candidate = ('metarsi-' + char * 64 for char in 'ab')
        row = {'term': 1, 'round': 1, 'parent': seed, 'candidate': candidate, 'operator': 'data', 'profile': 'compact',
               'data_count': 229, 'transition': {}, 'training_performed': False, 'data_fresh': True}
        report = {'status': 'done', 'campaign': campaign_config({}), 'initial': seed, 'selected': seed,
                  'simulated': False, 'meta': [], 'attempts': [row], 'terms': [{'term': 1, 'start_id': seed,
                  'released_id': seed, 'trained_candidates': 0, 'operator_calls': 1, 'operators': ['data']}]}
        result = {'framework': {'method': method}, 'events': [], 'status': 'finished', 'stop_reason': 'researcher_finished',
                  'shutdown_complete': True, 'cleanup': {'status': 'completed'}, 'controller_report': report}
        stage = SimpleNamespace(wide=wide)
        self.assertEqual(aime_model_stage._source_report(result, stage, seed), ([row], [seed]))
        for name, parent_mode, child_mode in (('meta_rsi_model', False, False), ('meta_rsi', True, False),
                                              ('meta_rsi', False, True), ('meta_rsi', 0, False)):
            with self.subTest(name=name, parent=parent_mode, child=child_mode):
                forged = deepcopy(result)
                claimed = forged['framework']['method']
                claimed['method'] = name
                claimed['config']['labs']['math']['model_driven'] = parent_mode
                claimed['config']['controller']['trial_lab']['model_driven'] = child_mode
                with self.assertRaises(ValueError):
                    aime_model_stage._source_report(forged, stage, seed)
