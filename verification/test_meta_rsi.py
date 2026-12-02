"""Integration, matched-trial validation, and permission regressions for MetaRSI."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rsicomposer.api import Application, ApplicationConfig, Registry
from rsicomposer.algorithms.meta_rsi.controller import MetaRSIController, validate_config
from rsicomposer.algorithms.meta_rsi.evidence import comparable, trial_score
from rsicomposer.algorithms.meta_rsi.harness import SchedulerHarness


PRESET = (Path(__file__).resolve().parents[1] / 'src/rsicomposer/algorithms/meta_rsi/configs/cpu/meta_rsi.json')


def launch(root, customize=None):
    raw = json.loads(PRESET.read_text())
    selection = raw.pop('framework')
    method = selection['method']['config']
    method['labs']['math']['manifest'] = str(PRESET.parent / 'data/manifest.json')
    method['controller']['trial_lab']['manifest'] = str(PRESET.parent / 'data/meta-manifest.json')
    if customize:
        customize(method)
    config = ApplicationConfig.from_dict({**raw, 'data_dir': str(root)}, base_dir=PRESET.parent)
    return config, Registry().build(selection)


class MetaRSITests(unittest.TestCase):
    def test_keyless_run_adopts_scheduler_and_continues_then_seals(self):
        with TemporaryDirectory() as temp:
            cfg, modules = launch(Path(temp) / 'run')
            with Application(cfg, modules=modules) as app:
                result = app.run(wait_for_jobs=True)
                report = app.controller_report()
                self.assertEqual((result.status, result.stop_reason, report['status']),
                                 ('finished', 'researcher_finished', 'done'))
                self.assertTrue(report['simulated'])
                self.assertEqual([row['operator'] for row in report['attempts'][:3]], ['data', 'harness', 'model'])
                self.assertGreater(report['attempts'][0]['data_count'], 0)
                self.assertFalse(report['attempts'][2]['training_performed'])
                self.assertEqual(report['scores'][report['initial']], 1 / 3)
                self.assertEqual(report['scores'][report['selected']], 1.)
                schedule, proposal, harness = report['meta']
                self.assertEqual((schedule['target'], schedule['decision']), ('schedule', 'adopted'))
                self.assertEqual(report['active_version'], schedule['version_id'])
                for row in (schedule, proposal, harness):
                    a, b = row['trials']
                    self.assertTrue(comparable(a, b), row)
                    self.assertEqual(a['requested_budget'], b['requested_budget'])
                    self.assertTrue(a['simulated'] and b['simulated'])
                self.assertEqual([x['delta'] for x in schedule['trials']], [0., 1/3])
                self.assertEqual(proposal['decision'], 'kept')
                self.assertEqual(harness['decision'], 'kept')
                self.assertNotEqual(proposal['trials'][0]['attempts'], proposal['trials'][1]['attempts'])
                finals = [event for event in result.events if event.get('phase') == 'host_finish']
                self.assertEqual(len(finals), 2)
                self.assertNotIn('sealed', report)
                self.assertEqual([event['operation']['arguments']['candidate_id'] for event in finals],
                                 [report['initial'], report['selected']])

    def test_simulated_trials_are_never_adopted_without_explicit_opt_in(self):
        def customize(method):
            method['controller'].update(meta_targets=['schedule'], allow_simulated_trials=False)
        with TemporaryDirectory() as temp:
            config, modules = launch(Path(temp) / 'run', customize)
            with Application(config, modules=modules) as app:
                self.assertEqual(app.run(wait_for_jobs=True).stop_reason, 'researcher_finished')
                decision, = app.controller_report()['meta']
                self.assertEqual(decision['decision'], 'kept')
                self.assertTrue(all('simulation flag' in row['error'] for row in decision['trials']))
                self.assertIsNone(app.controller_report()['active_version'])

    def test_harness_only_ablation_adopts_a_measured_context_change(self):
        def customize(method):
            method['controller']['meta_targets'] = ['controller_harness']
        with TemporaryDirectory() as temp:
            config, modules = launch(Path(temp) / 'run', customize)
            with Application(config, modules=modules) as app:
                self.assertEqual(app.run(wait_for_jobs=True).stop_reason, 'researcher_finished')
                report = app.controller_report()
                comparison, = report['meta']
                self.assertEqual(comparison['change'], {'evidence': 'ledger'})
                self.assertEqual(comparison['decision'], 'adopted', comparison)
                self.assertEqual(report['active_version'], comparison['version_id'])
                self.assertEqual([t['delta'] for t in comparison['trials']], [0., 1/3])
                self.assertEqual([t['attempts'] for t in comparison['trials']],
                                 [[['data', 'compact']], [['harness', 'compact']]])

    def test_launch_rejects_overlapping_dev_cohorts(self):
        def customize(method):
            method['controller']['trial_lab'].update(manifest=method['labs']['math']['manifest'],
                split_roles={'train': 'train', 'search': 'search', 'validation': 'validation'})
        with TemporaryDirectory() as temp:
            config, modules = launch(Path(temp) / 'run', customize)
            with self.assertRaisesRegex(ValueError, 'must not overlap'):
                with Application(config, modules=modules):
                    pass

    def test_trial_rejects_budget_stop_even_when_terminal(self):
        class Receipt:
            call_id = 'call'
            data = {'validation': {'status': 'finished', 'shutdown_complete': True,
                                   'stop_reason': 'budget_exhausted'},
                    'candidate_ref': {}, 'parent_call_id': 'call'}
        with self.assertRaisesRegex(ValueError, 'did not finish'):
            trial_score(None, Receipt(), version_id='version', candidate_ref={},
                        allow_simulated=False, expected_steps=1, approved_inputs={})

    def test_projection_can_change_scheduler_action_without_changing_policy(self):
        config = {'order': ['data', 'harness'], 'history_seed': [
            {'operator': 'data', 'candidate': 'verified', 'parent': 'seed', 'data_count': 3}]}
        policy = MetaRSIController(None, config)
        policy.s['available'] = ['data', 'harness']
        picks = []
        for evidence_mode in ('recent', 'ledger'):
            harness = SchedulerHarness(None, {**config, 'evidence': evidence_mode})
            harness.rows.append({'candidate': 'verified', 'score': 0.5})
            picks.append(policy._pick(policy._context_rows(harness.window('test', (), ()))))
        self.assertEqual(picks, ['data', 'harness'])

    def test_durable_resume_keeps_the_adopted_scheduler_state(self):
        def customize(method):
            method['controller']['meta_targets'] = ['schedule']
        with TemporaryDirectory() as temp:
            root = Path(temp) / 'run'
            cfg, modules = launch(root, customize)
            with Application(cfg, modules=modules, durable=True) as app:
                result = app.run(wait_for_jobs=True, max_decision_steps=14)
                self.assertEqual(result.status, 'step_limit')
                before = app.controller_report()
                self.assertIsNotNone(before['active_version'], before)
            with Application.resume(root, modules=modules) as app:
                result = app.run(wait_for_jobs=True)
                after = app.controller_report()
                self.assertEqual(result.stop_reason, 'researcher_finished')
                self.assertEqual(after['active_version'], before['active_version'])
                self.assertEqual(after['meta'], before['meta'])
                self.assertEqual(after['attempts'][0], before['attempts'][0])
                self.assertEqual([x['operator'] for x in after['attempts'][:3]], ['data', 'harness', 'model'])

    def test_trial_controller_cannot_recur(self):
        with self.assertRaisesRegex(ValueError, 'must not start new trials'):
            validate_config({'trial': True, 'meta_targets': ['schedule']})

    def test_comparison_rejects_different_start_or_protocol(self):
        a = {'start_id': 's1', 'baseline': 0.2, 'count': 3, 'protocol': 'p1', 'simulated': False,
             'allocated_budget': {'seconds': 24}, 'trial_inputs_sha256': 'binding1'}
        self.assertTrue(comparable(a, deepcopy(a)))
        for key, value in [('start_id', 's2'), ('protocol', 'p2'), ('simulated', True), ('count', 4),
                           ('allocated_budget', {'seconds': 23}), ('trial_inputs_sha256', 'binding2')]:
            self.assertFalse(comparable(a, {**a, key: value}))


if __name__ == '__main__':
    unittest.main()
