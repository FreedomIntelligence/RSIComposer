"""Offline audit checks using the real durable Model MetaRSI Host path."""
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsicomposer.api import Application, Registry
from rsicomposer.algorithms.meta_rsi.aime_domain_policy import materialize_task
from rsicomposer.algorithms.meta_rsi.aime_model_loop_audit import _regrade_synthetic, report, report_progress
from rsicomposer.algorithms.meta_rsi.engine import FixtureEngine, digest

from test_meta_rsi_aime_domain_policy import SPEC
from test_meta_rsi_model_loop import (
    ADVICE, DATA_MODEL, MODEL_PROPOSAL, SCHEDULE_PATCH, _configuration, _rewrite, _ScriptedModel,
)


class ModelLoopAuditTests(unittest.TestCase):
    def test_live_and_terminal_separate_strategy_activation_from_measured_joint_fit(self):
        parent = Path(self.enterContext(TemporaryDirectory()))
        root = parent / 'run'
        config, selection = _configuration(root, terms=2)
        launch = parent / 'launch.json'
        launch.write_text(json.dumps({'framework': selection, 'data_dir': str(root)}))
        actor = _ScriptedModel(self, [
            ('route', {'action': 'update_operator', 'operator': 'model'}),
            ('rewrite_operator', _rewrite(instruction=ADVICE, profile='detailed')),
            ('route', {'action': 'stop'}),
            ('rewrite_scheduler', _rewrite(**SCHEDULE_PATCH)),
            ('route', DATA_MODEL),
            ('domain:data', {'tasks': []}),
            ('domain:model', MODEL_PROPOSAL),
            ('rewrite_scheduler', {'action': 'keep'}),
        ], reject_questions=())
        with (patch.object(FixtureEngine, 'generate', autospec=True, side_effect=actor.complete),
              Application(config, modules=Registry().build(selection), durable=True) as app):
            self.assertEqual(report_progress(root, launch)['committed']['controller_phase'], 'seed')
            result = app.run(wait_for_jobs=True)
            (root / 'result.json').write_text(json.dumps({**asdict(result), 'framework': app.modules.configuration(),
                'controller_report': app.controller_report()}))
        terminal = report(root, launch)
        live = report_progress(root, launch)
        self.assertTrue(terminal['run_complete'])
        self.assertTrue(terminal['simulated'])
        self.assertIsNone(terminal['provenance']['prior_256'])
        self.assertEqual(len(terminal['strategy']['host_activated_versions']), 1)
        self.assertFalse(terminal['strategy']['matched_performance_trial'])
        data, model = terminal['attempts']
        self.assertEqual(data['stage']['disposition'], 'consumed_by_model')
        self.assertEqual(data['stage']['refresh_sha256'], model['fit']['refresh_sha256'])
        self.assertGreater(model['development']['validation_gain'], 0)
        self.assertEqual(live['committed']['development']['last_released_id'], model['candidate_id'])
        document = json.dumps([live, terminal])
        self.assertNotIn(ADVICE, document)
        for step in DATA_MODEL['steps']:
            self.assertNotIn(step['purpose'], document)

        lab = root / 'meta-rsi'
        for prefix in ('fresh-', 'refresh-'):
            proof = lab / f"{prefix}{data['candidate_id']}.json"
            if proof.exists():
                proof.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'owned refresh proof'):
            report(root, launch)

    def test_regrades_synthetic_row_even_when_tampered_answer_matches_all_metadata(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        candidate = 'metarsi-' + 'a' * 64
        problem, provenance = materialize_task(SPEC)

        def inputs(completion):
            row = {'id': problem.id, 'prompt': problem.prompt, 'completion': completion}
            (root / f'{candidate}.json').write_text(json.dumps({'data': [row]}))
            binding = {'previous_count': 0, 'cumulative_sha256': digest([row]), 'added_sha256': digest([row])}
            evidence = {'verified_original_recoveries': 0, 'admitted': [{**provenance,
                'item_sha256': digest(problem.id), 'row_sha256': digest(row),
                'blind_completion_sha256': [digest(completion), digest(completion)]}]}
            return binding, evidence

        correct = f'\\boxed{{{problem.answer}}}'
        proved = _regrade_synthetic(root, candidate, *inputs(correct))
        self.assertEqual(proved, [{'item_sha256': digest(problem.id), **provenance}])
        self.assertNotIn('blind_completion_sha256', json.dumps(proved))
        bad = '\\boxed{000}'
        with self.assertRaisesRegex(ValueError, 'failed independent admission regrading'):
            _regrade_synthetic(root, candidate, *inputs(bad))

    def test_sealed_mapping_is_rejected_before_workspace_artifacts_are_opened(self):
        parent = Path(self.enterContext(TemporaryDirectory()))
        root = parent / 'run'
        root.mkdir()
        _, selection = _configuration(root, terms=1, sealed=True)
        launch = parent / 'launch.json'
        launch.write_text(json.dumps({'framework': selection, 'data_dir': str(root)}))
        for audit in (report, report_progress):
            with self.assertRaisesRegex(ValueError, 'train/development-only'):
                audit(root, launch)


if __name__ == '__main__':
    unittest.main()
