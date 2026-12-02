"""Offline audit checks using the real durable Model MetaRSI Host path."""
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsicomposer.api import Application, Registry
from rsicomposer.algorithms.meta_rsi.aime_domain_policy import materialize_task
from rsicomposer.algorithms.meta_rsi.aime_model_loop_audit import (
    _regrade_synthetic, host_adoptions, host_releases, report, report_progress,
)
from rsicomposer.algorithms.meta_rsi.engine import FixtureEngine, digest
from rsicomposer.algorithms.meta_rsi.lab import PROFILE
from rsicomposer.loops.contracts.lifecycle import ExecutionStatus
from rsicomposer.snapshot.codec import encode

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
        self.assertEqual(set(terminal['provenance']), {'config_sha256', 'method', 'seed'})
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
        (lab / f"refresh-{data['candidate_id']}.json").write_text('{}')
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

    def test_host_adoption_requires_matching_persisted_activation(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'experience.sqlite3'
            with sqlite3.connect(source) as db:
                db.execute('CREATE TABLE experience(seq INT, kind TEXT, payload TEXT)')
                event = {'details': {'event': {'kind': 'controller_adopted', 'output':
                         {'adoption_id': 'adoption-1', 'controller_version': 'controller-1'}}}}
                db.execute('INSERT INTO experience VALUES (?, ?, ?)', (1, 'controller_event', json.dumps(event)))
            kept = {'decision': 'kept', 'target': 'schedule'}
            adopted = {'decision': 'adopted', 'version_id': 'controller-1'}
            controller = {'meta': [kept, adopted], 'active_version': 'controller-1'}
            self.assertEqual(host_adoptions(directory, controller),
                             [{'adoption_id': 'adoption-1', 'version_id': 'controller-1'}])
            with self.assertRaisesRegex(ValueError, 'actual Host activations'):
                host_adoptions(directory, {**controller, 'meta': [kept]})
            with self.assertRaisesRegex(ValueError, 'actual Host activations'):
                host_adoptions(directory, {**controller, 'active_version': 'other'})

    def test_host_release_requires_journal_match_and_never_allows_sealed_evaluation(self):
        with TemporaryDirectory() as directory:
            run = Path(directory)
            source = run / 'experience.sqlite3'
            lab = run / 'meta-rsi'
            lab.mkdir()
            candidate = 'metarsi-' + 'a' * 64
            selection = dict(candidate_id=candidate, simulated=False)
            (lab / f'selection-{candidate}.json').write_text(json.dumps(selection))
            with sqlite3.connect(source) as db:
                db.execute('CREATE TABLE experience(seq INT, kind TEXT, payload TEXT)')
                request = {'name': 'math.select', 'arguments': {'candidate': candidate}, 'call_id': 'select-1'}
                output = {'data': {'protocol': PROFILE, **selection}, 'call_id': 'select-1',
                          'simulated': False, 'status': ExecutionStatus.COMPLETED}
                event = {'request': request, 'output': output, 'status': 'completed',
                         'identity': {'issuing_controller_version': 'real-1'}}
                payload = {'details': {'operation': request['name'], 'event': encode(event)}}
                db.execute('INSERT INTO experience VALUES (?, ?, ?)', (1, 'runtime_feedback', json.dumps(payload)))
            controller = {'terms': [{'released_id': candidate}]}
            self.assertEqual(host_releases(run, controller),
                             [{'candidate_id': candidate, 'controller_version': 'real-1'}])
            with self.assertRaisesRegex(ValueError, 'different from durable'):
                host_releases(run, {'terms': []})
            with sqlite3.connect(source) as db:
                event['request'] = {'name': 'math.evaluate', 'arguments': {'split': 'test'}}
                payload = {'details': {'operation': 'math.evaluate', 'event': encode(event)}}
                db.execute('INSERT INTO experience VALUES (?, ?, ?)', (2, 'runtime_feedback', json.dumps(payload)))
            with self.assertRaisesRegex(ValueError, 'non-development'):
                host_releases(run, controller)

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
