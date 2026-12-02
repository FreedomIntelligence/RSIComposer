"""Content admission, evidence and operation-mode boundaries of the registered MetaRSI algorithm."""
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from rsicomposer.api import Application, ApplicationConfig, ArtifactRef, ControllerVersion, Registry
from rsicomposer.algorithms.meta_rsi.aime_run_config import decision_model_config
from rsicomposer.algorithms.meta_rsi.engine import digest
from rsicomposer.algorithms.meta_rsi.evidence import trial_score
from rsicomposer.algorithms.meta_rsi.lab import MetaRSILab
from rsicomposer.runtime.state.controller_versions import save_controller_version
from rsicomposer.runtime.storage.artifacts import InMemoryArtifactStore
from verification.test_meta_rsi import PRESET, launch


DATA = PRESET.parent / 'data'
ROLES = {'train': 'train', 'search': 'meta_search', 'validation': 'meta_validation'}


def splits(name='meta-manifest.json'):
    entries = json.loads((DATA / name).read_text())['splits']
    return {key: {**row, 'file': str(DATA / row['file'])} for key, row in entries.items()}


def put_manifest(path, entries):
    path.write_text(json.dumps({'schema_version': 1, 'splits': entries}))


def trial_options(path):
    return {'manifest': str(path), 'split_roles': ROLES}


def configure(path):
    def apply(method):
        method['controller'].update(meta_targets=['schedule'], trial_lab=trial_options(path))
    return apply


class TrialInputTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / 'child.json'
        put_manifest(self.path, splits())

    def test_replacing_child_manifest_with_parent_dev_after_admission_rejects_both_arms(self):
        cfg, modules = launch(self.root / 'run', configure(self.path))
        with Application(cfg, modules=modules) as app:
            parent = splits('manifest.json')
            put_manifest(self.path, {name: parent[role] for role, name in ROLES.items()})
            self.assertEqual(app.run(wait_for_jobs=True).stop_reason, 'researcher_finished')
            row, = app.controller_report()['meta']
            self.assertEqual(row['decision'], 'kept')
            self.assertEqual(len(row['trials']), 2)
            for arm in row['trials']:
                self.assertIn('error', arm)
                self.assertNotIn('delta', arm)
            self.assertIsNone(app.controller_report()['active_version'])
            logs = list((cfg.data_dir / 'nested_runs').glob('*/worker.log'))
            self.assertEqual(len(logs), 2)
            for log in logs:
                self.assertIn('Mounted MetaRSI trial inputs differ from parent approval', log.read_text())

    def test_relocated_identical_sources_still_support_matched_adoption(self):
        cfg, modules = launch(self.root / 'run', configure(self.path))
        with Application(cfg, modules=modules) as app:
            approval = app.assembly.lab_execution.labs['math'].state()['approved_trial_inputs']
            relocated = splits()
            for name, source in relocated.items():
                new_path = self.root / (name + '-copy.jsonl')
                new_path.write_bytes(Path(source['file']).read_bytes())
                source['file'] = new_path.name
            put_manifest(self.path, relocated)
            self.assertEqual(app.run(wait_for_jobs=True).stop_reason, 'researcher_finished')
            row, = app.controller_report()['meta']
            self.assertEqual(row['decision'], 'adopted', row)
            self.assertEqual([a['trial_inputs_sha256'] for a in row['trials']], [digest(approval)] * 2)
            self.assertEqual(app.assembly.controller_host.active.policy.state()['trial_inputs'], approval)
            self.check_received_evidence(app.artifacts, row['trials'][1], approval)

    def check_received_evidence(self, store, arm, approved):
        ledger = json.loads(store.read(ArtifactRef(**arm['evidence_ref'])))
        events = [e for e in ledger['events'] if e.get('source') == 'lab']
        version = events[0]['identity']['issuing_controller_version']
        data = {'candidate_ref': {}, 'parent_call_id': ledger['parent_call_id'], 'child_run_id': ledger['child_run_id'],
                'validation': {'status': 'finished', 'shutdown_complete': True, 'stop_reason': 'researcher_finished',
                               'allocated_budget': arm['allocated_budget']}, 'budget_used': arm['budget_used']}
        def read(events):
            ref = store.put(json.dumps({**ledger, 'events': events}).encode(), kind='nested-run-evidence')
            receipt = SimpleNamespace(call_id=ledger['parent_call_id'], data={**data, 'evidence_ref': asdict(ref)})
            return trial_score(store, receipt, version_id=version, candidate_ref={}, allow_simulated=True,
                               expected_steps=len(arm['attempts']), approved_inputs=approved)
        self.assertEqual(read(events)['trial_inputs_sha256'], digest(approved))
        for name, field, bad, message in [('math.seed', 'trial_inputs_sha256', None, 'does not attest'),
                                          ('math.propose', 'trial_inputs_sha256', '0' * 64, 'does not attest'),
                                          ('math.evaluate', 'protocol_id', '0' * 64, 'approved MetaRSI cohort'),
                                          ('math.evaluate', 'count', 999, 'approved MetaRSI cohort')]:
            with self.subTest(receipt=name, field=field):
                edited = deepcopy(events)
                output = next(e['output']['data'] for e in edited if e['request']['name'] == name)
                if bad is None:
                    del output[field]
                else:
                    output[field] = bad
                with self.assertRaisesRegex(ValueError, message):
                    read(edited)

    def test_field_mapping_checked_against_mounted_rows_not_a_later_manifest_read(self):
        sources = splits()
        source = sources['meta_search']
        rows = [json.loads(line) for line in Path(source['file']).read_text().splitlines()]
        source_path = self.root / 'rows.jsonl'
        source_path.write_text(''.join(json.dumps({**row, 'alternate': 'Alternate ' + row['prompt']}) + '\n' for row in rows))
        source.update(file=str(source_path), sha256=sha256(source_path.read_bytes()).hexdigest())
        put_manifest(self.path, sources)
        cfg, modules = launch(self.root / 'run', configure(self.path))
        with Application(cfg, modules=modules) as app:
            approved = app.assembly.lab_execution.labs['math'].state()['approved_trial_inputs']
            req = {'operation_mode': 'rule', 'mounted_trial_inputs': approved}
            context = SimpleNamespace(data_dir=self.root / 'child', models=None, artifacts=InMemoryArtifactStore())
            clean = MetaRSILab(context, trial_options(self.path))
            changed = deepcopy(sources)
            changed['meta_search']['fields'] = {'prompt': 'alternate'}
            put_manifest(self.path, changed)
            altered = MetaRSILab(context, trial_options(self.path))
            clean.validate_binding(req)  # It uses the actual original rows, even with the wrong manifest on disk.
            put_manifest(self.path, sources)
            self.assertEqual(clean.binding()['cohort_protocols'], altered.binding()['cohort_protocols'])
            with self.assertRaisesRegex(ValueError, 'Mounted MetaRSI trial inputs'):
                altered.validate_binding(req)  # Same source bytes and current path; different mounted interpretation.

    def test_durable_resume_refuses_a_different_still_disjoint_cohort_before_first_step(self):
        root = self.root / 'run'
        cfg, modules = launch(root, configure(self.path))
        with Application(cfg, modules=modules, durable=True):
            pass
        fresh = splits()
        fresh['meta_search'], fresh['meta_validation'] = fresh['meta_validation'], fresh['meta_search']
        put_manifest(self.path, fresh)
        with self.assertRaisesRegex(ValueError, 'approved trial inputs'):
            with Application.resume(root, modules=modules):
                self.fail('Recovery silently assigned new data to a previously approved trial')

    def test_rejected_prospective_controller_cannot_choose_next_adopters_trial_inputs(self):
        cfg, modules = launch(self.root / 'run', lambda m: m['controller'].update(meta_targets=[]))
        options = {'meta_targets': ['schedule'], 'trial_lab': trial_options(self.path), 'trial_budget': {'seconds': 24}}
        source_cfg, source_modules = launch(self.root / 'source', configure(self.path))
        with Application(source_cfg, modules=source_modules) as source:
            source.run(max_decision_steps=2, wait_for_jobs=True)
            past_seed = source.assembly.controller_host.active.policy.state()
            self.assertIsNotNone(past_seed['trial_inputs'])
        with Application(cfg, modules=modules, durable=True) as app:
            host, math = app.assembly.controller_host, app.assembly.lab_execution.labs['math']
            def adopt(ident, state):
                version = ControllerVersion(ident, {'name': 'meta_rsi', 'config': options}, policy_state=state)
                host.request_version(save_controller_version(app.artifacts, version))
                return host.advance().reason
            self.assertIn('rejected', adopt('invalid-state', {'invalid': True}))
            self.assertIn('rejected', adopt('foreign-state', past_seed))
            self.assertIsNone(math.state()['approved_trial_inputs'])
            fresh = splits()
            fresh['meta_search'], fresh['meta_validation'] = fresh['meta_validation'], fresh['meta_search']
            put_manifest(self.path, fresh)
            self.assertIn('adopted', adopt('valid-state', None))
            self.assertIsNone(math.state()['approved_trial_inputs'])
            app.run(max_decision_steps=1, wait_for_jobs=True)
            new = math.state()['approved_trial_inputs']
            self.assertIsNotNone(new)
            put_manifest(self.path, splits())
            self.assertIn('rejected', adopt('switch-cohort', None))
            self.assertEqual(math.state()['approved_trial_inputs'], new)

    def test_rule_model_and_paper_modes_must_match_before_any_operation(self):
        for controller_mode in ('rule', 'model', 'paper_kernel'):
            for lab_mode in ('rule', 'model', 'paper_kernel'):
                with self.subTest(controller=controller_mode, lab=lab_mode):
                    model = controller_mode != 'rule'
                    controller = ({'campaign': {'track': 'adaptive'}, 'steps': 2, 'warmup': 0,
                                   'paper_kernel': controller_mode == 'paper_kernel'} if model else {})
                    lab = {**trial_options(self.path), 'aime': {}, 'model_driven': lab_mode != 'rule',
                           **({'paper_kernel': {}} if lab_mode == 'paper_kernel' else {})}
                    modules = Registry().build({'controller': {'name': 'meta_rsi_model' if model else 'meta_rsi',
                        'config': controller}, 'labs': {'math': {'name': 'meta_rsi', 'config': lab},
                                                       'reflect': {'name': 'self_reflection'}}})
                    root = self.root / (controller_mode + '-' + lab_mode)
                    # Only a model-driven Lab serves the decision model; rule-based scheduling declares no backend.
                    cfg = ApplicationConfig.from_dict({'objective': 'operation mode', 'data_dir': str(root), **(
                        decision_model_config(lab) if lab_mode != 'rule' else {})}, base_dir=root)
                    if controller_mode != lab_mode:
                        with self.assertRaisesRegex(ValueError, 'operation modes differ'), Application(cfg, modules=modules):
                            self.fail('Mismatched operation signatures were admitted')
                    else:
                        with Application(cfg, modules=modules) as app:
                            spec = next(s for s in app.assembly.lab_execution.describe() if s.name == 'math.propose')
                            for field, expected in [('strategy', model), ('program_step', lab_mode == 'paper_kernel')]:
                                self.assertEqual(field in spec.input_schema['required'], expected)
