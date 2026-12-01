"""CPU-only tests for the fixed MetaRSI v2 handoff contracts."""
from copy import deepcopy
from hashlib import sha256
import json
import unittest

from rsicomposer.algorithms.meta_rsi.kernel_evidence import PROTECTED_SURFACES, build_state_identity
from rsicomposer.algorithms.meta_rsi.model_policy import PROGRAM_TRANSITIONS
from rsicomposer.algorithms.meta_rsi.transitions import (
    ARTIFACT_EVIDENCE_FIELDS, EDGE_CONTRACTS, FORBIDDEN_EDGES, TransitionValidationError,
    build_artifact, build_transition, edge_contract, validate_artifact, validate_transition,
)
from rsicomposer.runtime.storage.files import json_bytes


_PRIVATE = 'private test trajectory and prompt text'


def _state(key, *, data=0, harness=0, model=0, **protected):
    return build_state_identity(key, {'data': [_PRIVATE, data], 'harness': [_PRIVATE, harness], 'model': model},
                                protected={**dict.fromkeys(PROTECTED_SURFACES), **protected})


def _sha(label):
    return sha256(json_bytes(label)).hexdigest()


def _artifact(kind, state, epoch, *, tag='', derived_from=None):
    fields = {field: _sha([kind, field, tag]) for field in sorted(ARTIFACT_EVIDENCE_FIELDS[kind])}
    if kind == 'dataset':
        fields['cumulative_sha256'] = state['component_sha256']['data']
    return build_artifact(kind, source_state=state, capability_epoch=epoch, evidence_sha256=fields,
                          derived_from=derived_from)


def _output(kind, state, epoch, origin):
    return _artifact(kind, state, epoch, derived_from=origin['artifact_sha256'])


class TransitionContractsTest(unittest.TestCase):
    def assertCode(self, code, operation, *args, **kwargs):
        with self.assertRaises(TransitionValidationError) as error:
            operation(*args, **kwargs)
        self.assertEqual(error.exception.code, code)

    def test_paper_adapters_and_self_loops_match_policy_graph(self):
        signatures = {
            ('data', 'harness'): ('experience_extraction', 'experience', 'harness_patch'),
            ('data', 'model'): ('dataset_materialization', 'dataset', 'materialized_dataset'),
            ('harness', 'data'): ('signal_recompilation', 'genome', 'learning_signal'),
            ('model', 'data'): ('signal_recompilation', 'checkpoint', 'model_learning_signal'),
            ('model', 'harness'): ('redundancy_reconciliation', 'training_report', 'harness_patch'),
            ('data', 'data'): (None, 'learning_signal', None),
            ('harness', 'harness'): (None, 'learning_signal', None),
        }
        self.assertEqual(frozenset(signatures), PROGRAM_TRANSITIONS)
        self.assertEqual(frozenset(EDGE_CONTRACTS), PROGRAM_TRANSITIONS)
        self.assertEqual(FORBIDDEN_EDGES, {('harness', 'model'), ('model', 'model')})
        state = _state('active', data=1, model=1, harness=1)
        for (source, target), (adapter, input_kind, output_kind) in signatures.items():
            with self.subTest(source=source, target=target):
                contract = edge_contract(source, target)
                self.assertEqual((contract.adapter, contract.input_kind, contract.output_kind),
                                 (adapter, input_kind, output_kind))
                origin = _artifact(input_kind, state, 2)
                output = None if output_kind is None else _output(output_kind, state, 2, origin)
                result = build_transition(source, target, artifact=origin, target_state=state,
                                          capability_epoch=2, output=output)
                self.assertEqual((result['adapter'], result['artifact'], result['output']), (adapter, origin, output))
                wire = json.dumps(result)
                self.assertNotIn(_PRIVATE, wire)
                validate_transition(json.loads(wire), target_state=state, capability_epoch=2)
        for source, target in FORBIDDEN_EDGES:
            self.assertCode('forbidden_edge', build_transition, source, target, artifact=None,
                            target_state=state, capability_epoch=2)
        self.assertCode('invalid_operator', edge_contract, 'unknown', 'model')

    def test_experience_provenance_persists_but_a_patch_must_be_fresh_and_derived(self):
        older, live = _state('older'), _state('live', data=3, harness=1, model=2)
        experience = _artifact('experience', older, 0)

        def build(output):
            return build_transition('data', 'harness', artifact=experience, output=output,
                                    target_state=live, capability_epoch=3)

        stale = _output('harness_patch', older, 0, experience)
        self.assertCode('stale_output', build, stale)
        validate_artifact(experience)
        fresh = _output('harness_patch', live, 3, experience)
        self.assertEqual(build(fresh)['artifact']['source_state'], older)
        unrelated = _artifact('experience', older, 0, tag='other')
        self.assertCode('output_lineage_mismatch', build, _output('harness_patch', live, 3, unrelated))
        self.assertCode('output_type_mismatch', build, _output('learning_signal', live, 3, experience))
        self.assertCode('missing_output', build, None)
        self.assertCode('input_type_mismatch', build_transition, 'model', 'harness', artifact=experience,
                        output=fresh, target_state=live, capability_epoch=3)

    def test_data_refresh_binds_cumulative_rows_and_capability_epoch_without_rebinding(self):
        state = _state('refresh', data=1)
        dataset = _artifact('dataset', state, 0)
        output = _output('materialized_dataset', state, 0, dataset)
        changed = _state('updated-data', data=2)
        changed_harness = _state('changed-harness', data=1, harness=2)
        changed_model = _state('changed-model', data=1, model=2)
        # Even exact content restoration must not revive the old refresh proof.
        for live, epoch in ((state, 2), (changed, 0), (changed_harness, 0), (changed_model, 0)):
            with self.subTest(state=live['candidate_id'], epoch=epoch):
                self.assertCode('stale_input', build_transition, 'data', 'model', artifact=dataset, output=output,
                                target_state=live, capability_epoch=epoch)
        new_dataset = _artifact('dataset', changed, 0)
        wrong_data = _output('materialized_dataset', state, 0, new_dataset)
        self.assertCode('stale_output', build_transition, 'data', 'model', artifact=new_dataset, output=wrong_data,
                        target_state=changed, capability_epoch=0)
        self.assertCode('dataset_binding_mismatch', build_artifact, 'dataset', source_state=changed,
                        capability_epoch=0, evidence_sha256=dataset['evidence_sha256'])
        self.assertCode('invalid_artifact_evidence', build_artifact, 'materialized_dataset', source_state=changed,
                        capability_epoch=0, evidence_sha256={'masked_shards_sha256': _sha('shards')})

    def test_current_harness_or_checkpoint_and_fresh_recompilation_are_independent(self):
        old = _state('old', model=1, harness=1)
        live = _state('live', model=1, harness=2)
        old_genome = _artifact('genome', old, 1)
        self.assertCode('stale_input', build_transition, 'harness', 'data', artifact=old_genome,
                        output=_output('learning_signal', live, 2, old_genome), target_state=live, capability_epoch=2)
        checkpoint = _artifact('checkpoint', old, 1)
        stale = _output('model_learning_signal', old, 1, checkpoint)
        self.assertCode('stale_output', build_transition, 'model', 'data', artifact=checkpoint, output=stale,
                        target_state=live, capability_epoch=2)
        signal = _output('model_learning_signal', live, 2, checkpoint)
        result = build_transition('model', 'data', artifact=checkpoint, output=signal,
                                  target_state=live, capability_epoch=2)
        self.assertEqual(result['artifact']['source_state'], old)
        model_replaced = _state('model-replaced', model=2, harness=2)
        self.assertCode('stale_input', build_transition, 'model', 'data', artifact=checkpoint,
                        output=_output('model_learning_signal', model_replaced, 3, checkpoint),
                        target_state=model_replaced, capability_epoch=3)
        self.assertCode('invalid_artifact_evidence', build_artifact, 'model_learning_signal', source_state=live,
                        capability_epoch=2, evidence_sha256={'signal_sha256': _sha('signal')})
        # The richer signal can be used in the ordinary Data search loop.
        data = _state('new-data', data=2, model=1, harness=2)
        build_transition('data', 'data', artifact=signal, target_state=data, capability_epoch=2)

    def test_same_signal_on_data_only_changes_and_receipt_replay_is_exact(self):
        state, data = _state('before'), _state('after', data=1)
        signal = _artifact('learning_signal', state, 0)
        for operator in ('data', 'harness'):
            receipt = build_transition(operator, operator, artifact=signal, target_state=data, capability_epoch=0)
            validate_transition(receipt, target_state=data, capability_epoch=0)
            self.assertCode('stale_target_state', validate_transition, receipt, target_state=state, capability_epoch=0)
            self.assertCode('stale_input', build_transition, operator, operator, artifact=signal,
                            target_state=data, capability_epoch=1)
            self.assertCode('unexpected_output', build_transition, operator, operator, artifact=signal,
                            output=signal, target_state=data, capability_epoch=0)
        changed_compiler = _state('changed-compiler', signal_compiler='another')
        self.assertCode('stale_input', build_transition, 'data', 'data', artifact=signal, target_state=changed_compiler,
                        capability_epoch=0)

    def test_hash_only_artifacts_and_tamper_detection(self):
        state = _state('current')
        evidence = {'signal_sha256': _sha('signal')}
        signal = build_artifact('learning_signal', source_state=state, capability_epoch=0, evidence_sha256=evidence)
        self.assertCode('invalid_artifact_evidence', build_artifact, 'learning_signal', source_state=state,
                        capability_epoch=0, evidence_sha256={'signal_sha256': _PRIVATE})
        self.assertCode('invalid_capability_epoch', build_artifact, 'learning_signal', source_state=state,
                        capability_epoch=True, evidence_sha256=evidence)
        evidence['signal_sha256'] = _sha('changed')
        self.assertNotEqual(signal['evidence_sha256'], evidence)
        tampered = deepcopy(signal)
        tampered['evidence_sha256'] = evidence
        self.assertCode('artifact_digest_mismatch', validate_artifact, tampered)
        result = build_transition('data', 'data', artifact=signal, target_state=state, capability_epoch=0)
        signal['source_state']['candidate_id'] = 'changed'
        validate_transition(result, target_state=state, capability_epoch=0)
        result['adapter'] = 'unexpected_adapter'
        self.assertCode('transition_binding_mismatch', validate_transition, result, target_state=state,
                        capability_epoch=0)


if __name__ == '__main__':
    unittest.main()
