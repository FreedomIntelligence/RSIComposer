"""Contract tests for the public MetaRSI seven-stage evidence boundary."""
from copy import deepcopy
from dataclasses import FrozenInstanceError
from hashlib import sha256
import json
import unittest

from rsicomposer.algorithms.meta_rsi.kernel_evidence import (
    EXECUTION_STAGES, KERNEL_STAGES, OPERATOR_CARDS, PROTECTED_SURFACES, WRITE_SURFACES,
    build_kernel_evidence, build_kernel_execution, build_state_identity, complete_kernel_evidence,
    operator_card, validate_action, validate_kernel_evidence, validate_kernel_execution,
    validate_state_identity, validate_transition,
)
from rsicomposer.runtime.storage.files import json_bytes


PRIVATE = 'Unpublished problem, prompt, completion or guidance.'
COMPONENTS = {'data': [{'prompt': PRIVATE, 'completion': PRIVATE}],
              'harness': {'guidance': PRIVATE, 'instruction': 'seed'}, 'model': {'checkpoint': None}}
PROTECTED = {key: {'version': 1} for key in PROTECTED_SURFACES}


def _state(candidate_id='incumbent', *, protected=None, **components):
    return build_state_identity(candidate_id, {**COMPONENTS, **components},
                                protected=PROTECTED if protected is None else protected)


def _reseal(record):
    body = {key: value for key, value in record.items() if key != 'evidence_sha256'}
    record['evidence_sha256'] = sha256(json_bytes(body)).hexdigest()


class KernelEvidenceTest(unittest.TestCase):
    def test_cards_bound_each_operator_to_one_typed_action_and_surface(self):
        expected = {'data': ('synthesize_tasks', 'verified_dataset'),
                    'harness': ('patch_harness', 'harness_patch'), 'model': ('fit_adapter', 'adapter_checkpoint')}
        self.assertEqual(set(OPERATOR_CARDS), set(expected))
        self.assertEqual(len({card.action for card in OPERATOR_CARDS.values()}), 3)
        for operator, (action, kind) in expected.items():
            with self.subTest(operator=operator):
                card = operator_card(operator)
                self.assertEqual((card.action, card.artifact_kind, card.write_surface), (action, kind, operator))
                self.assertEqual(set(card.read_surfaces), set(WRITE_SURFACES))
                self.assertEqual(set(card.protected_surfaces), (set(WRITE_SURFACES) - {operator}) | set(PROTECTED_SURFACES))
                with self.assertRaises(FrozenInstanceError):
                    card.action = 'no_op'
                validate_action(operator, action)
                with self.assertRaises(ValueError):
                    validate_action(operator, 'no_op')
                validate_action(operator, 'no_op', allow_no_op=True)
                for other, (other_action, _) in expected.items():
                    if other != operator:
                        with self.assertRaises(ValueError):
                            validate_action(operator, other_action)
                before, after = _state(), _state('changed', **{operator: {'version': 2}})
                record = build_kernel_evidence(operator, before=before, after=after, selected=after)
                validate_kernel_evidence(record)
                self.assertEqual(record['stages'][2]['action'], action)
                self.assertEqual(record['stages'][4]['changed_surfaces'], [operator])
                self.assertEqual(record['stages'][6]['artifact']['kind'], kind)
        with self.assertRaises(TypeError):
            OPERATOR_CARDS['data'] = operator_card('model')
        with self.assertRaises(ValueError):
            operator_card('verifier')

    def test_stable_round_trip_and_no_raw_proposal_evidence(self):
        before = _state()
        after = _state('changed', model={'checkpoint': 'adapter'})
        state_from_reordered_inputs = build_state_identity('incumbent', dict(reversed(list(COMPONENTS.items()))),
                                                            protected=dict(reversed(list(PROTECTED.items()))))
        self.assertEqual(state_from_reordered_inputs, before)
        validate_state_identity(before)
        signal = {'rollout': PRIVATE, 'available': True}
        signal_sha = sha256(json_bytes(signal)).hexdigest()
        prefix = build_kernel_execution('model', before=before, after=after, signal=signal,
                                        diagnosis={'raw_message': PRIVATE}, proposal={'raw_advice': PRIVATE})
        self.assertEqual(tuple(row['stage'] for row in prefix['stages']), EXECUTION_STAGES)
        self.assertEqual(prefix['stages'][0]['signal_sha256'], signal_sha)
        self.assertEqual(prefix['stages'][1]['signal_sha256'], signal_sha)
        validate_kernel_execution(json.loads(json_bytes(prefix)))
        cost = {'seconds': 1.5, 'model_calls': 2}
        record = complete_kernel_evidence(prefix, selected=after, selection={'score_receipt': PRIVATE}, cost=cost)
        self.assertEqual(record['stages'][:5], prefix['stages'])
        self.assertEqual(tuple(row['stage'] for row in record['stages']), KERNEL_STAGES)
        self.assertEqual([row['authority'] for row in record['stages']],
                         ['fixed_code', 'proposal_policy', 'proposal_policy', *(['fixed_code'] * 4)])
        self.assertEqual(record['stages'][5]['decision'], 'promoted')
        self.assertEqual(record['stages'][5]['selected_sha256'], after['state_sha256'])
        self.assertEqual(record['stages'][6]['artifact'], {
            'kind': 'adapter_checkpoint', 'content_sha256': after['component_sha256']['model'],
            'parents': ['incumbent'], 'supporting_evidence_sha256': sha256(json_bytes(record['stages'][:6])).hexdigest(),
            'cost': cost,
        })
        text = json.dumps(record)
        for raw in (PRIVATE, 'prompt', 'completion', 'raw_message', 'raw_advice', 'score_receipt'):
            self.assertNotIn(raw, text)
        validate_kernel_evidence(json.loads(text))
        self.assertEqual(record, build_kernel_evidence(
            'model', before=before, after=after, selected=after, signal=signal_sha,
            diagnosis={'raw_message': PRIVATE}, proposal={'raw_advice': PRIVATE},
            selection={'score_receipt': PRIVATE}, cost=cost))
        cost['seconds'] = 123
        prefix['stages'][0]['state']['candidate_id'] = 'tampered'
        self.assertEqual(record['stages'][6]['artifact']['cost']['seconds'], 1.5)
        validate_kernel_evidence(record)

    def test_only_exact_declared_change_is_valid_and_protected_changes_always_fail(self):
        before = _state()
        data = _state('data-2', data=[])
        self.assertEqual(validate_transition('data', before, data), ('data',))
        self.assertEqual(validate_transition('data', before, before, allow_no_op=True), ())
        for invalid in (_state('cross-write', harness={}), _state('multi-write', harness={}, data=[]),
                        _state('incumbent', data=[]), _state('identity-only')):
            with self.subTest(candidate=invalid['candidate_id']), self.assertRaises(ValueError):
                validate_transition('data', before, invalid, allow_no_op=True)
        for surface in PROTECTED_SURFACES:
            for after in (_state(protected={**PROTECTED, surface: {'version': 2}}),
                          _state('data-2', data=[], protected={**PROTECTED, surface: {'version': 2}})):
                with self.subTest(protected=surface), self.assertRaisesRegex(ValueError, 'protected surface'):
                    validate_transition('data', before, after, allow_no_op=True)
        with self.assertRaises(ValueError):
            validate_transition('data', before, before)
        with self.assertRaises(ValueError):
            _state(protected={key: PROTECTED[key] for key in PROTECTED_SURFACES[1:]})
        with self.assertRaises(ValueError):
            _state(protected={**PROTECTED, 'unknown': {}})
        with self.assertRaises(ValueError):
            _state(permissions={})
        with self.assertRaises(ValueError):
            _state(PRIVATE)
        with self.assertRaises(ValueError):
            _state(harness={'gain': float('nan')})

    def test_no_op_is_opt_in_and_rejected_or_no_op_actions_cannot_write(self):
        before = _state()
        after = _state('changed', harness={})
        with self.assertRaises(ValueError):
            build_kernel_execution('harness', before=before)
        with self.assertRaises(ValueError):
            build_kernel_execution('harness', before=before, allow_no_op=1)
        for action, validation, expected in (('patch_harness', 'accepted', 'no_op'),
                                             ('no_op', 'accepted', 'skipped'),
                                             ('patch_harness', 'rejected', 'skipped')):
            with self.subTest(action=action, validation=validation):
                record = build_kernel_evidence('harness', before=before, action=action, validation=validation,
                                               allow_no_op=True)
                validate_kernel_evidence(record)
                self.assertEqual(record['stages'][4]['changed_surfaces'], [])
                self.assertEqual(record['stages'][4]['outcome'], expected)
                self.assertEqual(record['stages'][5]['decision'], 'retained')
                self.assertEqual(record['stages'][6]['artifact']['parents'], [])
                self.assertIsNone(record['stages'][6]['artifact']['cost'])
                if expected == 'skipped':
                    with self.assertRaises(ValueError):
                        build_kernel_execution('harness', before=before, after=after, action=action,
                                               validation=validation, allow_no_op=True)
        with self.assertRaises(ValueError):
            build_kernel_execution('harness', before=before, after=after, validation='maybe')

    def test_selection_is_bound_to_one_of_two_states_and_cost_is_real_numeric_data(self):
        before, after = _state(), _state('candidate', data=[])
        prefix = build_kernel_execution('data', before=before, after=after)
        retained = complete_kernel_evidence(prefix, cost={'model_calls': 1}, artifact='b' * 64)
        self.assertEqual(retained['stages'][4]['outcome'], 'changed')
        self.assertEqual(retained['stages'][5]['decision'], 'retained')
        self.assertEqual(retained['stages'][5]['selected_sha256'], before['state_sha256'])
        self.assertEqual(retained['stages'][6]['artifact']['content_sha256'], 'b' * 64)
        validate_kernel_evidence(retained)
        with self.assertRaises(ValueError):
            complete_kernel_evidence(prefix, selected=_state('unrelated', model={}))
        with self.assertRaises(ValueError):
            complete_kernel_evidence(prefix, artifact=PRIVATE)
        for cost in ({'seconds': -1}, {'seconds': float('inf')}, {'seconds': True}, {'model_calls': 0.5},
                     {'reason': PRIVATE}, {PRIVATE: 1}):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                complete_kernel_evidence(prefix, cost=cost)

    def test_resealing_does_not_repair_invalid_stage_claims(self):
        record = build_kernel_evidence('data', before=_state(), after=_state('candidate', data=[]),
                                       signal='a' * 64, diagnosis='b' * 64, proposal='c' * 64)
        edits = (
            lambda r: r['stages'].reverse(),
            lambda r: r['stages'].pop(),
            lambda r: r['card'].update(write_surface='model'),
            lambda r: r['stages'][0]['state']['protected_sha256'].update(verifier='0' * 64),
            lambda r: r['stages'][0].update(signal_sha256=PRIVATE),
            lambda r: r['stages'][1].update(signal_sha256='0' * 64),
            lambda r: r['stages'][2].update(action='fit_adapter'),
            lambda r: r['stages'][3].update(decision='rejected'),
            lambda r: r['stages'][3].update(allow_no_op=0),
            lambda r: r['stages'][3].update(write_surface='model'),
            lambda r: r['stages'][4].update(changed_surfaces=['data', 'harness']),
            lambda r: r['stages'][4].update(state=_state('forbidden', data=[], model={})),
            lambda r: r['stages'][5].update(selected_sha256='0' * 64),
            lambda r: r['stages'][5].update(decision='promoted'),
            lambda r: r['stages'][6]['artifact'].update(kind='adapter_checkpoint'),
            lambda r: r['stages'][6]['artifact'].update(parents=['candidate']),
            lambda r: r['stages'][6]['artifact'].update(supporting_evidence_sha256='0' * 64),
            lambda r: r['stages'][6].update(raw=PRIVATE),
        )
        for index, edit in enumerate(edits):
            invalid = deepcopy(record)
            edit(invalid)
            _reseal(invalid)
            with self.subTest(index=index), self.assertRaises(ValueError):
                validate_kernel_evidence(invalid)
        prefix = build_kernel_execution('data', before=_state(), after=_state('candidate', data=[]))
        prefix['stages'][2]['authority'] = 'fixed_code'
        _reseal(prefix)
        with self.assertRaises(ValueError):
            validate_kernel_execution(prefix)
        with self.assertRaises(ValueError):
            complete_kernel_evidence(prefix)


if __name__ == '__main__':
    unittest.main()
