"""Exercise the domain kernel in memory with a tiny document-labeling domain."""
from dataclasses import replace
from hashlib import sha256
import json
import unittest

from rsicomposer.algorithms.meta_rsi.kernel_domain import (
    ActionResult, Approved, DataProposal, DataRequest, DomainAuthority, HarnessProposal, HarnessRequest,
    KernelState, ModelAuthority, ModelProposal, ModelRequest, NoOpProposal, OperatorAuthority, ProposalPolicy,
    Rejected, Selection, run_domain_kernel,
)
from rsicomposer.algorithms.meta_rsi.kernel_evidence import (
    KERNEL_STAGES, PROTECTED_SURFACES, operator_card, validate_kernel_evidence,
)
from rsicomposer.runtime.storage.files import json_bytes


class LabelingDomain:
    """Lookup + normalization, not a model or training backend."""

    _LABELS = {'letter': 'mail', 'memo': 'internal', 'invoice': 'billing'}
    _EVALUATION = (('letter', 'mail'), (' memo ', 'internal'), ('invoice', 'billing'))
    _PRIVATE = 'Fixed development labels only the oracle knows.'

    def __init__(self):
        self.initial = KernelState('initial', [], {'normalize': False}, {'letter': 'mail', 'memo': 'internal'})
        self.protected = dict.fromkeys(PROTECTED_SURFACES)
        self.protected.update(signal_compiler='labeling-compiler-v1', verifier='labeling-verifier-v1',
                              evaluator='labeling-evaluator-v1', promotion_rule='labeling-selector-v1')
        self.events = []
        self.observed = []
        self.fits = []
        self.domain = DomainAuthority(self.compile, self.oracle,
                                      OperatorAuthority(self.validate, self.collect, self.select),
                                      OperatorAuthority(self.validate, self.patch, self.select),
                                      ModelAuthority(self.validate, self.fit_input, self.fit, self.select),
                                      self.protected)
        self.policy = ProposalPolicy(self.diagnose, self.propose)

    def _score(self, state):
        return sum(state.model.get(text.strip() if state.harness['normalize'] else text) == label
                   for text, label in self._EVALUATION)

    def compile(self, state):
        self.events.append(('compile', state.candidate_id))
        return {'score': self._score(state), 'rows': len(state.data), 'normalize': state.harness['normalize']}

    def diagnose(self, request, signal):
        self.events.append(('diagnose', request.request_id))
        self.observed.append((request.request_id, dict(signal)))
        # Neither a fabricated training row nor mutating a signal copy can affect a later stage.
        signal['rows'] = 999
        return {'proposed_label': 'fabricated', 'observed_normalize': signal['normalize']}

    def propose(self, request, signal, diagnosis):
        self.events.append(('propose', request.request_id))
        if request.operator == 'data':
            return DataProposal({'token': 'invoice'})
        if request.operator == 'harness':
            return HarnessProposal({'normalize': not signal['normalize']})
        return ModelProposal({'recipe': 'lookup'})

    def validate(self, context, payload):
        request = context.request
        self.events.append(('validate', request.request_id))
        if request.operator == 'data' and payload == {'token': 'invoice'}:
            return Approved('invoice')
        if (request.operator == 'harness' and type(payload) is dict and set(payload) == {'normalize'}
                and type(payload['normalize']) is bool):
            return Approved({'normalize': payload['normalize']})
        if request.operator == 'model' and payload == {'recipe': 'lookup'}:
            return Approved({'method': 'extend_lookup'})
        return Rejected('invalid fixture specification')

    def collect(self, state, token):
        self.events.append(('execute', 'data'))
        return ActionResult(state.data + [{'token': token, 'label': self._LABELS[token]}])

    def patch(self, state, approved):
        self.events.append(('execute', 'harness'))
        return ActionResult(approved)

    def fit_input(self, state):
        self.events.append(('fit_input', state.candidate_id))
        if not state.data or any(self._LABELS.get(row['token']) != row['label'] for row in state.data):
            return Rejected('no trusted fixture records')
        return {'base': state.model, 'verified_rows': state.data}

    def fit(self, trusted_input, recipe):
        self.events.append(('execute', 'model'))
        self.fits.append((trusted_input, recipe))
        rows = trusted_input['verified_rows']
        return ActionResult({**trusted_input['base'], **{row['token']: row['label'] for row in rows}},
                            {'train_samples': len(rows)})

    def oracle(self, request, state):
        self.events.append(('oracle', request.request_id, state.candidate_id))
        return {'score': self._score(state), 'trace': self._PRIVATE}

    def select(self, comparison):
        request = comparison.request
        self.events.append(('select', request.request_id))
        before, after = comparison.incumbent_outcome['score'], comparison.candidate_outcome['score']
        promote = after >= before if request.operator == 'data' else after > before
        return Selection('promote' if promote else 'retain', {'score': after})

    def run(self, *requests, policy=None, domain=None):
        return run_domain_kernel(self.initial, requests, domain=domain or self.domain, policy=policy or self.policy)


class DomainKernelTest(unittest.TestCase):
    def test_all_surfaces_use_the_same_protocol_and_selected_signal(self):
        fixture = LabelingDomain()
        requests = (DataRequest('collect'), HarnessRequest('normalize'), ModelRequest('learn'))
        result = fixture.run(*requests)
        self.assertEqual([step.request for step in result.steps], list(requests))
        self.assertEqual(result.selected.model['invoice'], 'billing')
        self.assertEqual(result.selected.harness, {'normalize': True})
        self.assertEqual(result.selected.data, [{'token': 'invoice', 'label': 'billing'}])
        self.assertEqual([item.signal['score'] for item in result.observations], [1, 1, 2, 3])
        self.assertEqual([item.signal['rows'] for item in result.observations], [0, 1, 1, 1])
        self.assertEqual([signal for _, signal in fixture.observed],
                         [item.signal for item in result.observations[:-1]])
        self.assertEqual(fixture.events, [
            ('compile', fixture.initial.candidate_id),
            *[event for request, step in zip(requests, result.steps, strict=True) for event in (
                ('diagnose', request.request_id), ('propose', request.request_id), ('validate', request.request_id),
                *([('fit_input', step.before.candidate_id)] if request.operator == 'model' else []),
                ('execute', request.operator), ('oracle', request.request_id, step.before.candidate_id),
                ('oracle', request.request_id, step.candidate.candidate_id), ('select', request.request_id),
                ('compile', step.selected.candidate_id),
            )],
        ])
        for index, step in enumerate(result.steps):
            with self.subTest(operator=step.request.operator):
                wire = json.loads(json_bytes(step.evidence))
                validate_kernel_evidence(wire)
                stages = wire['stages']
                card = operator_card(step.request.operator)
                self.assertEqual(tuple(stage['stage'] for stage in stages), KERNEL_STAGES)
                self.assertEqual(stages[0]['state']['state_sha256'], result.observations[index].state_sha256)
                self.assertEqual(stages[0]['signal_sha256'], sha256(json_bytes(result.observations[index].signal)).hexdigest())
                self.assertEqual(stages[4]['changed_surfaces'], [card.write_surface])
                self.assertEqual(stages[5]['decision'], 'promoted')
                self.assertEqual(stages[6]['state_sha256'], result.observations[index + 1].state_sha256)
                artifact = stages[6]['artifact']
                self.assertEqual(artifact['kind'], card.artifact_kind)
                self.assertEqual(artifact['parents'], [step.before.candidate_id])
                self.assertEqual(artifact['content_sha256'], sha256(json_bytes(step.artifact)).hexdigest())
                self.assertNotIn(fixture._PRIVATE, json.dumps(wire))
                self.assertNotIn('fabricated', json.dumps(wire))
        self.assertEqual(result.steps[-1].evidence['stages'][-1]['artifact']['cost'], {'train_samples': 1})
        self.assertEqual(result, LabelingDomain().run(*requests))

    def test_fit_gets_only_trusted_selected_input_and_an_approved_recipe(self):
        fixture = LabelingDomain()
        policy = ProposalPolicy(fixture.diagnose, lambda request, signal, diagnosis: (
            ModelProposal({'recipe': 'lookup', 'training_data': [{'token': 'invoice', 'label': 'fabricated'}]})
            if request.request_id == 'forged' else fixture.propose(request, signal, diagnosis)))
        outcome = fixture.run(ModelRequest('empty'), DataRequest('data'), ModelRequest('forged'),
                              ModelRequest('good'), policy=policy)
        self.assertEqual(fixture.fits, [(
            {'base': {'letter': 'mail', 'memo': 'internal'},
             'verified_rows': [{'token': 'invoice', 'label': 'billing'}]},
            {'method': 'extend_lookup'},
        )])
        self.assertEqual([step.evidence['stages'][3]['decision'] for step in outcome.steps],
                         ['rejected', 'accepted', 'rejected', 'accepted'])
        self.assertEqual(outcome.steps[0].before, outcome.steps[0].selected)
        self.assertEqual(outcome.steps[2].before, outcome.steps[2].selected)
        self.assertEqual(len(outcome.observations), 3)
        self.assertEqual([event[1] for event in fixture.events if event[0] == 'execute'], ['data', 'model'])

    def test_retained_candidate_and_no_ops_do_not_trigger_recompilation(self):
        fixture = LabelingDomain()
        policy = ProposalPolicy(fixture.diagnose, lambda request, signal, diagnosis: {
            'skip': NoOpProposal(), 'same': HarnessProposal({'normalize': signal['normalize']}),
            'wrong': DataProposal({'token': 'invoice'}),
        }.get(request.request_id) or fixture.propose(request, signal, diagnosis))
        result = fixture.run(*(HarnessRequest(label) for label in (
            'enable', 'disable', 'skip', 'same', 'wrong',
        )), policy=policy)
        self.assertEqual(len(result.observations), 2)
        self.assertTrue(result.selected.harness['normalize'])
        self.assertEqual([step.evidence['stages'][4]['outcome'] for step in result.steps],
                         ['changed', 'changed', 'skipped', 'no_op', 'skipped'])
        self.assertEqual([step.evidence['stages'][5]['decision'] for step in result.steps],
                         ['promoted', 'retained', 'retained', 'retained', 'retained'])
        self.assertEqual([event[1] for event in fixture.events if event[0] == 'validate'], ['enable', 'disable', 'same'])
        self.assertEqual([event[1] for event in fixture.events if event[0] == 'select'], ['enable', 'disable'])
        self.assertEqual([step.artifact for step in result.steps], [{'normalize': True}] * 5)
        for step in result.steps:
            validate_kernel_evidence(step.evidence)

    def test_selector_is_authoritative_without_kernel_score_policy(self):
        fixture = LabelingDomain()
        fixture.initial = replace(fixture.initial, harness={'normalize': True})
        domain = replace(fixture.domain, harness=replace(fixture.domain.harness, select=lambda _: Selection('promote')))
        result = fixture.run(HarnessRequest('fixed-choice'), domain=domain)
        self.assertEqual([observation.signal['score'] for observation in result.observations], [2, 1])
        self.assertEqual(result.steps[0].evidence['stages'][5]['decision'], 'promoted')

    def test_raw_json_signal_values_have_unambiguous_evidence(self):
        fixture = LabelingDomain()
        signal = '1' * 64  # A legitimate value, not a supplied precomputed reference.
        domain = replace(fixture.domain, compile=lambda state: signal)
        policy = ProposalPolicy(lambda request, observed: None, lambda request, observed, diagnosis: NoOpProposal())
        run = fixture.run(DataRequest('skip'), domain=domain, policy=policy)
        stages = run.steps[0].evidence['stages']
        self.assertEqual(stages[0]['signal_sha256'], sha256(json_bytes(signal)).hexdigest())
        self.assertEqual(stages[1]['diagnosis_sha256'], sha256(json_bytes(None)).hexdigest())
        validate_kernel_evidence(run.steps[0].evidence)

    def test_order_and_authority_are_not_inferred_or_replaced(self):
        fixture = LabelingDomain()
        ordered = (HarnessRequest('h'), ModelRequest('m'), DataRequest('d'))
        result = fixture.run(*ordered)
        self.assertEqual([step.request for step in result.steps], list(ordered))
        self.assertEqual([event[1] for event in fixture.events if event[0] == 'execute'], ['harness', 'data'])
        self.assertFalse(fixture.fits)
        self.assertNotIn('invoice', result.selected.model)
        fixture = LabelingDomain()
        with self.assertRaisesRegex(TypeError, 'typed'):
            fixture.run('data')
        with self.assertRaisesRegex(TypeError, 'dedicated Model fit authority'):
            fixture.run(ModelRequest('m'), domain=replace(fixture.domain, model=fixture.domain.data))
        self.assertEqual(fixture.events, [])

    def test_domain_exception_is_not_retried_or_rerouted(self):
        fixture = LabelingDomain()

        def failed_execution(state, approved):
            fixture.events.append(('failed', approved))
            raise LookupError('fixed backend unavailable')

        broken = replace(fixture.domain, data=replace(fixture.domain.data, execute=failed_execution))
        with self.assertRaisesRegex(LookupError, 'backend unavailable'):
            fixture.run(DataRequest('one'), HarnessRequest('two'), domain=broken)
        self.assertEqual(fixture.events, [('compile', 'initial'), ('diagnose', 'one'), ('propose', 'one'),
                                          ('validate', 'one'), ('failed', 'invoice')])

    def test_no_requests_compiles_initial_state_only(self):
        fixture = LabelingDomain()
        result = fixture.run()
        self.assertEqual(result.selected, fixture.initial)
        self.assertEqual(result.steps, ())
        self.assertEqual(len(result.observations), 1)
        self.assertEqual(fixture.events, [('compile', 'initial')])


if __name__ == '__main__':
    unittest.main()
