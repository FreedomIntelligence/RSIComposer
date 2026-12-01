"""The opt-in Diagnose exchange is state-bound, label-free, and advisory."""
from copy import deepcopy
from dataclasses import FrozenInstanceError
import json
import unittest

from rsicomposer.algorithms.meta_rsi import aime, aime_diagnosis as diagnosis
from rsicomposer.algorithms.meta_rsi.engine import digest
from rsicomposer.algorithms.meta_rsi.kernel_evidence import operator_card


STATE = 'a' * 64
OTHER_STATE = 'b' * 64
SECRET = 'private item identity, prompt, label, completion, or strategy'
METRICS = aime.metrics('candidate:' + SECRET, 'validation', 'protocol:' + SECRET, 8, 2, 1, 2, 1)


def record(status, *, parsed=False, correct=False, finish=None):
    return dict(status=status, parsed=parsed, correct=correct, finish_reason=finish,
                id=SECRET, question=SECRET, expected=SECRET, predicted=SECRET,
                completion=SECRET, tool={'name': SECRET}, benchmark=SECRET)


def project():
    return diagnosis.project_evidence(
        development={'validation': {**METRICS, 'nonmetric': SECRET}},
        train_records=[record('incorrect', parsed=True), record('verification_failed'),
                       record('truncated', finish='prompt_budget'), record('invalid_format'),
                       record('correct', parsed=True, correct=True)],
        held_records=[record('correct', parsed=True, correct=True), record('incorrect', parsed=True)],
    )


def request(operator, evidence, state=STATE):
    messages = diagnosis.proposal_messages(operator, state_sha256=state, evidence=evidence)
    return json.loads(messages[1]['content'])


def reply(view, *hypotheses):
    return {'request_sha256': view['request_sha256'], 'hypotheses': list(hypotheses),
            'protected_checks': view['protected_checks'].copy()}


def hypothesis(view, rank, gap, *refs):
    return dict(rank=rank, gap=gap, focus=view['allowed_hypotheses'][gap][0], evidence=list(refs))


class ProjectionTests(unittest.TestCase):
    def test_known_counters_conserve_population_and_never_infer_causal_failures(self):
        evidence = project()
        self.assertEqual(evidence['train'], dict(count=5, verified_held=1, verified_failure=1,
            format_failure=1, truncated=1, prompt_overlength=1, verification_failure=1,
            knowledge_failure=None, reasoning_failure=None))
        self.assertEqual(evidence['held'], dict(count=2, verified_held=1, verified_failure=1,
            format_failure=0, truncated=0, prompt_overlength=0, verification_failure=0,
            knowledge_failure=None, reasoning_failure=None))
        self.assertEqual(evidence['validation'], dict(count=8, verified_held=2, verified_failure=3,
            format_failure=1, truncated=2, prompt_overlength=1, verification_failure=None,
            knowledge_failure=None, reasoning_failure=None))
        self.assertIsNone(evidence['search'])
        self.assertEqual(diagnosis.project_evidence(), dict.fromkeys(('search', 'validation', 'train', 'held')))
        messages = diagnosis.proposal_messages('data', state_sha256=STATE, evidence=evidence)
        self.assertEqual([item['role'] for item in messages], ['system', 'user'])
        self.assertNotIn(SECRET, json.dumps(messages))
        self.assertNotIn('candidate_id', messages[1]['content'])
        self.assertIn('not causal conclusions', messages[0]['content'])

    def test_missing_instrumentation_is_distinct_from_zero_and_field_types_are_checked(self):
        for malformed in ({'count': True}, {'count': 0}, {'correct': False}, {'invalid_format': 8},
                          {'truncated': -1}, {'prompt_overlength': 3}, {'count': float('inf')}):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                diagnosis.project_evidence(development={'search': {**METRICS, **malformed}})
        with self.assertRaises(ValueError):
            diagnosis.project_evidence(development={'test': METRICS})
        for invalid in (record('correct', parsed=True), record('incorrect'), record('answered'),
                        record('invalid_format', finish='prompt_budget'),
                        record('correct', parsed=1, correct=True), record('verification_failed', parsed=True)):
            with self.subTest(status=invalid['status']), self.assertRaises(ValueError):
                diagnosis.project_evidence(train_records=[invalid])

    def test_unprojected_and_forged_aggregates_are_rejected_by_both_entry_points(self):
        evidence = project()
        view = request('model', evidence)
        text = json.dumps(reply(view))
        malformed = [None, {'validation': METRICS}, {**evidence, 'test': METRICS}]
        for scope, field, value in (
            ('validation', 'count', True), ('validation', 'verification_failure', 0),
            ('validation', 'knowledge_failure', 3), ('validation', 'reasoning_failure', 3),
            ('validation', 'verified_failure', 4), ('held', 'verified_held', SECRET),
            ('train', 'prompt_overlength', 4), ('train', 'verification_failure', None),
            ('train', 'tool_data', {'prompt': SECRET}),
        ):
            variant = deepcopy(evidence)
            variant[scope][field] = value
            malformed.append(variant)
        for i, variant in enumerate(malformed):
            with self.subTest(case=i), self.assertRaises(ValueError):
                diagnosis.proposal_messages('model', state_sha256=STATE, evidence=variant)
            with self.subTest(case=i), self.assertRaises(ValueError):
                diagnosis.parse('model', text, state_sha256=STATE, evidence=variant)


class TypedDiagnosisTests(unittest.TestCase):
    def setUp(self):
        self.evidence = project()
        self.view = request('harness', self.evidence)
        self.hypotheses = [hypothesis(self.view, 1, 'format', 'validation.format_failure'),
                           hypothesis(self.view, 2, 'reasoning', 'train.verified_failure'),
                           hypothesis(self.view, 3, 'retention', 'held.verified_held')]

    def parse(self, payload, *, state=STATE, evidence=None, operator='harness'):
        return diagnosis.parse(operator, payload if isinstance(payload, str) else json.dumps(payload),
                               state_sha256=state, evidence=self.evidence if evidence is None else evidence)

    def test_actions_are_operator_specific_and_protected_peers_never_become_writable(self):
        actions = {'data': 'synthesize_tasks', 'harness': 'patch_harness', 'model': 'fit_adapter'}
        purposes, focuses, request_hashes = set(), set(), set()
        for operator, action in actions.items():
            view = request(operator, self.evidence)
            named = hypothesis(view, 1, 'reasoning', 'validation.verified_failure')
            result = self.parse(reply(view, named), operator=operator)
            wire = result.to_dict()
            self.assertEqual(wire['operator'], operator)
            self.assertEqual(wire['action'], action)
            self.assertEqual(wire['hypotheses'], [named])
            self.assertEqual(result.protected_checks, operator_card(operator).protected_surfaces)
            self.assertNotIn(operator, result.protected_checks)
            self.assertTrue((actions.keys() - {operator}).issubset(result.protected_checks))
            self.assertTrue({'sealed_measurement', 'verifier', 'evaluator', 'promotion_rule',
                             'runtime_permissions'}.issubset(result.protected_checks))
            purposes.add(view['purpose'])
            focuses.add(named['focus'])
            request_hashes.add(view['request_sha256'])
        self.assertEqual((len(purposes), len(focuses), len(request_hashes)), (3, 3, 3))

    def test_valid_reply_is_immutable_and_canonically_hashed(self):
        wire = reply(self.view, *self.hypotheses)
        value = self.parse(wire)
        self.assertIsInstance(value, diagnosis.Diagnosis)
        self.assertIsInstance(value.hypotheses[0], diagnosis.Hypothesis)
        self.assertEqual(value.to_dict()['hypotheses'], self.hypotheses)
        self.assertEqual(value.sha256, digest(value.to_dict()))
        self.assertEqual(value.request_sha256, self.view['request_sha256'])
        self.assertEqual(value.state_sha256, STATE)
        with self.assertRaises(FrozenInstanceError):
            value.hypotheses[0].rank = 9
        detached = value.to_dict()
        detached['hypotheses'][0]['evidence'][0] = SECRET
        self.assertEqual(value.to_dict()['hypotheses'], self.hypotheses)
        canonical_wire = json.dumps(wire, sort_keys=True, indent=2)
        self.assertEqual(value.sha256, self.parse(canonical_wire).sha256)
        self.assertEqual(value.sha256, self.parse(wire, evidence=dict(reversed(list(self.evidence.items())))).sha256)
        self.assertNotEqual(value.sha256, self.parse(reply(self.view, self.hypotheses[0])).sha256)

    def test_wrong_state_evidence_operator_and_protected_checks_fail_closed(self):
        wire = reply(self.view, *self.hypotheses)
        changed = diagnosis.project_evidence(development={'validation': {**METRICS, 'correct': 3}})
        for kwargs in ({'state': OTHER_STATE}, {'evidence': changed}, {'operator': 'data'},
                       {'state': 'https://not-a-state'}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.parse(wire, **kwargs)
        for checks in (wire['protected_checks'][1:], wire['protected_checks'][::-1],
                       {key: True for key in wire['protected_checks']}, [*wire['protected_checks'], 'waive_verifier']):
            with self.subTest(checks=checks), self.assertRaises(ValueError):
                self.parse({**wire, 'protected_checks': checks})

    def test_only_pertinent_measured_observations_can_support_ranked_hypotheses(self):
        good = self.hypotheses[0]
        patches = [dict(rank=True), dict(rank=0), dict(rank=2), dict(focus='fit_adapter'),
                   dict(evidence=['validation.verified_held']), dict(evidence=['held.format_failure']),
                   dict(evidence=['search.format_failure']), dict(evidence=['test.format_failure']),
                   dict(evidence=['validation.knowledge_failure']), dict(evidence=[]),
                   dict(evidence=['validation.format_failure'] * 2), dict(evidence=[{}]),
                   dict(focus='reduce_prompt_pressure'), dict(knowledge_cause='proved'), dict(gap=[])]
        for patch in patches:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                self.parse(reply(self.view, {**good, **patch}))
        with self.assertRaises(ValueError):
            self.parse(reply(self.view, good, {**good, 'rank': 2, 'evidence': ['train.format_failure']}))
        with self.assertRaises(ValueError):
            self.parse(reply(self.view, *self.hypotheses, {**good, 'rank': 4}))
        verification = hypothesis(self.view, 1, 'verification', 'train.verification_failure')
        self.assertEqual(self.parse(reply(self.view, verification)).to_dict()['hypotheses'], [verification])
        with self.assertRaises(ValueError):
            self.parse(reply(self.view, {**verification, 'evidence': ['validation.verification_failure']}))

    def test_strict_bounded_json_and_explicit_abstention(self):
        empty = diagnosis.project_evidence()
        view = request('harness', empty)
        wire = reply(view)
        value = self.parse(wire, evidence=empty)
        self.assertEqual(value.hypotheses, ())
        weak = hypothesis(view, 1, 'retention', 'held.verified_held')
        with self.assertRaises(ValueError):
            self.parse(reply(view, weak), evidence=empty)
        wire_text = json.dumps(wire)
        valid = json.dumps(reply(self.view, self.hypotheses[0]))
        for malformed in (f'```json\n{wire_text}\n```', wire_text + ' {}',
                          '{"hypotheses":[],' + wire_text[1:], '{"commentary": true,' + wire_text[1:],
                          valid.replace('"rank": 1', '"rank": 1, "rank": 1'),
                          valid.replace('"rank": 1', '"rank": 1.0'), valid.replace('"rank": 1', '"rank": NaN'),
                          valid.replace('"rank": 1', '"rank": 1e0'), ' ' * 4096 + wire_text,
                          ' ' * 3500 + '🤔' * 500, '[' * 1100 + ']' * 1100):
            with self.subTest(prefix=malformed[:30]), self.assertRaises(ValueError):
                self.parse(malformed)


if __name__ == '__main__':
    unittest.main()
