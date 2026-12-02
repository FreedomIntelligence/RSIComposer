"""Exercise DRSI's proposal wire format, rejection boundary and host call budget."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from rsicomposer.algorithms.drsi.proposer import PromptProposer, SEED_RULE
from rsicomposer.api import (
    AccountedModelBackend, BackendBinding, BudgetExhausted, GenerationResponse, HostBudget,
    MetricSpec, ModelRef, ModelResponseError, ModelTransportError, TokenUsage, build_serving_backend,
)


class PromptProposerTest(unittest.TestCase):
    def setUp(self):
        self.model = ModelRef('fixture', 'proposer', 'unit-v1')
        self.models = Mock(spec=['generate'])
        self.context = SimpleNamespace(roles={'decision_maker': self.model}, models=self.models)
        self.task = 'Label each incoming message with its intent.'
        self.metric = MetricSpec('macro_f1', 'maximize', 'intent-v1')
        self.options = {'task_description': self.task, 'metric': self.metric, 'max_output_tokens': 64}
        self.proposer = PromptProposer(self.context, **self.options)

    def test_missing_decision_model_has_a_configuration_error(self):
        with self.assertRaisesRegex(ValueError, 'configured decision_maker'):
            PromptProposer(SimpleNamespace(roles={}), **self.options)

    def test_solver_and_rule_have_distinct_requests_and_response_fields(self):
        incumbent = 'Check the "units".\nThen verify independently.'
        for method, prefix, field in [(self.proposer.solver, 'DRSI solver proposal', 'instruction'),
                                      (self.proposer.mutation_rule, 'DRSI rule proposal', 'rule')]:
            with self.subTest(field=field):
                self.models.generate.return_value = GenerationResponse(
                    json.dumps({field: '  Compare two derivations.  '}), self.model, simulated=True)
                self.assertEqual(method(SEED_RULE, incumbent, []), 'Compare two derivations.')
                request, = self.models.generate.call_args.args
                self.assertEqual(request.system.splitlines()[0], prefix)
                self.assertEqual((request.model, request.role, request.max_output_tokens, request.temperature),
                                 (self.model, 'decision_maker', 64, 0.7))
                self.assertEqual(json.loads(request.prompt), {'task_description': self.task,
                                 'metric': {'name': 'macro_f1', 'direction': 'maximize'},
                                 'incumbent': incumbent, 'mutation_rule': SEED_RULE, 'development_history': []})
        self.assertEqual(self.models.generate.call_count, 2)

    def test_rejects_malformed_truncated_and_overlong_replies(self):
        good = '{"instruction":"check the sign"}'
        cases = [(good, {'finish_reason': 'length'}), (good, {'usage': TokenUsage(output_tokens=65)}),
                 ('{"rule":"wrong field"}', {}), ('{"instruction":1}', {}), ('{"instruction":"   "}', {}),
                 ('{"instruction":"first","instruction":"second"}', {}), ('{"instruction":"x","extra":1}', {}),
                 ('["instruction", "x"]', {}), (good + ' trailing', {}), (good[:-1], {}),
                 (json.dumps({'instruction': 'x' * 2049}), {}), (' ' * 32768 + good, {})]
        for text, options in cases:
            with self.subTest(prefix=text[:40], options=options):
                self.models.generate.return_value = GenerationResponse(text, self.model, simulated=True, **options)
                self.assertIsNone(self.proposer.solver(SEED_RULE, 'Solve carefully.', []))

    def test_content_errors_are_rejections_and_service_failures_propagate(self):
        for reason in ('output_truncated', 'empty_response', 'empty_or_invalid_content'):
            self.models.generate.side_effect = ModelResponseError('unusable reply', reason=reason)
            self.assertIsNone(self.proposer.mutation_rule(SEED_RULE, 'Solve carefully.', []))
        for error in [ModelTransportError('endpoint unavailable'), ModelResponseError('model identity mismatch')]:
            self.models.generate.side_effect = error
            with self.assertRaises(type(error)) as raised:
                self.proposer.mutation_rule(SEED_RULE, 'Solve carefully.', [])
            self.assertIs(raised.exception, error)

    def test_builtin_mock_spends_budget_even_when_it_cannot_propose(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            transport = build_serving_backend(BackendBinding('fixture', 'mock'))
            account = AccountedModelBackend(transport, None, root / 'account', max_calls=4, max_input_tokens=None)
            account.host_budget = HostBudget(root / 'budget', {'model_calls': 1})
            self.context.models = account
            proposer = PromptProposer(self.context, **self.options)
            self.assertIsNone(proposer.solver(SEED_RULE, 'Solve carefully.', []))
            with self.assertRaises(BudgetExhausted):
                proposer.mutation_rule(SEED_RULE, 'Solve carefully.', [])
            self.assertEqual(account.calls, 1)
            self.assertEqual(account.host_budget.remaining()['model_calls'], 0)


if __name__ == '__main__':
    unittest.main()
