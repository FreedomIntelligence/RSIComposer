"""Boundaries of the one-pair parent, independent of the CLI integration fixture."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from rsicomposer.algorithms.drsi import INSTRUCTION
from rsicomposer.algorithms.drsi.reflection_parent import (
    AdoptedReflectionPolicy, METRIC, ReflectionParentPolicy, _terminal, _version, _winner, validate_parent_config,
)
from rsicomposer.api import DecisionInput, ExecutionStatus, ModelRef, OperationResult


class ReflectionParentTest(unittest.TestCase):
    def setUp(self):
        self.config = {'trial_lab': {'manifest': 'manifest-dev-2024-2025.json', 'split_roles': {'dev': 'dev'},
                                     'primary_metric': {'aggregate': 'pooled-accuracy'}},
                       'trial_budget': {'seconds': 14400, 'model_calls': 64}}
        model = ModelRef('chat', 'Qwen/Qwen3.5-9B', 'unit-test')
        self.context = SimpleNamespace(roles={'actor': model, 'decision_maker': model}, models=Mock(),
                                       lab_catalog=Mock(), evidence_view=Mock(), record=Mock())
        self.context.lab_catalog.primary_metric.return_value = METRIC
        self.context.evidence_view.return_value.events.return_value = ()
        self.window = DecisionInput('bounded comparison')

    def test_strict_order_and_unmeasured_controls(self):
        # Order comparisons only, with equality checked at both boundaries.
        for (seed, old, new), expected in [((1, 2, 3), 'new'), ((2, 1, 3), 'new'),
                ((2, 3, 3), 'old'), ((3, 2, 3), 'parent_seed'), ((3, 3, 2), 'parent_seed'),
                ((1, None, 3), 'parent_seed'), ((1, 2, None), 'old'), ((1, None, None), 'parent_seed')]:
            with self.subTest(order=(seed, old, new)):
                self.assertEqual(_winner(seed, old, new), expected)

    def test_checkpoint_preserves_one_full_seed_request(self):
        parent = ReflectionParentPolicy(self.context, self.config)
        call, = parent.decide(self.window).operations
        self.assertEqual((call.name, call.arguments), ('math.evaluate', {'split': 'dev', 'instruction': INSTRUCTION}))
        resumed = ReflectionParentPolicy(self.context, self.config)
        resumed.restore(parent.state())
        waiting = resumed.decide(DecisionInput('waiting', pending=(call.call_id,)))
        self.assertEqual(waiting.kind, 'wait')
        failure = OperationResult('Unavailable', (), False, ExecutionStatus.FAILED,
                                  error='evaluation unavailable', call_id=call.call_id)
        self.assertEqual(resumed.decide(DecisionInput('failed seed', feedbacks=(failure,))).kind, 'finish')
        self.assertEqual(resumed.decide(self.window).kind, 'finish')
        self.assertIsNone(resumed.report()['baseline'])
        self.assertEqual(resumed.report()['adoption']['status'], 'not_requested')
        self.context.models.generate.assert_not_called()

    def test_config_requires_dev_only_pooled_math_and_finite_child_limits(self):
        validate_parent_config(self.config)
        for field, value in [('split_roles', {'dev': 'dev', 'test': 'sealed'}),
                             ('primary_metric', {'benchmark': 'aime2024'})]:
            invalid = deepcopy(self.config)
            invalid['trial_lab'][field] = value
            with self.assertRaises(ValueError):
                validate_parent_config(invalid)
        for limits in ({'model_calls': 64}, {'seconds': 60}, {'seconds': float('inf'), 'model_calls': 64}):
            with self.assertRaises(ValueError):
                validate_parent_config({**self.config, 'trial_budget': limits})

    def test_version_identity_covers_rule_and_common_input(self):
        original = {'rule': 'Keep units explicit.', 'task_description': 'Check units.'}
        self.assertEqual(_version(original), _version(dict(reversed(list(original.items())))))
        for patch in ({'rule': 'Check the sign.'}, {'task_description': 'Check signs.'}):
            self.assertNotEqual(_version(original).version_id, _version({**original, **patch}).version_id)

    def test_unrelated_job_result_cannot_be_a_measurement(self):
        call = OperationResult('No matching job', (), False, call_id='unrelated')
        with self.assertRaisesRegex(ValueError, 'Child job'):
            _terminal({'calls': {'start': 'original-start'}}, call, self.config['trial_budget'])

    def test_top_level_trial_requires_actual_host_activation(self):
        successor = AdoptedReflectionPolicy(self.context, {'rule': 'Check the result.'})
        self.assertEqual(successor.report()['phase'], 'awaiting_host_activation')
        with self.assertRaisesRegex(ValueError, 'parent handoff'):
            successor.decide(self.window)
        self.context.models.generate.assert_not_called()
        self.assertFalse(successor.state()['finished'])


if __name__ == '__main__':
    unittest.main()
