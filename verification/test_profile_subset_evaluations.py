"""Host profile history: an evaluation of selected items is screening, not a measurement."""
import unittest

from rsicomposer.api import Invariant, MetricSpec, OperationCall, OperationResult
from rsicomposer.algorithms.shared.search_registry import SearchRegistry
from rsicomposer.runtime.orchestration.profiles import ProfileBinding


class _SearchLab(SearchRegistry):
    """The shared artifact-search registry, with the Host candidate-history invariants switched on."""

    def __init__(self):
        self._search_init()

    def describe(self):
        return self._search_specs()

    def primary_metric(self):
        return MetricSpec('accuracy', 'maximize', 'fixture/v1')

    def invariants(self):
        return (*super().invariants(), Invariant.measured_selection(), Invariant.min_candidates(1))

    def candidate_identity_fields(self):
        return {'evaluate': ('candidate_id',), 'select': ('candidate_id',)}


def _evaluation(candidate, indices, *, baseline=False):
    call = OperationCall('evaluate', {'candidate_id': candidate, 'split': 'search', 'indices': indices,
                                      'baseline': baseline})
    result = OperationResult('scored', (), False, data={
        'candidate_id': candidate, 'valid': True, 'scored': True, 'scores': [1], 'trace_refs': [], 'feedback': [],
        'quality_metrics': {'accuracy': 1.0}, 'baseline': baseline}, call_id=call.call_id)
    return call, result


class SubsetEvaluationTests(unittest.TestCase):
    def setUp(self):
        lab = _SearchLab()
        self.binding = ProfileBinding('search', lab, lab.describe())

    def observe(self, candidate, indices, **options):
        call, result = _evaluation(candidate, indices, **options)
        self.binding.check(call)
        self.binding.observe(call, self.binding.validate_result(call, result))

    def select(self, candidate):
        self.binding.check(OperationCall('select', {'candidate_id': candidate}))

    def test_subset_evaluation_neither_measures_nor_counts_a_candidate(self):
        self.observe('base', [0, 1], baseline=True)
        # A subset baseline still satisfies baseline_before, as before this rule.
        self.assertTrue(self.binding.baseline)
        self.observe('challenger', [2])
        self.assertEqual((self.binding.measured, self.binding.candidates, self.binding.baseline_candidates),
                         (set(), set(), set()))
        for candidate in ('base', 'challenger'):
            with self.subTest(candidate=candidate), self.assertRaisesRegex(ValueError, 'successfully measured'):
                self.select(candidate)
        final = OperationCall('evaluate', {'candidate_id': 'challenger', 'split': 'test', 'indices': None})
        with self.assertRaisesRegex(ValueError, 'at least 1 measured candidates'):
            self.binding.check(final, finishing=True)
        # The same candidate on the whole split (indices null) is measured and selectable.
        self.observe('challenger', None)
        self.assertEqual((self.binding.measured, self.binding.candidates), ({'challenger'}, {'challenger'}))
        self.select('challenger')
        self.binding.check(final, finishing=True)

    def test_task_ids_select_items_too(self):
        call = OperationCall('evaluate', {'candidate_id': 'one', 'split': 'search', 'indices': None,
                                          'task_ids': ['a']})
        result = OperationResult('scored', (), False, data={
            'candidate_id': 'one', 'valid': True, 'scored': True, 'scores': [1], 'trace_refs': [], 'feedback': [],
            'quality_metrics': {'accuracy': 1.0}}, call_id=call.call_id)
        self.binding.observe(call, self.binding.validate_result(call, result))
        self.assertEqual(self.binding.measured, set())


if __name__ == '__main__':
    unittest.main()
