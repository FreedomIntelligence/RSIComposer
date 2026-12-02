"""The paired release decision compares frozen outcomes, not just aggregate scores."""
from unittest import TestCase

from rsicomposer.algorithms.meta_rsi.aime_release import compare, make_measurement, validate_release_options


class PairedReleaseTests(TestCase):
    protocol = '9' * 64

    def measurement(self, outcomes, digit, protocol=None, ids=None):
        return make_measurement('metarsi-' + digit * 64, protocol or self.protocol,
            [{'id': item, 'correct': ok} for item, ok in zip(ids or range(len(outcomes)), outcomes, strict=True)])

    def test_regression_cap_precedes_aggregate_gain(self):
        before = self.measurement([True, True, False, False, False], '1')
        after = self.measurement([False, True, True, True, True], '2')
        decision = compare(before, after, {'max_regression_fraction': 0.1})
        self.assertEqual((decision['gained'], decision['regressed'], decision['delta']), (3, 1, .4))
        self.assertEqual((decision['eligible'], decision['reason']), (False, 'regression_limit'))
        self.assertTrue(compare(before, after, {'max_regression_fraction': .2})['eligible'])
        self.assertFalse(compare(before, after, {'min_gain': .4})['eligible'])

    def test_equivalent_reconciliation_does_not_admit_a_loss(self):
        before = self.measurement([True, False], '1')
        equal = self.measurement([True, False], '2')
        lost = self.measurement([False, False], '3')
        self.assertFalse(compare(before, equal, {})['eligible'])
        self.assertEqual(compare(before, equal, {}, equivalent_reconciliation=True)['basis'],
                         'equivalent_reconciliation')
        self.assertFalse(compare(before, lost, {}, equivalent_reconciliation=True)['eligible'])

    def test_equal_size_cohort_and_same_release_id_are_not_paired(self):
        before = self.measurement([True, False], '1')
        for mismatch in (self.measurement([True, True], '2', ids=[5, 6]),
                         self.measurement([True, True], '2', protocol='8' * 64),
                         self.measurement([True, True], '1')):
            with self.subTest(mismatch=mismatch), self.assertRaises(ValueError):
                compare(before, mismatch, {})

    def test_duplicate_id_and_untyped_config_fail_closed(self):
        with self.assertRaises(ValueError):
            self.measurement([True, True], '1', ids=[3, 3])
        for value in ({'max_regression_fraction': float('nan')}, {'min_gain': True}, {'margin': 0}):
            with self.assertRaises(ValueError):
                validate_release_options(value)
