"""The competition integer verifier at each of its three answer ranges.

    PYTHONPATH=src python -m unittest verification.test_competition_integer
"""
import unittest

from rsicomposer.labs.math.verifiers import CompetitionIntegerVerifier, build_verifier


class CompetitionIntegerTest(unittest.TestCase):
    def test_each_range_has_its_own_name_format_and_bound(self):
        for maximum in (999, 99999, 99999999):
            with self.subTest(maximum=maximum):
                verifier = build_verifier({'name': 'competition_integer', 'maximum': maximum})
                self.assertEqual(verifier.name, f'competition-integer-0-{maximum}-v1')
                self.assertIn(f'from 0 through {maximum}', verifier.answer_format)
                self.assertEqual(verifier.parse(f'so \\boxed{{{maximum}}}'), maximum)
                self.assertIsNone(verifier.parse(f'so \\boxed{{{maximum + 1}}}'))
                self.assertIsNone(verifier.parse_reference(maximum + 1))

    def test_the_large_range_grades_answers_beyond_aime(self):
        verifier = CompetitionIntegerVerifier(99999999)
        self.assertEqual(verifier.parse_reference('33124147'), 33124147)
        self.assertEqual(verifier.parse('The answer is \\boxed{33124147}.'), 33124147)
        self.assertIsNone(CompetitionIntegerVerifier(999).parse_reference('33124147'))

    def test_other_ranges_are_refused(self):
        for maximum in (100, 1000, 10 ** 9, '999'):
            with self.subTest(maximum=maximum), self.assertRaises(ValueError):
                CompetitionIntegerVerifier(maximum)


if __name__ == '__main__':
    unittest.main()
