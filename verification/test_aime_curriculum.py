"""Pure AIME curriculum coverage and typed witness checks, without training or data mounts."""
from collections import Counter
from copy import deepcopy
from itertools import combinations
import json
from math import comb
import unittest
from unittest.mock import patch

from rsicomposer.algorithms.meta_rsi import aime_curriculum as curriculum
from rsicomposer.algorithms.meta_rsi import aime_domain_policy as domain


SPEC = {'family': domain.FAMILY, 'values': [18, 1, 4, 7, 10, 11, 15, 3, 20],
        'size': 3, 'modulus': 23, 'residue': 9}


def plan(row_lanes, **overrides):
    return curriculum.plan_curriculum(row_lanes, **{'seed': 23, 'round_number': 3, **overrides})


class CurriculumTests(unittest.TestCase):
    def test_wide_order_covers_every_row_once_including_the_exact_tail(self):
        lanes = (curriculum.FRONTIER, curriculum.RECOVERED, curriculum.ALREADY_HELD, curriculum.REPLAY)
        for count in (0, 1, 15, 16, 17, 228, 256, 288):
            with self.subTest(count=count):
                rows = {f'row-{i:03d}': lanes[i % len(lanes)] for i in range(count)}
                result = plan(rows, min_retention=0)
                self.assertEqual(result['batch_size'], 16)
                self.assertEqual(len(result['batches']), (count + 15) // 16)
                flattened = [item for batch in result['batches'] for item in batch]
                self.assertEqual(flattened, result['ordered_row_ids'])
                self.assertEqual(Counter(flattened), Counter(rows.keys()))
                if count:
                    self.assertTrue(all(len(batch) == 16 for batch in result['batches'][:-1]))
                    self.assertEqual(len(result['batches'][-1]), count % 16 or 16)

    def test_retention_is_exact_distinct_and_independent_of_fit_order(self):
        rows = {**{f'held-{i}': curriculum.ALREADY_HELD for i in range(24)},
                **{f'new-{i}': curriculum.FRONTIER for i in range(4)},
                'recovered': curriculum.RECOVERED, 'inherited': curriculum.REPLAY}
        baseline = plan(rows, min_retention=5)
        monitors = baseline['retention_monitor_ids']
        self.assertEqual(len(set(monitors)), 5)
        self.assertTrue(all(rows[ident] == curriculum.ALREADY_HELD for ident in monitors))
        self.assertTrue(set(monitors) <= set(baseline['ordered_row_ids']))
        self.assertEqual(baseline, plan(dict(reversed(list(rows.items()))), min_retention=5))
        increased = plan(rows, min_retention=7)
        self.assertEqual(increased['retention_monitor_ids'][:5], monitors)
        self.assertEqual(increased['batches'], baseline['batches'])
        self.assertEqual(plan({**rows, 'new-later': curriculum.FRONTIER}, min_retention=5)['retention_monitor_ids'],
                         monitors)
        self.assertNotEqual(plan(rows, seed=24, min_retention=5)['ordered_row_ids'], baseline['ordered_row_ids'])
        self.assertNotEqual(plan(rows, round_number=4, min_retention=5)['retention_monitor_ids'], monitors)

    def test_rank_spacing_breaks_ties_by_lanes_without_front_loading_replay(self):
        rows = {'f': curriculum.FRONTIER, 'r': curriculum.RECOVERED, 'h': curriculum.ALREADY_HELD,
                'replay-1': curriculum.REPLAY, 'replay-2': curriculum.REPLAY}
        result = plan(rows)
        self.assertEqual(result['ordered_row_ids'][1:4], ['f', 'r', 'h'])
        self.assertEqual(result['retention_monitor_ids'], ['h'])
        self.assertEqual({result['ordered_row_ids'][0], result['ordered_row_ids'][-1]}, {'replay-1', 'replay-2'})

    def test_invalid_args_and_retention_shortfall_fail_closed(self):
        class DuplicateRows(dict):
            def items(self):
                return [('duplicate', curriculum.RECOVERED), ('duplicate', curriculum.ALREADY_HELD)]

        one_held = {'h': curriculum.ALREADY_HELD, 'nr': curriculum.REPLAY, 'r': curriculum.RECOVERED}
        for rows, options in (([], {}), (DuplicateRows(), {}), ({'': curriculum.REPLAY}, {}), ({'x': 'unverified'}, {}),
                              ({'x': []}, {}), ({1: curriculum.REPLAY}, {}), (one_held, {'seed': True}),
                              (one_held, {'round_number': -1}), (one_held, {'min_retention': True}),
                              (one_held, {'min_retention': -1})):
            with self.subTest(rows=rows, options=options), self.assertRaises(ValueError):
                plan(rows, **options)
        with self.assertRaisesRegex(ValueError, 'independently already-held'):
            plan(one_held, min_retention=2)
        with self.assertRaisesRegex(ValueError, 'independently already-held'):
            plan({'r': curriculum.RECOVERED})
        self.assertEqual(plan({'r': curriculum.RECOVERED}, min_retention=0)['retention_monitor_ids'], [])

    def test_persisted_plan_binds_lane_labels_even_if_output_order_is_unchanged(self):
        rows = {'r': curriculum.RECOVERED, 'h': curriculum.ALREADY_HELD}
        baseline = json.loads(json.dumps(plan(rows)))
        curriculum.check_curriculum(baseline, rows, seed=23, round_number=3)
        relabeled = {**rows, 'r': curriculum.FRONTIER}
        self.assertEqual(plan(relabeled)['ordered_row_ids'], baseline['ordered_row_ids'])
        with self.assertRaises(ValueError):
            curriculum.check_curriculum(baseline, relabeled, seed=23, round_number=3)
        for malformed in ({**baseline, 'min_retention': True}, {**baseline, 'batches': [['r', 'r']]},
                          {**baseline, 'batches': [['h', 'r']]}, {**baseline, 'retention_monitor_ids': ['r']},
                          {**baseline, 'rule': 'other'}, {**baseline, 'surprise': []}):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                curriculum.check_curriculum(malformed, rows, seed=23, round_number=3)


class StructuredSubsetResidueTests(unittest.TestCase):
    def test_full_dp_histograms_match_independent_enumeration(self):
        cases = [SPEC, {**SPEC, 'modulus': 24, 'size': 6},
                 {**SPEC, 'values': list(range(0, 28, 2)), 'modulus': 31, 'size': 7}]
        for spec in cases:
            with self.subTest(spec=spec):
                task = domain.canonical_task(spec)
                problem, provenance = domain.materialize_task(spec)
                counted = Counter(sum(subset) % task['modulus'] for subset in combinations(task['values'], task['size']))
                certificate = curriculum.derive_subset_residue_certificate(spec)
                self.assertEqual(certificate['histogram'], [counted[r] for r in range(task['modulus'])])
                self.assertEqual(sum(certificate['histogram']), comb(len(task['values']), task['size']))
                self.assertEqual(certificate['spec_sha256'], provenance['spec_sha256'])
                self.assertEqual(curriculum.check_subset_residue_certificate(spec, certificate), int(problem.answer))
                self.assertEqual(curriculum.subset_residue_spec_from_id(problem.id), task)

    def test_dp_and_typed_id_decoder_do_not_call_reference_enumerator(self):
        problem, _ = domain.materialize_task(SPEC)
        aliases = {**SPEC, 'values': list(reversed(SPEC['values'])), 'size': len(SPEC['values']) - SPEC['size'],
                   'residue': (sum(SPEC['values']) - SPEC['residue']) % SPEC['modulus']}
        with patch.object(domain, 'combinations', side_effect=AssertionError('enumerator must be independent')):
            spec = curriculum.subset_residue_spec_from_id(problem.id)
            certificate = curriculum.derive_subset_residue_certificate(spec)
            self.assertEqual(curriculum.derive_subset_residue_certificate(aliases), certificate)
            self.assertEqual(curriculum.check_subset_residue_certificate(aliases, certificate), int(problem.answer))
        self.assertIsNone(curriculum.subset_residue_spec_from_id('an-original-train-id'))
        for invalid in (problem.id[:-1] + ('0' if problem.id[-1] != '0' else '1'), problem.id + '0',
                        f'aime-{domain.FAMILY}-invalid'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                curriculum.subset_residue_spec_from_id(invalid)

    def test_checker_rejects_a_wrong_non_target_cell_even_if_sum_and_answer_match(self):
        cert = curriculum.derive_subset_residue_certificate(SPEC)
        wrong = deepcopy(cert)
        target = domain.canonical_task(SPEC)['residue']
        source = next(i for i, count in enumerate(wrong['histogram']) if i != target and count > 0)
        destination = next(i for i in range(len(wrong['histogram'])) if i not in {target, source})
        wrong['histogram'][source] -= 1
        wrong['histogram'][destination] += 1
        self.assertEqual(sum(wrong['histogram']), sum(cert['histogram']))
        self.assertEqual(wrong['histogram'][target], cert['histogram'][target])
        for invalid in (wrong, {**cert, 'histogram': [True, *cert['histogram'][1:]]},
                        {**cert, 'histogram': [float(cert['histogram'][0]), *cert['histogram'][1:]]},
                        {**cert, 'histogram': tuple(cert['histogram'])},
                        {**cert, 'histogram': cert['histogram'][:-1]}, {**cert, 'rule': 'other'},
                        {**cert, 'spec_sha256': 'f' * 64}, {**cert, 'rationale': 'unverified prose'}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                curriculum.check_subset_residue_certificate(SPEC, invalid)
        distinct = {**SPEC, 'values': [*SPEC['values'][:-1], 6]}
        with self.assertRaisesRegex(ValueError, 'task identity'):
            curriculum.check_subset_residue_certificate(distinct, cert)

    def test_compact_completion_requires_both_histogram_and_correct_terminal_box(self):
        problem, _ = domain.materialize_task(SPEC)
        certificate = curriculum.derive_subset_residue_certificate(SPEC)
        completion = curriculum.render_subset_residue_completion(SPEC, certificate)
        self.assertLess(len(completion), 192)
        self.assertEqual(curriculum.check_subset_residue_completion(SPEC, completion), certificate)
        self.assertEqual(curriculum.check_subset_residue_completion(SPEC, completion.replace('\n', '\r\n')),
                         certificate)
        self.assertTrue(problem.verifier.check(completion, problem.answer).correct)
        prose = 'Unsupported argument. ' + completion.splitlines()[-1]
        self.assertTrue(problem.verifier.check(prose, problem.answer).correct)
        bad_box = completion.splitlines()[0] + f'\n\\boxed{{{int(problem.answer) + 1}}}'
        wrong_histogram = 'Residue histogram: ' + json.dumps([0] * SPEC['modulus']) + '\n' + completion.splitlines()[-1]
        for invalid in (prose, bad_box, wrong_histogram, 'Introduction\n' + completion, completion + '\nExtra',
                        chr(0) + completion, 'Residue histogram: [01,2]\n\\boxed{2}',
                        'Residue histogram: [true,false]\n\\boxed{2}', ' ' * 512 + completion, None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                curriculum.check_subset_residue_completion(SPEC, invalid)


if __name__ == '__main__':
    unittest.main()
