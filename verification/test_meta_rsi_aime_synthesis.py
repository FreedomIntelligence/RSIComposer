"""The AIME synthesis author cannot choose a label or point to a dev source."""
from types import SimpleNamespace
import unittest

from rsicomposer.algorithms.meta_rsi.aime_synthesis import construct, propose, recover, source_key
from rsicomposer.labs.math.tasks import Problem
from rsicomposer.labs.math.verifiers import CompetitionIntegerVerifier
from rsicomposer.algorithms.meta_rsi.lab import MetaRSILab


class AIMESynthesisTests(unittest.TestCase):
    def test_reconstructs_pinned_training_lineage_without_exposing_answer(self):
        source = Problem('train-a', 'How many arrangements satisfy the conditions?', '718', 'train',
                         CompetitionIntegerVerifier(999), '718')
        item, lineage = construct(source, 3, 17)
        self.assertEqual(item.answer, '171')
        self.assertNotIn('171', item.prompt)
        self.assertNotIn('718', item.prompt)
        self.assertEqual(lineage['source_id'], source.id)
        self.assertEqual(recover(item.id, {source_key(source): source}), (item, lineage))
        with self.assertRaisesRegex(ValueError, 'pinned train cohort'):
            recover(item.id, {})
        self.assertEqual(propose(source, 23, 1), propose(source, 23, 1))
        self.assertNotEqual(item.prompt, source.prompt)

    def test_heldness_and_blind_anchor_gate_admission(self):
        sources = [Problem(f'train-{i}', f'Find the count for published train item {i}.', '007', 'train',
                           CompetitionIntegerVerifier(999), '007') for i in (1, 2)]
        solver_calls = []

        def generate(candidate, tasks, *, count, sample=False, round_number=0):
            solver_calls.append((sample, round_number, [p.id for p in tasks]))
            return [[SimpleNamespace(completion=(f'\\boxed{{{p.answer}}}' if sample or i == 0 else 'uncertain'))]
                    for i, p in enumerate(tasks)]

        def verify(tasks, attempts):
            return [SimpleNamespace(correct=p.verifier.parse(a.completion) == int(p.answer))
                    for p, a in zip(tasks, attempts, strict=True)]

        lab = SimpleNamespace(_train_rows={p.id: p for p in sources}, _generate=generate, verify=verify,
                              options={'seed': 23}, aime={'max_completion_chars': 4096})
        rows, audit = MetaRSILab._collect_synthesis(lab, {'data': []}, 'compact', 1)
        self.assertEqual([stamp[0] for stamp in solver_calls], [False, True, True])
        self.assertNotEqual(solver_calls[1][1], solver_calls[2][1])
        self.assertEqual(solver_calls[1][2], solver_calls[2][2])
        self.assertEqual((audit['nominated'], audit['already_held'], len(rows)), (2, 1, 1))
        self.assertEqual(audit['admitted'][0]['item_id'], rows[0]['id'])
        self.assertEqual(audit['admitted'][0]['source_id'], sources[1].id)

    def test_refuses_unknown_rules_and_non_aime_sources(self):
        source = Problem('train-a', 'Question', '1007', 'train', CompetitionIntegerVerifier(), '1007')
        self.assertIsNone(propose(source, 23, 1))
        with self.assertRaisesRegex(ValueError, 'parameters'):
            construct(source, 9, 17)
        self.assertIsNone(recover('unknown-purpose-id', {}))


if __name__ == '__main__':
    unittest.main()
