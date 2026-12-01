"""Exact bindings and narrow private semantic review, without shipping protected statements."""
from hashlib import sha256
import json
import os
from pathlib import Path
import unittest

from rsicomposer.algorithms.meta_rsi.aime_domain_policy import FAMILY, materialize_task
from rsicomposer.algorithms.meta_rsi.aime_private_review import candidate_goal, reviewed_disjoint
from rsicomposer.algorithms.meta_rsi.aime_synthesis import build_exclusion_index, screen_prompt


def synthetic():
    return materialize_task(dict(family=FAMILY, values=[18, 1, 4, 7, 10, 11, 15, 3, 20],
                                 size=3, modulus=23, residue=9))[0].prompt


class PrivateReviewTests(unittest.TestCase):
    def test_known_constructor_is_not_a_general_topic_or_normalized_hash_waiver(self):
        prompt = synthetic()
        self.assertEqual(candidate_goal(prompt), 'three-residue-subset')
        for changed in (prompt + ' Another condition applies.', prompt.replace('23?', '11?'),
                        prompt.replace('3-element', '4-element'), prompt[:-1]):
            self.assertIsNone(candidate_goal(changed))
        unknown = 'In a finite field, enumerate sets satisfying the specified linear constraint.'
        self.assertFalse(reviewed_disjoint(candidate_goal(prompt), sha256(unknown.encode()).hexdigest()))
        self.assertFalse(screen_prompt(prompt, build_exclusion_index([unknown])))

    def test_review_never_overrides_exact_near_or_canonical_duplicates(self):
        q = synthetic()
        for protected in (q, q.replace('How many', 'Determine how many'), q.replace('Let S', 'LET S')):
            self.assertFalse(screen_prompt(q, build_exclusion_index([protected])))
        # An actually reviewed pair authorizes neither a new source nor a new candidate spelling.
        protected = 'Measure the area of the complete disk.'
        candidate = 'Count admissible configurations?'
        pin = lambda x: sha256(x.encode()).hexdigest()
        authorization = pin(pin(candidate) + ':' + pin(protected))
        opts = dict(semantic_reviews=[authorization])
        self.assertTrue(screen_prompt(candidate, build_exclusion_index([protected], **opts)))
        self.assertFalse(screen_prompt(candidate[:-1], build_exclusion_index([protected], **opts)))
        self.assertFalse(screen_prompt(candidate, build_exclusion_index([protected[:-1]], **opts)))

    @unittest.skipUnless(os.environ.get('RSICOMPOSER_AIME_REVIEW_BUNDLE'), 'requires pinned prepared AIME corpus')
    def test_private_preparation_covers_full_sealed_and_default_historical_dev(self):
        root = Path(os.environ['RSICOMPOSER_AIME_REVIEW_BUNDLE'])

        def prompts(path):
            return [json.loads(row)['prompt'] for row in path.read_text(encoding='utf-8').splitlines()]

        sealed = [p for f in sorted(root.glob('test-aime-*.jsonl')) for p in prompts(f)]
        dev = [p for name in ('search', 'validation', 'meta_search', 'meta_validation')
               for p in prompts(root / (name + '.jsonl'))]
        train = prompts(root / 'train.jsonl')
        self.assertEqual((len(sealed), len(dev), len(train)), (60, 32, 8))
        protected = sealed + dev
        index = build_exclusion_index(protected)
        self.assertEqual({candidate_goal(p) for p in train if screen_prompt(p, index)},
                         {'interval-digit-frequency', 'single-binomial-coefficient'})
        self.assertTrue(screen_prompt(synthetic(), index))
        for row in protected:
            self.assertFalse(screen_prompt(row, index))
            self.assertFalse(screen_prompt(row + ' Give the requested integer.', index))
