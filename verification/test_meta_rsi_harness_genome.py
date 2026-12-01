from unittest import TestCase

from rsicomposer.algorithms.meta_rsi.harness_genome import SLOTS, apply_harness_patch, experience_patch, genome


class HarnessGenomeTests(TestCase):
    def test_full_domain_has_five_declarative_slots(self):
        before = genome(prompt='old', policies={'memory': []})
        resources = {'tools': ['calculator'], 'skills': ['check'], 'mcp': ['domain-service']}
        changes = {'prompt': 'new', 'tools': ['calculator'], 'skills': ['check'], 'mcp': ['domain-service'],
                   'policies': {'memory': [{'tag': 'check'}]}}
        after = apply_harness_patch(before, changes, resources=resources)
        self.assertEqual(tuple(after), SLOTS)
        self.assertEqual(after, changes)
        self.assertEqual(experience_patch(after, changes, resources=resources), {})
        self.assertEqual(before['policies'], {'memory': []})

    def test_prompt_only_domain_cannot_enable_other_slots(self):
        before = genome(prompt='old')
        self.assertEqual(experience_patch(before, {'prompt': 'new'}, writable_slots=('prompt',)), {'prompt': 'new'})
        for patch in ({'tools': ['calculator']}, {'evaluator': 'different'}, {'prompt': ['not text']}):
            with self.assertRaises(ValueError):
                apply_harness_patch(before, patch, writable_slots=('prompt',), resources={'tools': ['calculator']})
        with self.assertRaises(ValueError):
            apply_harness_patch(before, {'mcp': ['unregistered']})
