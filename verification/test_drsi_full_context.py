"""DRSI proposal requests with the full context: every answer, longer history, fixed guidelines.

    PYTHONPATH=src python -m unittest verification.test_drsi_full_context
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsicomposer.api import GenerationResponse

from verification import test_drsi_bare_start as bare
from verification.test_drsi_bare_start import PROBLEMS, WRITTEN, run

RULE = 'Rewrite the incumbent so each step states what it checks.'


def rule_reply(request):
    """Like bare_start's model, but a rule request gets a rewritten rule."""
    system, _ = content(request) if request.role != 'actor' else ('', '')
    if system.startswith('DRSI rule proposal'):
        return GenerationResponse(json.dumps({'rule': RULE}), request.model, simulated=True)
    return original(request)


original = bare.reply

GUIDELINES = 'Write strategies that help on unseen problems; never refer to a specific problem.'
FULL = {'trials': 2, 'overview_fields': ['input', 'status', 'predicted'], 'evidence_fields': ['output', 'status'],
        'evidence_items': 2, 'evidence_per_problem': True, 'history_rows': 50, 'history_chars': 2048,
        'proposer_guidelines': GUIDELINES}


def proposals(requests):
    return [request for request in requests if request.role != 'actor']


def content(request):
    """A proposal request's (system, prompt), whether sent directly or as a session's messages."""
    if request.messages is None:
        return request.system, request.prompt
    system, user = request.messages
    return system['content'], user['content']


class FullContextTest(unittest.TestCase):
    def directory(self):
        return Path(self.enterContext(TemporaryDirectory()))

    def test_the_proposer_sees_every_answer_grouped_by_problem_and_the_fixed_guidelines(self):
        report, requests = run(self.directory(), rounds=1, **FULL)
        system, prompt = content(proposals(requests)[0])
        self.assertIn('Fixed guidelines, which apply whatever the mutation_rule says:\n' + GUIDELINES, system)
        self.assertIn('incumbent_overview lists every item', system)
        sent = json.loads(prompt)
        overview = sent['incumbent_overview']
        self.assertEqual([problem['input'] for problem in overview], [question for question, _ in PROBLEMS])
        # The empty instruction solves only the first problem, so both of its attempts agree on everything.
        self.assertEqual(overview[0], {'input': PROBLEMS[0][0], 'status': 'correct', 'predicted': '7',
                                       'attempts': [{'score': 1.0}, {'score': 1.0}]})
        self.assertEqual(overview[1]['attempts'], [{'score': 0.0}, {'score': 0.0}])
        # One low-scoring answer from each of two different problems, not both attempts of one.
        self.assertEqual([row['status'] for row in sent['incumbent_evidence']], ['incorrect', 'incorrect'])
        self.assertEqual(report['rounds'][0]['evidence']['indices'], [2, 4])
        self.assertEqual(report['solver_instruction'], WRITTEN)

    def test_a_proposal_longer_than_max_candidate_chars_is_invalid(self):
        report, _ = run(self.directory(), rounds=1, max_candidate_chars=len(WRITTEN) - 1)
        self.assertEqual({report['rounds'][0][arm]['status'] for arm in ('control', 'challenger')}, {'invalid'})
        self.assertEqual(report['solver_instruction'], '')

    def test_on_an_agent_harness_each_proposal_is_a_fresh_one_turn_session(self):
        direct, direct_requests = run(self.directory(), rounds=1, **FULL)
        report, requests = run(self.directory(), rounds=1, harness={'name': 'native'}, **FULL)
        sent = proposals(requests)
        self.assertEqual(len(sent), 2)
        for request, plain in zip(sent, proposals(direct_requests)):
            self.assertEqual([message['role'] for message in request.messages], ['system', 'user'])
            self.assertEqual(content(request), content(plain))
        self.assertEqual(report['solver_instruction'], direct['solver_instruction'])

    def test_rule_requests_can_leave_out_the_feedback_and_carry_the_judged_rules(self):
        with patch.object(bare, 'reply', rule_reply):
            report, requests = run(self.directory(), rounds=2, unlock='always', rule_feedback=False,
                                   rule_history=True, rule_guidelines='A rule is a rewriting strategy.', **FULL)
        rules = [json.loads(content(request)[1]) for request in proposals(requests)
                 if content(request)[0].startswith('DRSI rule proposal')]
        self.assertEqual(len(rules), 2)
        self.assertTrue(all('incumbent_overview' not in sent and 'incumbent_evidence' not in sent for sent in rules))
        self.assertEqual(rules[0]['rule_history'], [])
        judged, = rules[1]['rule_history']
        self.assertEqual((judged['rule'], judged['adopted']), (RULE, report['rounds'][0]['rule_adopted']))
        self.assertEqual(set(judged), {'rule', 'compared_with', 'control_score', 'challenger_score', 'adopted'})
        solver = json.loads(next(content(r)[1] for r in proposals(requests)
                                 if content(r)[0].startswith('DRSI solver proposal')))
        self.assertIn('incumbent_overview', solver)
        rule_system = content(next(r for r in proposals(requests) if content(r)[0].startswith('DRSI rule proposal')))[0]
        self.assertIn(GUIDELINES + '\nA rule is a rewriting strategy.', rule_system)
        solver_system = content(next(r for r in proposals(requests) if content(r)[0].startswith('DRSI solver proposal')))[0]
        self.assertNotIn('A rule is a rewriting strategy.', solver_system)

    def test_options_are_validated(self):
        from rsicomposer.algorithms.drsi.search import PromptSearchController
        base = {'mode': 'prompt_search'}
        for options in ({'history_rows': 0}, {'max_candidate_chars': 10}, {'proposer_guidelines': 'x' * 4001},
                        {'evidence_per_problem': 1}, {'overview_fields': ['status', 'status']},
                        {'harness': {'name': 'native', 'trust': ['root']}}, {'rule_feedback': 'no'},
                        {'rule_history': 1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                PromptSearchController.validate_config({**base, **options})


if __name__ == '__main__':
    unittest.main()
