"""DRSI prompt search reads the Lab feedback fields its config names and shows them to the proposer.

    PYTHONPATH=src python -m unittest verification.test_drsi_feedback
"""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsicomposer.algorithms.shared.math_search import PromptSearchLab, excerpt
from rsicomposer.api import GenerationResponse
from rsicomposer.backends.serving.chat_completions import MockModelBackend
from rsicomposer.cli import main


PROBLEMS = {'search': [('What is 2 plus 2?', 4)],
            'validation': [('What is 3 plus 4?', 7), ('What is 6 minus 2?', 4), ('What is twice 6?', 12)],
            'test': [('What is 21 divided by 3?', 7)]}
SEED = 'Answer the question.'
CONTROL = 'Answer the question and check it.'
WINNER = 'Verify every step, then answer the question.'
QUESTIONS = [question for question, _ in PROBLEMS['validation']]
CUT_SHORT = QUESTIONS[1]  # Under the seed and control instructions this answer stops at the output limit.


class FeedbackPromptLab(PromptSearchLab):
    """A prompt search Lab over a plain question template that reports the declared math feedback fields."""
    template_name = 'fixture-question/v1'
    reports_feedback = True

    def render(self, problem, instruction, request):
        return f'{instruction}\nQ: {problem.prompt}\nA:'


def write_manifest(directory):
    splits = {}
    for split, problems in PROBLEMS.items():
        data = ''.join(json.dumps({'id': f'{split}-{i}', 'prompt': prompt, 'answer': answer}) + '\n'
                       for i, (prompt, answer) in enumerate(problems)).encode()
        (directory / f'{split}.jsonl').write_bytes(data)
        splits[split] = {'file': f'{split}.jsonl', 'count': len(problems), 'sha256': sha256(data).hexdigest(),
                         'verifier': {'name': 'competition_integer', 'maximum': 999}}
    path = directory / 'manifest.json'
    path.write_text(json.dumps({'schema_version': 1, 'splits': splits}))
    return path


def register(registry):
    registry.register_lab('fixture_feedback_search', FeedbackPromptLab, version='1')


def fixture_reply(request):
    if request.role != 'actor':
        history = json.loads(request.prompt)['development_history']
        return GenerationResponse(json.dumps({'instruction': WINNER if len(history) > 1 else CONTROL}),
                                  request.model, simulated=True)
    instruction, question = request.prompt.removesuffix('\nA:').split('\nQ: ')
    answer = dict(pair for rows in PROBLEMS.values() for pair in rows)[question]
    if instruction != WINNER and question == CUT_SHORT:
        return GenerationResponse('Let me think about this for a while', request.model, simulated=True,
                                  finish_reason='length')
    return GenerationResponse(rf'Working it out: \boxed{{{answer if instruction == WINNER else answer + 1}}}',
                              request.model, simulated=True)


def run(root, **controller):
    model = {'backend_id': 'fixture', 'model_id': 'fixture-model', 'revision': 'v1'}
    config = root / 'launch.json'
    config.write_text(json.dumps({
        'objective': 'Search question-answering instructions', 'data_dir': str(root / 'run'),
        'backends': {'fixture': {'kind': 'mock'}}, 'roles': {'actor': model, 'decision_maker': model},
        'framework': {
            'controller': {'name': 'drsi_prompt_search', 'config': {
                'mode': 'prompt_search', 'lab': 'qa', 'split': 'validation', 'rounds': 3, 'unlock': 'fixed',
                'task_description': 'Answer arithmetic questions with an integer.', 'initial_instruction': SEED,
                **controller}},
            'labs': {'qa': {'name': 'fixture_feedback_search', 'config': {
                'manifest': str(write_manifest(root)), 'seed': 3, 'max_model_calls': 64,
                'model': {'max_output_tokens': 256, 'scorer_temperature': 0.0}}}}},
    }), encoding='utf-8')
    argv = ['rsicomposer', 'run', '--config', str(config), '--plugin', __file__, '--no-monitor']
    with (patch.object(sys, 'argv', argv), redirect_stdout(StringIO()) as output,
          patch.object(MockModelBackend, 'generate', side_effect=fixture_reply) as transport):
        main()
    return json.loads(output.getvalue()), [args[0] for args, _ in transport.call_args_list]


EVIDENCE = ['input', 'status', 'predicted', 'output']


class FeedbackSearchTest(unittest.TestCase):
    def test_proposer_sees_outcome_counts_and_a_new_low_scoring_item_each_round(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        result, requests = run(root, outcome_fields=['status'], evidence_fields=EVIDENCE, evidence_items=1)
        self.assertEqual(result['status'], 'finished')
        proposals = [request for request in requests if request.role != 'actor']
        prompts = [json.loads(request.prompt) for request in proposals]
        self.assertEqual(len(prompts), 6)  # Two solver proposals in each of three rounds.
        self.assertTrue(all('incumbent_evidence lists items' in request.system for request in proposals))

        # Seed and control fail every item, one of them by running out of output; the winner solves all.
        failed, solved = {'status': {'incorrect': 2, 'truncated': 1}}, {'status': {'correct': 3}}
        self.assertEqual([[row['outcomes'] for row in prompt['development_history']] for prompt in prompts[::2]],
                         [[failed], [failed, failed], [failed, failed, solved]])

        # One item per round, in the Lab's words and only in the fields the config names: no reference answer.
        shown = [prompt['incumbent_evidence'] for prompt in prompts]
        self.assertEqual(shown[0], shown[1])
        self.assertEqual(shown[0], [{'score': 0, 'input': QUESTIONS[0], 'status': 'incorrect', 'predicted': '8',
                                     'output': r'Working it out: \boxed{8}'}])
        self.assertEqual(shown[2], [{'score': 0, 'input': CUT_SHORT, 'status': 'truncated', 'predicted': None,
                                     'output': 'Let me think about this for a while'}])
        # The round-three incumbent solves everything, so its items all score the same and one is still shown.
        self.assertEqual(shown[4], [{'score': 1, 'input': QUESTIONS[2], 'status': 'correct', 'predicted': '12',
                                     'output': r'Working it out: \boxed{12}'}])

        receipts = [event['operation_result'] for event in result['events'] if event.get('operation_result')]
        reads = [receipt for receipt in receipts if receipt['summary'] == 'Math evaluation feedback']
        self.assertEqual([receipt['data']['request']['indices'] for receipt in reads], [[0], [1], [2]])
        self.assertTrue(all(receipt['data']['request']['feedback'] == EVIDENCE
                            and [set(row) for row in receipt['data']['feedback']] == [set(EVIDENCE)]
                            for receipt in reads))
        evaluations = [receipt for receipt in receipts if receipt['summary'] == 'Math evaluation completed']
        self.assertTrue(all([set(row) for row in receipt['data']['feedback']] == [{'status'}] * 3
                            for receipt in evaluations))

        rounds = result['controller_report']['rounds']
        self.assertEqual([trial['evidence']['indices'] for trial in rounds], [[0], [1], [2]])
        self.assertEqual(result['controller_report']['development']['score'], 1.0)

    def test_without_feedback_fields_the_search_reads_none(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        result, requests = run(root)
        prompts = [json.loads(request.prompt) for request in requests if request.role != 'actor']
        self.assertTrue(all('incumbent_evidence' not in prompt
                            and all('outcomes' not in row for row in prompt['development_history'])
                            for prompt in prompts))
        receipts = [event['operation_result'] for event in result['events'] if event.get('operation_result')]
        self.assertFalse([receipt for receipt in receipts if receipt['summary'] == 'Math evaluation feedback'])
        self.assertTrue(all(receipt['data']['feedback'] == [] for receipt in receipts
                            if receipt['summary'] == 'Math evaluation completed'))
        self.assertNotIn('evidence', result['controller_report']['rounds'][0])

    def test_the_reference_answer_is_read_only_when_the_config_names_it(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        _, requests = run(root, evidence_fields=['reference', 'predicted'], evidence_items=2)
        first = json.loads(next(request.prompt for request in requests if request.role != 'actor'))
        self.assertEqual(first['incumbent_evidence'], [{'score': 0, 'reference': '7', 'predicted': '8'},
                                                       {'score': 0, 'reference': '4', 'predicted': None}])

    def test_a_field_the_lab_does_not_declare_stops_the_run_before_it_starts(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
            run(root, evidence_fields=['grader_note'])
        self.assertIn('Controller reads feedback fields Lab qa does not declare: grader_note', errors.getvalue())

    def test_long_text_keeps_its_head_and_tail(self):
        text = 'a' * 40 + 'b' * 40 + 'c' * 40
        self.assertEqual(excerpt(text, 20), 'a' * 10 + '\n[... 100 characters omitted ...]\n' + 'c' * 10)
        self.assertEqual(excerpt(text, 120), text)
        self.assertEqual((excerpt(None, 5), excerpt(7, 5), excerpt(text, None)), (None, 7, text))


if __name__ == '__main__':
    unittest.main()
