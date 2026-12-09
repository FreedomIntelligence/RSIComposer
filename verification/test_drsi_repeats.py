"""DRSI prompt search against a noisy evaluation: repeated answers, a re-measured incumbent, a minimum gain,
a larger evaluation of each new incumbent and a confirming evaluation of a candidate that beats it.

    PYTHONPATH=src python -m unittest verification.test_drsi_repeats
"""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsicomposer.api import GenerationResponse
from rsicomposer.backends.serving.chat_completions import MockModelBackend
from rsicomposer.cli import main


PROBLEMS = [('What is 3 plus 4?', 7), ('What is 6 minus 2?', 4), ('What is twice 6?', 12)]
SEED = 'Answer the question.'
STEADY = 'Answer the question and check it.'


def write_manifest(directory):
    data = ''.join(json.dumps({'id': f'dev-{i}', 'prompt': prompt, 'answer': answer}) + '\n'
                   for i, (prompt, answer) in enumerate(PROBLEMS)).encode()
    (directory / 'dev.jsonl').write_bytes(data)
    path = directory / 'manifest.json'
    path.write_text(json.dumps({'schema_version': 1, 'splits': {'dev': {
        'file': 'dev.jsonl', 'count': len(PROBLEMS), 'sha256': sha256(data).hexdigest(),
        'verifier': {'name': 'competition_integer', 'maximum': 999}}}}))
    return path


def lucky_seed(proposal=STEADY):
    """The seed answers each question correctly the first time it is asked and never again;
    the steady instruction always solves the first two questions. Every proposal is `proposal`."""
    asked = Counter()

    def reply(request):
        if request.role != 'actor':
            return GenerationResponse(json.dumps({'instruction': proposal}), request.model, simulated=True)
        question, answer = next(pair for pair in PROBLEMS if pair[0] in request.prompt)
        steady = STEADY in request.prompt or STEADY in (request.system or '')
        asked[steady, question] += 1
        correct = question != PROBLEMS[2][0] if steady else asked[steady, question] == 1
        return GenerationResponse(rf'\boxed{{{answer if correct else answer + 1}}}', request.model, simulated=True)
    return reply


def run(root, mode='prompt_search', proposal=STEADY, **controller):
    model = {'backend_id': 'fixture', 'model_id': 'fixture-model', 'revision': 'v1'}
    config = root / 'launch.json'
    config.write_text(json.dumps({
        'objective': 'Search question-answering instructions', 'data_dir': str(root / 'run'),
        'backends': {'fixture': {'kind': 'mock'}}, 'roles': {'actor': model, 'decision_maker': model},
        'framework': {'method': {'name': 'drsi', 'config': {
            'controller': {'mode': mode, 'rounds': 2, 'unlock': 'fixed', 'initial_instruction': SEED,
                           'task_description': 'Answer arithmetic questions with an integer.', **controller},
            'labs': {'math': {'manifest': str(write_manifest(root)), 'split_roles': {'dev': 'dev'}}}}}},
    }), encoding='utf-8')
    argv = ['rsicomposer', 'run', '--config', str(config), '--no-monitor']
    with (patch.object(sys, 'argv', argv), redirect_stdout(StringIO()) as output,
          patch.object(MockModelBackend, 'generate', side_effect=lucky_seed(proposal)) as transport):
        main()
    result = json.loads(output.getvalue())
    receipts = [event['operation_result'] for event in result['events'] if event.get('operation_result')]
    evaluations = [receipt['data'] for receipt in receipts if receipt['summary'] == 'Math evaluation completed']
    prompts = [json.loads(args[0].prompt) for args, _ in transport.call_args_list if args[0].role != 'actor']
    return result['controller_report'], evaluations, prompts


class RepeatedMeasurementTest(unittest.TestCase):
    def directory(self):
        return Path(self.enterContext(TemporaryDirectory()))

    def test_one_evaluation_keeps_a_lucky_incumbent(self):
        report, evaluations, _ = run(self.directory())
        self.assertEqual((report['solver_instruction'], report['development']['score']), (SEED, 1.0))
        self.assertEqual([trial['winner'] for trial in report['rounds']], ['incumbent', 'incumbent'])
        self.assertEqual(len(evaluations), 2)  # The seed and the steady instruction, once each.

    def test_remeasuring_the_incumbent_lets_a_steadier_candidate_win(self):
        report, evaluations, prompts = run(self.directory(), remeasure_incumbent=True)
        first, second = report['rounds']
        # Round one begins with a second evaluation of the seed: 3/3 then 0/3 is a mean of one half.
        self.assertEqual((first['incumbent_before']['score'], first['incumbent_before']['evaluations']), (0.5, 2))
        self.assertEqual((first['winner'], first['control']['score']), ('control', 2 / 3))
        # Round two evaluates the new incumbent again, and the proposer is told how many evaluations a score averages.
        self.assertEqual((second['incumbent_before']['score'], second['incumbent_before']['evaluations']), (2 / 3, 2))
        self.assertEqual([(row['instruction'], row['score'], row.get('evaluations')) for row in
                          prompts[-1]['development_history']], [(SEED, 0.5, 2), (STEADY, 2 / 3, 2)])
        self.assertEqual((report['solver_instruction'], report['development']['evaluations']), (STEADY, 2))
        self.assertEqual([data['quality_metrics']['correct'] for data in evaluations], [3, 0, 2, 2])

    def test_a_minimum_gain_holds_the_change_until_the_evidence_is_clear(self):
        report, evaluations, _ = run(self.directory(), remeasure_incumbent=True, min_gain=0.2)
        first, second = report['rounds']
        # 2/3 does not exceed 1/2 by more than 0.2; after a third evaluation the seed's mean is 1/3 and it does.
        self.assertEqual((first['winner'], first['incumbent_before']['score']), ('incumbent', 0.5))
        self.assertEqual((second['winner'], second['incumbent_before']['evaluations']), ('control', 3))
        self.assertAlmostEqual(second['incumbent_before']['score'], 1 / 3)
        self.assertEqual(second['control']['status'], 'reused')
        self.assertEqual(report['solver_instruction'], STEADY)
        self.assertEqual(len(evaluations), 4)

    def test_no_rounds_measure_the_starting_instruction_and_select_it(self):
        report, evaluations, prompts = run(self.directory(), rounds=0, trials=2, remeasure_incumbent=True)
        self.assertEqual((report['phase'], report['rounds'], prompts), ('finished', [], []))
        self.assertEqual((report['solver_instruction'], report['selection']['evaluation_call_id']),
                         (SEED, report['baseline']['call_id']))
        self.assertEqual((report['baseline'], report['baseline']['score']), (report['development'], 0.5))
        self.assertEqual([(data['count'], data['attempt_scores']) for data in evaluations], [(6, [1, 0, 1, 0, 1, 0])])

    def test_an_evaluation_limit_ends_the_search_when_a_full_round_no_longer_fits(self):
        # Every proposal is the steady instruction, so only round one evaluates a candidate; each round still
        # evaluates the incumbent again. Seed, then rounds of 2, 1 and 1 evaluations; a fourth would need 3 of the 2 left.
        report, evaluations, _ = run(self.directory(), rounds=10, remeasure_incumbent=True, max_evaluations=7)
        self.assertEqual((len(report['rounds']), len(evaluations)), (3, 5))
        self.assertEqual(report['evaluation_budget'], {'used': 5, 'limit': 7})
        self.assertEqual((report['phase'], report['solver_instruction']), ('finished', STEADY))
        unlimited, evaluations, _ = run(self.directory(), rounds=10, remeasure_incumbent=True)
        self.assertEqual((len(unlimited['rounds']), len(evaluations)), (10, 12))
        self.assertNotIn('evaluation_budget', unlimited)
        # A limit below one full round leaves only the starting measurement.
        report, evaluations, _ = run(self.directory(), rounds=10, max_evaluations=2)
        self.assertEqual((report['rounds'], len(evaluations), report['solver_instruction']), ([], 1, SEED))

    def test_trials_ask_every_item_several_times_in_one_evaluation(self):
        report, evaluations, prompts = run(self.directory(), trials=2, rounds=1, outcome_fields=['status'],
                                           evidence_fields=['item', 'status'], evidence_items=2)
        baseline = evaluations[0]
        # Each question twice, attempts adjacent: the seed gets its first answer right and its second wrong.
        self.assertEqual((baseline['request']['trials'], baseline['trials'], baseline['count']), (2, 2, 6))
        self.assertEqual((baseline['scores'], baseline['attempt_scores']), ([0.5, 0.5, 0.5], [1, 0, 1, 0, 1, 0]))
        self.assertEqual([row['status'] for row in baseline['feedback']], ['correct', 'incorrect'] * 3)
        self.assertEqual(len(baseline['trace_refs']), 3)
        self.assertEqual((report['baseline']['score'], report['baseline']['count']), (0.5, 3))
        self.assertEqual(prompts[0]['development_history'][0]['outcomes'], {'status': {'correct': 3, 'incorrect': 3}})
        # Evidence is read per answer: the first two wrong answers, which belong to the first two questions.
        self.assertEqual(report['rounds'][0]['evidence']['indices'], [1, 3])
        self.assertEqual(prompts[0]['incumbent_evidence'], [{'score': 0, 'item': 'dev-0', 'status': 'incorrect'},
                                                            {'score': 0, 'item': 'dev-1', 'status': 'incorrect'}])
        # The steady instruction: two questions right both times, the third wrong both times.
        self.assertEqual(evaluations[1]['scores'], [1.0, 1.0, 0.0])
        self.assertEqual(report['solver_instruction'], STEADY)

    def test_a_confirming_evaluation_stops_a_lucky_candidate(self):
        # The steady instruction starts; the seed, proposed in round one, is right on its first answers only.
        options = {'initial_instruction': STEADY, 'proposal': SEED, 'rounds': 1}
        report, evaluations, _ = run(self.directory(), **options)
        self.assertEqual((report['rounds'][0]['winner'], report['solver_instruction']), ('control', SEED))
        report, evaluations, _ = run(self.directory(), confirm_trials=2, **options)
        control, challenger = report['rounds'][0]['control'], report['rounds'][0]['challenger']
        # 3/3 beats 2/3, so it gets two more answers per question: 0/6, and 3 of 9 answers do not beat 2/3.
        self.assertEqual((control['screen_score'], control['confirmed'], control['trials']), (1.0, True, 3))
        self.assertAlmostEqual(control['score'], 1 / 3)
        # The challenger repeats it and reuses the confirmed measurement without another evaluation.
        self.assertEqual((challenger['status'], challenger.get('confirmed')), ('reused', None))
        self.assertEqual((report['rounds'][0]['winner'], report['solver_instruction']), ('incumbent', STEADY))
        self.assertEqual([(data['request'].get('trials', 1), data['count']) for data in evaluations],
                         [(1, 3), (1, 3), (2, 6)])

    def test_a_candidate_that_does_not_beat_the_incumbent_is_not_confirmed(self):
        report, evaluations, _ = run(self.directory(), confirm_trials=2, rounds=1)
        self.assertEqual((report['rounds'][0]['control']['score'], report['rounds'][0]['control'].get('confirmed')),
                         (2 / 3, None))
        self.assertEqual((report['rounds'][0]['winner'], len(evaluations)), ('incumbent', 2))

    def test_each_new_incumbent_is_evaluated_once_with_more_answers(self):
        report, evaluations, _ = run(self.directory(), incumbent_trials=2, confirm_trials=2, rounds=2)
        first, second = report['rounds']
        # The seed: 3/3, then 0/6 in its entry evaluation, pools to 3 of 9 answers.
        self.assertEqual((first['incumbent_before']['trials'], first['incumbent_before']['evaluations']), (3, 2))
        self.assertAlmostEqual(first['incumbent_before']['score'], 1 / 3)
        # The steady instruction beats it at 2/3, is confirmed at 4/6, replaces it, and gets its own entry evaluation.
        self.assertEqual((first['winner'], first['control']['confirmed'], first['control']['score']),
                         ('control', True, 2 / 3))
        self.assertEqual((second['incumbent_before']['trials'], second['incumbent_before']['evaluations']), (5, 3))
        self.assertAlmostEqual(second['incumbent_before']['score'], 2 / 3)
        self.assertEqual(second['winner'], 'incumbent')
        self.assertEqual([data['request'].get('trials', 1) for data in evaluations], [1, 2, 1, 2, 2])
        self.assertEqual((report['solver_instruction'], report['development']['trials']), (STEADY, 5))

    def test_evidence_is_read_from_the_entry_evaluation_with_its_own_answers_per_problem(self):
        report, _, prompts = run(self.directory(), incumbent_trials=2, rounds=1, evidence_fields=['item', 'status'],
                                 evidence_items=2, evidence_per_problem=True, overview_fields=['status'])
        first = report['rounds'][0]
        # The seed's latest evaluation is its entry evaluation: two answers per question, all wrong.
        self.assertEqual(first['evidence']['call_id'], first['incumbent_before']['call_id'])
        self.assertEqual(first['evidence']['indices'], [0, 2])  # One answer of each of the first two questions.
        self.assertEqual(prompts[0]['incumbent_evidence'], [{'score': 0, 'item': 'dev-0', 'status': 'incorrect'},
                                                            {'score': 0, 'item': 'dev-1', 'status': 'incorrect'}])
        self.assertEqual([len(problem['attempts']) for problem in prompts[0]['incumbent_overview']], [2, 2, 2])

    def test_an_evaluation_limit_reserves_the_entry_and_confirming_evaluations(self):
        # The seed and its entry evaluation leave 4 of 6, enough for one round of two confirmed candidates. Round one
        # uses 2 (the steady instruction and its confirmation); a second round would need its entry evaluation and 4.
        report, evaluations, _ = run(self.directory(), rounds=10, incumbent_trials=2, confirm_trials=2,
                                     max_evaluations=6)
        self.assertEqual((len(report['rounds']), report['evaluation_budget']), (1, {'used': 4, 'limit': 6}))
        self.assertEqual(report['solver_instruction'], STEADY)

    def test_options_are_validated_before_the_run(self):
        for options, message in (({'trials': 0}, 'trials must be an integer from 1 to 16'),
                                 ({'min_gain': -0.1}, 'min_gain must be a finite number'),
                                 ({'max_evaluations': -1}, 'max_evaluations must be a nonnegative integer'),
                                 ({'rounds': 101}, 'rounds must be an integer from 0 to 100'),
                                 ({'remeasure_incumbent': 'yes'}, 'remeasure_incumbent must be true or false'),
                                 ({'confirm_trials': 17}, 'confirm_trials must be an integer from 0 to 16'),
                                 ({'incumbent_trials': -1}, 'incumbent_trials must be an integer from 0 to 16'),
                                 ({'mode': 'inference_search', 'confirm_trials': 2}, 'confirm_trials must be 0'),
                                 ({'mode': 'inference_search', 'trials': 2}, 'trials must be 1')):
            with self.subTest(options=options), redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
                run(self.directory(), **options)
            self.assertIn(message, errors.getvalue())


if __name__ == '__main__':
    unittest.main()
