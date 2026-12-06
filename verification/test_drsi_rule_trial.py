"""DRSI prompt search judging a rewritten rule over several rounds instead of one.

    PYTHONPATH=src python -m unittest verification.test_drsi_rule_trial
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

from rsicomposer.api import GenerationResponse
from rsicomposer.backends.serving.chat_completions import MockModelBackend
from rsicomposer.cli import main


PROBLEMS = [(f'What is {n} plus {n}?', 2 * n) for n in range(1, 11)]
SEED = 'Answer the question.'


def write_manifest(directory):
    data = ''.join(json.dumps({'id': f'dev-{i}', 'prompt': prompt, 'answer': answer}) + '\n'
                   for i, (prompt, answer) in enumerate(PROBLEMS)).encode()
    (directory / 'dev.jsonl').write_bytes(data)
    path = directory / 'manifest.json'
    path.write_text(json.dumps({'schema_version': 1, 'splits': {'dev': {
        'file': 'dev.jsonl', 'count': len(PROBLEMS), 'sha256': sha256(data).hexdigest(),
        'verifier': {'name': 'competition_integer', 'maximum': 999}}}}))
    return path


def scripted(current, rewritten):
    """An instruction 'Solve N of ten (tag).' answers the first N questions correctly; the seed answers none.
    Each round asks for two solvers: the first, under the current rule, is the next number in `current`, and the
    second, under the rewritten rule, the next in `rewritten` (None is a reply that is not a proposal).
    Each rule proposal is a new rule."""
    sources, rules = [('old', iter(current)), ('new', iter(rewritten))], iter(range(1, 100))
    solvers = iter(range(10 ** 6))

    def reply(request):
        if request.role == 'actor':
            text = (request.system or '') + request.prompt
            solved = int(text.split('Solve ')[1].split(' ')[0]) if 'Solve ' in text else 0
            index = next(i for i, (question, _) in enumerate(PROBLEMS) if question in request.prompt)
            return GenerationResponse(rf'\boxed{{{PROBLEMS[index][1] + (index >= solved)}}}', request.model, simulated=True)
        if request.system.startswith('DRSI rule proposal'):
            return GenerationResponse(json.dumps({'rule': f'Rewritten rule {next(rules)}.'}), request.model, simulated=True)
        tag, source = sources[next(solvers) % 2]
        number = next(source)
        text = 'not a proposal' if number is None else json.dumps({'instruction': f'Solve {number} of ten ({tag}).'})
        return GenerationResponse(text, request.model, simulated=True)
    return reply


def run(root, current, rewritten, **controller):
    model = {'backend_id': 'fixture', 'model_id': 'fixture-model', 'revision': 'v1'}
    config = root / 'launch.json'
    config.write_text(json.dumps({
        'objective': 'Search question-answering instructions', 'data_dir': str(root / 'run'),
        'backends': {'fixture': {'kind': 'mock'}}, 'roles': {'actor': model, 'decision_maker': model},
        'framework': {'method': {'name': 'drsi', 'config': {
            'controller': {'mode': 'prompt_search', 'unlock': 'always', 'initial_instruction': SEED,
                           'task_description': 'Answer arithmetic questions with an integer.', **controller},
            'labs': {'math': {'manifest': str(write_manifest(root)), 'split_roles': {'dev': 'dev'}}}}}},
    }), encoding='utf-8')
    argv = ['rsicomposer', 'run', '--config', str(config), '--no-monitor']
    with (patch.object(sys, 'argv', argv), redirect_stdout(StringIO()) as output,
          patch.object(MockModelBackend, 'generate', side_effect=scripted(current, rewritten)) as transport):
        main()
    rule_requests = sum(args[0].role != 'actor' and args[0].system.startswith('DRSI rule proposal')
                        for args, _ in transport.call_args_list)
    return json.loads(output.getvalue())['controller_report'], rule_requests


class RuleTrialTest(unittest.TestCase):
    def directory(self):
        return Path(self.enterContext(TemporaryDirectory()))

    def assertGains(self, measured, expected):
        self.assertEqual(len(measured), len(expected))
        for value, wanted in zip(measured, expected):
            self.assertAlmostEqual(value, wanted)

    def test_one_round_adopts_a_rule_on_a_single_lucky_solver(self):
        # The rewritten rule's first solver is its only good one.
        report, rule_requests = run(self.directory(), current=[3, 4, 5], rewritten=[6, 1, 1], rounds=3)
        self.assertEqual([trial['rule_adopted'] for trial in report['rounds']], [True, False, False])
        self.assertEqual((report['mutation_rule'], rule_requests), ('Rewritten rule 1.', 3))
        self.assertNotIn('rule_trial', report['rounds'][0])

    def test_a_trial_rejects_the_rule_whose_solvers_are_usually_worse(self):
        report, rule_requests = run(self.directory(), current=[3, 4, 5], rewritten=[6, 1, 2], rounds=3,
                                    rule_trial_rounds=3)
        first, second, third = report['rounds']
        self.assertEqual([trial['rule_adopted'] for trial in report['rounds']], [False, False, False])
        self.assertEqual([trial['candidate_rule'] for trial in report['rounds']], ['Rewritten rule 1.'] * 3)
        self.assertEqual(rule_requests, 1)  # No other rule is asked for during the trial.
        self.assertEqual([(trial['rule_trial']['round'], trial['rule_trial']['rounds']) for trial in report['rounds']],
                         [(1, 3), (2, 3), (3, 3)])
        self.assertGains([trial['rule_trial']['gain'] for trial in report['rounds']], [0.3, -0.3, -0.3])
        self.assertGains(third['rule_trial']['gains'], [0.3, -0.3, -0.3])
        self.assertNotIn('gains', second['rule_trial'])
        self.assertAlmostEqual(third['rule_trial']['median_gain'], -0.3)
        # The solver search went on as usual: the trial rule's good solver became the incumbent in round one.
        self.assertEqual((first['winner'], report['solver_instruction']), ('challenger', 'Solve 6 of ten (new).'))
        self.assertEqual(report['mutation_rule'].startswith('Make one concrete change'), True)

    def test_a_trial_adopts_the_rule_despite_one_broken_solver_and_then_tries_the_next(self):
        report, rule_requests = run(self.directory(), current=[3, 4, 5, 6, 7], rewritten=[5, 0, 7, 8, 9],
                                    rounds=5, rule_trial_rounds=3, rule_min_gain=0.1)
        trials = [trial.get('rule_trial') for trial in report['rounds']]
        # Gains 0.2, -0.4 and 0.2: the mean is zero, the median 0.2 exceeds 0.1.
        self.assertGains(trials[2]['gains'], [0.2, -0.4, 0.2])
        self.assertAlmostEqual(trials[2]['median_gain'], 0.2)
        self.assertEqual([trial['rule_adopted'] for trial in report['rounds']], [False, False, True, False, False])
        # The adopted rule is now the current one and proposes the first solver; a second rule is on trial.
        fourth = report['rounds'][3]
        self.assertEqual((fourth['rule_before'], fourth['candidate_rule']), ('Rewritten rule 1.', 'Rewritten rule 2.'))
        self.assertEqual((trials[3]['round'], rule_requests), (1, 2))
        self.assertGains([trials[3]['gain'], trials[4]['gain']], [0.2, 0.2])
        # The search ended in the second round of that trial, so the adopted rule stays.
        self.assertEqual((trials[4]['round'], report['mutation_rule']), (2, 'Rewritten rule 1.'))

    def test_a_round_without_both_solvers_does_not_count(self):
        report, _ = run(self.directory(), current=[3, None, 5], rewritten=[4, 9, 8], rounds=3, rule_trial_rounds=3)
        last = report['rounds'][2]['rule_trial']
        self.assertIsNone(report['rounds'][1]['rule_trial']['gain'])
        self.assertGains(last['gains'], [0.1, 0.3])
        # Two of three rounds counted, which is most of them.
        self.assertEqual(report['rounds'][2]['rule_adopted'], True)

    def test_a_trial_with_too_few_counted_rounds_rejects_the_rule(self):
        report, _ = run(self.directory(), current=[3, None, 5], rewritten=[4, 9, None], rounds=3, rule_trial_rounds=3)
        last = report['rounds'][2]['rule_trial']
        self.assertEqual([trial['rule_trial']['gain'] for trial in report['rounds'][1:]], [None, None])
        self.assertGains(last['gains'], [0.1])
        self.assertEqual(report['rounds'][2]['rule_adopted'], False)

    def test_a_rule_that_repeats_measured_instructions_is_not_adopted_on_their_known_scores(self):
        # Round one: the trial rule's solver wins and becomes the incumbent. Round two: the trial rule proposes
        # that incumbent again. Round three: the current rule repeats its round-two solver.
        report, _ = run(self.directory(), current=[3, 4, 4], rewritten=[6, 6, 7], rounds=3, rule_trial_rounds=3)
        first, second, third = report['rounds']
        self.assertEqual((first['winner'], second['challenger']['status'], third['control']['status']),
                         ('challenger', 'reused', 'reused'))
        # The repeats have scores, 0.6 against 0.4 and 0.7 against 0.4, and they add no gain.
        self.assertEqual((second['rule_trial']['gain'], third['rule_trial']['gain']), (None, None))
        self.assertGains(third['rule_trial']['gains'], [0.3])
        self.assertEqual((third['rule_adopted'], report['mutation_rule'].startswith('Make one concrete change')),
                         (False, True))

    def test_options_are_validated_before_the_run(self):
        for options, message in (({'rule_trial_rounds': 0}, 'rule_trial_rounds must be an integer from 1 to 100'),
                                 ({'rule_min_gain': -1}, 'rule_min_gain must be a finite number')):
            with self.subTest(options=options), redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
                run(self.directory(), current=[], rewritten=[], **options)
            self.assertIn(message, errors.getvalue())


if __name__ == '__main__':
    unittest.main()
