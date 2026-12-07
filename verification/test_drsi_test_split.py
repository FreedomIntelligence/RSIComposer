"""DRSI with a sealed test split: the AIME 2026 preparation and repeated answers in the Host's final measurement.

    PYTHONPATH=src python -m unittest verification.test_drsi_test_split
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

from rsicomposer.algorithms.drsi import prepare_aime
from rsicomposer.api import GenerationResponse
from rsicomposer.backends.serving.chat_completions import MockModelBackend
from rsicomposer.cli import main


PROBLEMS = {'dev': [('What is 3 plus 4?', 7), ('What is 6 minus 2?', 4), ('What is twice 6?', 12)],
            'test': [('What is 21 divided by 3?', 7), ('What is 9 plus 1?', 10)]}
SEED = 'Answer the question.'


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


def first_answer_only(request):
    """The actor answers each question correctly the first time it is asked and never again."""
    question, answer = next(pair for pairs in PROBLEMS.values() for pair in pairs if pair[0] in request.prompt)
    first_answer_only.asked[question] += 1
    correct = first_answer_only.asked[question] == 1
    return GenerationResponse(rf'\boxed{{{answer if correct else answer + 1}}}', request.model, simulated=True)


def run(root, mode='prompt_search', split_roles=None, **lab):
    model = {'backend_id': 'fixture', 'model_id': 'fixture-model', 'revision': 'v1'}
    config = root / 'launch.json'
    config.write_text(json.dumps({
        'objective': 'Measure a question-answering instruction', 'data_dir': str(root / 'run'),
        'backends': {'fixture': {'kind': 'mock'}}, 'roles': {'actor': model, 'decision_maker': model},
        'framework': {'method': {'name': 'drsi', 'config': {
            'controller': {'mode': mode, 'rounds': 0, 'unlock': 'fixed', 'initial_instruction': SEED,
                           'task_description': 'Answer arithmetic questions with an integer.'},
            'labs': {'math': {'manifest': str(write_manifest(root)),
                              'split_roles': split_roles or {'dev': 'dev', 'test': 'sealed'}, **lab}}}}},
    }), encoding='utf-8')
    first_answer_only.asked = Counter()
    argv = ['rsicomposer', 'run', '--config', str(config), '--no-monitor']
    with (patch.object(sys, 'argv', argv), redirect_stdout(StringIO()) as output,
          patch.object(MockModelBackend, 'generate', side_effect=first_answer_only)):
        main()
    result = json.loads(output.getvalue())
    finals = [event for event in result['events'] if event.get('phase') == 'host_finish']
    return result['controller_report'], finals


class TestSplitTest(unittest.TestCase):
    def directory(self):
        return Path(self.enterContext(TemporaryDirectory()))

    def test_the_final_measurement_answers_each_test_problem_once_by_default(self):
        report, (final,) = run(self.directory())
        data = final['receipt']['data']
        self.assertEqual((final['operation']['arguments']['split'], data['count'], data['quality_metrics']['correct']),
                         ('test', 2, 2))
        self.assertNotIn('trials', final['operation']['arguments'])
        self.assertEqual(report['development']['score'], 1)

    def test_test_trials_repeats_every_test_problem_in_the_final_measurement(self):
        report, (final,) = run(self.directory(), test_trials=3)
        data = final['receipt']['data']
        # Each of the two test problems was answered three times, correctly only the first time. The Host's
        # receipt for a sealed split carries the totals over all answers and no per-problem score.
        self.assertEqual((final['operation']['arguments']['trials'], data['count'], data['quality_metrics']['correct']),
                         (3, 6, 2))
        self.assertAlmostEqual(data['quality_metrics']['accuracy'], 1 / 3)
        self.assertNotIn('scores', data)
        self.assertEqual({question: first_answer_only.asked[question] for question, _ in PROBLEMS['test']},
                         {question: 3 for question, _ in PROBLEMS['test']})
        # The Controller measured the development split once and reports nothing from the test split.
        self.assertEqual({question: first_answer_only.asked[question] for question, _ in PROBLEMS['dev']},
                         {question: 1 for question, _ in PROBLEMS['dev']})
        self.assertNotIn('test', json.dumps(report))

    def test_test_trials_is_validated_before_the_run(self):
        for options, message in (({'test_trials': 0}, 'test_trials must be an integer from 1 to 16'),
                                 ({'test_trials': 17}, 'test_trials must be an integer from 1 to 16'),
                                 ({'test_trials': 2, 'split_roles': {'dev': 'dev'}},
                                  'test_trials requires the sealed test split'),
                                 ({'test_trials': 2, 'mode': 'inference_search'},
                                  'one seeded actor call per problem')):
            with self.subTest(options=options), redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
                run(self.directory(), **options)
            self.assertIn(message, errors.getvalue())


class Prepare2026Test(unittest.TestCase):
    def test_numbered_answers_pair_with_statements_by_paper_and_number(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        papers = [(group, number) for group in ('I', 'II') for number in range(1, 16)]
        statements = ''.join(json.dumps({'problem_id': f'AIME2026-{group}-{number:02d}', 'year': '2026',
                                         'statement': f'Paper {group} problem {number}.'}) + '\n'
                             for group, number in reversed(papers)).encode()
        answers = ''.join(json.dumps({'id': i, 'problem': 'unused', 'answer': i * 7}) + '\n'
                          for i in range(1, 31)).encode()
        (root / 'aime2026.jsonl').write_bytes(statements)
        (root / 'aime2026-answers.jsonl').write_bytes(answers)
        keys = {(2026, group): sha256(''.join(f'{(offset + number) * 7:03d}\n' for number in range(1, 16)).encode()).hexdigest()
                for group, offset in (('I', 0), ('II', 15))}
        with (patch.dict(prepare_aime.STATEMENTS, {2026: ('revision', sha256(statements).hexdigest())}),
              patch.dict(prepare_aime.NUMBERED_LABELS, {2026: ('owner/name', 'file.jsonl', 'revision', sha256(answers).hexdigest())}),
              patch.dict(prepare_aime.ANSWER_KEYS, keys)):
            rows = [json.loads(line) for line in prepare_aime.convert(2026, root).decode().splitlines()]
            self.assertEqual([(row['id'], row['group'], row['number'], row['answer']) for row in rows[13:17]],
                             [('AIME2026-I-14', 'I', 14, 98), ('AIME2026-I-15', 'I', 15, 105),
                              ('AIME2026-II-01', 'II', 1, 112), ('AIME2026-II-02', 'II', 2, 119)])
            self.assertEqual((rows[15]['prompt'], rows[15]['benchmark']), ('Paper II problem 1.', 'aime2026'))
            (root / 'aime2026-answers.jsonl').write_bytes(answers.replace(b'"answer": 7}', b'"answer": 8}'))
            with self.assertRaisesRegex(ValueError, 'differs from the pinned upstream file'):
                prepare_aime.convert(2026, root)

    def test_the_bundled_test_manifest_keeps_the_frozen_development_files(self):
        configs = prepare_aime.CONFIGS
        held_out = json.loads((configs / 'manifest-dev-2024-2025-test-2026.json').read_text())['splits']
        dev = json.loads((configs / 'manifest.json').read_text())['splits']['dev']
        sealed = json.loads((configs / 'benchmarks.json').read_text())['benchmarks']['aime2025']
        self.assertEqual([(source['benchmark'], source['sha256'], source['count']) for source in held_out['dev']],
                         [('aime2024', dev['sha256'], 30), ('aime2025', sealed['sha256'], 30)])
        self.assertEqual((held_out['test']['benchmark'], held_out['test']['count']), ('aime2026', 30))


if __name__ == '__main__':
    unittest.main()
