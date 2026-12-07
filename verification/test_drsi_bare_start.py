"""DRSI prompt search starting from the actor with no instruction.

    PYTHONPATH=src python -m unittest verification.test_drsi_bare_start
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


PROBLEMS = [('What is 3 plus 4?', 7), ('What is 6 minus 2?', 4), ('What is twice 6?', 12)]
FORMAT = r'Put the final integer from 0 through 999 in one terminal \boxed{...}.'
WRITTEN = 'Work through the arithmetic step by step.'


def write_manifest(directory):
    data = ''.join(json.dumps({'id': f'dev-{i}', 'prompt': prompt, 'answer': answer}) + '\n'
                   for i, (prompt, answer) in enumerate(PROBLEMS)).encode()
    (directory / 'dev.jsonl').write_bytes(data)
    path = directory / 'manifest.json'
    path.write_text(json.dumps({'schema_version': 1, 'splits': {'dev': {
        'file': 'dev.jsonl', 'count': len(PROBLEMS), 'sha256': sha256(data).hexdigest(),
        'verifier': {'name': 'competition_integer', 'maximum': 999}}}}))
    return path


def reply(request):
    """With no instruction the actor solves the first question; with the written one, the first two."""
    if request.role != 'actor':
        return GenerationResponse(json.dumps({'instruction': WRITTEN}), request.model, simulated=True)
    index = next(i for i, (question, _) in enumerate(PROBLEMS) if question in request.prompt)
    solved = 2 if WRITTEN in request.system else 1
    return GenerationResponse(rf'\boxed{{{PROBLEMS[index][1] + (index >= solved)}}}', request.model, simulated=True)


def run(root, mode='prompt_search', **controller):
    model = {'backend_id': 'fixture', 'model_id': 'fixture-model', 'revision': 'v1'}
    config = root / 'launch.json'
    config.write_text(json.dumps({
        'objective': 'Search question-answering instructions', 'data_dir': str(root / 'run'),
        'backends': {'fixture': {'kind': 'mock'}}, 'roles': {'actor': model, 'decision_maker': model},
        'framework': {'method': {'name': 'drsi', 'config': {
            'controller': {'mode': mode, 'unlock': 'fixed', 'initial_instruction': '',
                           'task_description': 'Answer arithmetic questions with an integer.', **controller},
            'labs': {'math': {'manifest': str(write_manifest(root)), 'split_roles': {'dev': 'dev'}}}}}},
    }), encoding='utf-8')
    argv = ['rsicomposer', 'run', '--config', str(config), '--no-monitor']
    with (patch.object(sys, 'argv', argv), redirect_stdout(StringIO()) as output,
          patch.object(MockModelBackend, 'generate', side_effect=reply) as transport):
        main()
    requests = [args[0] for args, _ in transport.call_args_list]
    return json.loads(output.getvalue())['controller_report'], requests


class BareStartTest(unittest.TestCase):
    def directory(self):
        return Path(self.enterContext(TemporaryDirectory()))

    def test_no_rounds_measure_the_actor_with_only_the_answer_format(self):
        report, requests = run(self.directory(), rounds=0)
        self.assertEqual([(request.role, request.system, request.prompt) for request in requests],
                         [('actor', FORMAT, question) for question, _ in PROBLEMS])
        self.assertEqual(report['solver_instruction'], '')
        self.assertAlmostEqual(report['development']['score'], 1 / 3)

    def test_the_search_writes_its_first_instruction_from_nothing(self):
        report, requests = run(self.directory(), rounds=1)
        proposal = json.loads(next(request.prompt for request in requests if request.role != 'actor'))
        self.assertEqual(json.dumps(proposal).count('"incumbent": ""'), 1)
        written = [request.system for request in requests if request.role == 'actor' and WRITTEN in request.system]
        self.assertEqual(written, [WRITTEN + '\n\n' + FORMAT] * len(PROBLEMS))
        self.assertEqual((report['solver_instruction'], report['rounds'][0]['winner']), (WRITTEN, 'control'))
        self.assertAlmostEqual(report['baseline']['score'], 1 / 3)

    def test_inference_search_needs_a_starting_instruction_and_blank_text_is_not_one(self):
        for options, message in (({'mode': 'inference_search', 'rounds': 1},
                                  'initial_instruction must be nonempty text of at most 2048 characters'),
                                 ({'initial_instruction': ' ', 'rounds': 1},
                                  'initial_instruction must be text of at most 2048 characters')):
            with self.subTest(options=options), redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
                run(self.directory(), **options)
            self.assertIn(message, errors.getvalue())


if __name__ == '__main__':
    unittest.main()
