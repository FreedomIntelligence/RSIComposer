"""drsi_prompt_search drives a different artifact-search/v1 Lab: the shared PromptSearchLab used by OPRO and GEPA.

    PYTHONPATH=src python -m unittest verification.test_drsi_artifact_search
"""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsicomposer.algorithms.shared.math_search import PromptSearchLab
from rsicomposer.api import DomainAgent, GenerationResponse
from rsicomposer.backends.serving.chat_completions import MockModelBackend
from rsicomposer.cli import main


PROBLEMS = {'search': [('What is 2 plus 2?', 4)],
            'validation': [('What is 3 plus 4?', 7), ('What is 6 minus 2?', 4), ('What is twice 6?', 12)],
            'test': [('What is 21 divided by 3?', 7), ('What is 9 plus 1?', 10)]}
SEED = 'Answer the question.'
CONTROL = 'Answer the question and check it.'
WINNER = 'Verify every step, then answer the question.'
RULE = 'Ask for explicit verification.'


class FixturePromptLab(PromptSearchLab):
    """OPRO's Lab shape with a plain question template instead of the pinned upstream prompt."""
    template_name = 'fixture-question/v1'

    def render(self, problem, instruction, request):
        return f'{instruction}\nQ: {problem.prompt}\nA:'


def register(registry):
    # The CLI loads this verification file as its sole registration plugin.
    registry.register_lab('fixture_prompt_search', FixturePromptLab, version='1')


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


def fixture_reply(request):
    if request.role == 'actor':
        instruction, question = request.prompt.removesuffix('\nA:').split('\nQ: ')
        answer = dict(pair for rows in PROBLEMS.values() for pair in rows)[question]
        correct = instruction == WINNER or (instruction == CONTROL and 'plus' in question)
        text = rf'\boxed{{{answer if correct else answer + 1}}}'
    elif request.system.startswith('DRSI rule proposal'):
        text = json.dumps({'rule': RULE})
    else:
        text = json.dumps({'instruction': WINNER if json.loads(request.prompt)['mutation_rule'] == RULE else CONTROL})
    return GenerationResponse(text, request.model, simulated=True)


class ForeignLabTest(unittest.TestCase):
    def test_prompt_search_selects_on_validation_and_the_lab_seals_baseline_and_selection(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        model = {'backend_id': 'fixture', 'model_id': 'fixture-model', 'revision': 'v1'}
        config = root / 'launch.json'
        config.write_text(json.dumps({
            'objective': 'Search question-answering instructions', 'data_dir': str(root / 'run'),
            'backends': {'fixture': {'kind': 'mock'}}, 'roles': {'actor': model, 'decision_maker': model},
            'framework': {
                'controller': {'name': 'drsi_prompt_search', 'config': {
                    'mode': 'prompt_search', 'lab': 'qa', 'split': 'validation', 'rounds': 1, 'unlock': 'always',
                    'task_description': 'Answer arithmetic questions with an integer.', 'initial_instruction': SEED}},
                'labs': {'qa': {'name': 'fixture_prompt_search', 'config': {
                    'manifest': str(write_manifest(root)), 'seed': 3, 'max_model_calls': 64,
                    'model': {'max_output_tokens': 256, 'scorer_temperature': 0.0}}}}},
        }), encoding='utf-8')
        argv = ['rsicomposer', 'run', '--config', str(config), '--plugin', __file__, '--no-monitor']
        with (patch.object(sys, 'argv', argv), redirect_stdout(StringIO()) as output,
              patch.object(MockModelBackend, 'generate', side_effect=fixture_reply) as transport):
            main()
        result = json.loads(output.getvalue())
        self.assertEqual(result['status'], 'finished')
        report = result['controller_report']
        trial, = report['rounds']
        self.assertEqual((report['baseline']['score'], trial['control']['score'], trial['challenger']['score']),
                         (0.0, 1 / 3, 1.0))
        self.assertEqual((trial['winner'], trial['rule_adopted'], report['mutation_rule']), ('challenger', True, RULE))
        identity = {text: DomainAgent.from_data('instruction', {'instruction': text}).sha256 for text in (SEED, WINNER)}
        self.assertEqual((report['solver_instruction'], report['selection']['candidate_id']), (WINNER, identity[WINNER]))
        self.assertEqual(report['development']['count'], len(PROBLEMS['validation']))

        # The Lab's own plan: the Host measures the registered baseline and the selection on the sealed split.
        finals = [event for event in result['events'] if event.get('phase') == 'host_finish']
        self.assertEqual([(e['operation']['arguments']['label'], e['operation']['arguments']['candidate_id'])
                          for e in finals], [('test_initial', identity[SEED]), ('test_selected', identity[WINNER])])
        self.assertEqual([e['receipt']['data']['quality_metrics']['accuracy'] for e in finals], [0.0, 1.0])
        requests = [args[0] for args, _ in transport.call_args_list]
        asked = [r.prompt.split('\nQ: ')[1].removesuffix('\nA:') for r in requests if r.role == 'actor']
        self.assertNotIn(PROBLEMS['search'][0][0], asked)
        self.assertEqual(len(asked), 3 * len(PROBLEMS['validation']) + 2 * len(PROBLEMS['test']))
        self.assertTrue(all((r.temperature, r.seed, r.max_output_tokens) == (0.0, 3, 256)
                            for r in requests if r.role == 'actor'))


if __name__ == '__main__':
    unittest.main()
