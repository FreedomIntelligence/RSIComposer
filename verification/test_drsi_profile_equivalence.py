"""Search outcomes are those of the private-protocol DRSI (5f3513c) on the same deterministic models.

EXPECTED was produced by running scenario() against that commit. Every model request
(proposer and actor, including the Host's sealed answers) and its reply is hashed in
order; the proposals, scores per candidate, winners per round and final selection are
also compared in readable form.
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

from rsicomposer.api import GenerationResponse
from rsicomposer.backends.serving.chat_completions import MockModelBackend
from rsicomposer.cli import main
from verification.test_drsi import PROBLEMS, write_manifest

ANSWERS = {prompt: answer for rows in PROBLEMS.values() for prompt, answer in rows}
SCENARIOS = {
    'prompt_search': ({'mode': 'prompt_search', 'rounds': 6, 'unlock': 'adaptive', 'patience': 1},
                      {'dev': 'dev', 'test': 'sealed'}),
    'prompt_search_always': ({'mode': 'prompt_search', 'rounds': 5, 'unlock': 'always'}, {'dev': 'dev'}),
    'inference_search': ({'mode': 'inference_search', 'rounds': 4, 'unlock': 'always'}, {'dev': 'dev'}),
}


def _number(*parts):
    return int(sha256('\x1f'.join(map(str, parts)).encode()).hexdigest()[:8], 16)


def _reply(request, proposals):
    """Actor skill grows with the approach number; the rule named Rule 2 proposes stronger approaches."""
    if request.role == 'actor':
        instruction = request.system.split('\n\n', 1)[0]
        settings = (request.temperature, request.top_p, request.max_output_tokens, request.enable_thinking)
        skill = int(instruction[9]) + 1 if instruction.startswith('Approach ') else 2
        answer = ANSWERS[request.prompt]
        return answer if _number(instruction, settings, request.prompt) % 6 < skill else answer + 1
    kind, h = request.system.splitlines()[0], _number(proposals, request.system, request.prompt)
    if kind == 'DRSI rule proposal':
        return 'no rule' if h % 5 == 0 else {'rule': f'Rule {h % 3}: change one detail of the instruction.'}
    approach = 3 + h % 2 if json.loads(request.prompt)['mutation_rule'].startswith('Rule 2') else h % 4
    if 'inference_settings' not in request.system:
        return 'no solver' if h % 7 == 0 else {'instruction': f'Approach {approach}: verify the result.'}
    return {'instruction': f'Approach {approach}: verify the result.', 'inference_settings': {
        'temperature': (0.0, 0.5)[h % 2], 'top_p': 1.0, 'max_output_tokens': (64, 128)[h // 2 % 2],
        'enable_thinking': bool(h // 4 % 2)}}


def scenario(mode):
    controller, roles = SCENARIOS[mode]
    log = []

    def generate(request):
        value = _reply(request, sum(row[0] == 'decision_maker' for row in log))
        text = rf'\boxed{{{value}}}' if isinstance(value, int) else value if isinstance(value, str) else json.dumps(value)
        log.append([request.role, request.system, request.prompt, request.temperature, request.top_p, request.seed,
                    request.max_output_tokens, request.enable_thinking, text])
        return GenerationResponse(text, request.model, simulated=True)

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        manifest = write_manifest(root)
        if 'test' not in roles:
            document = json.loads(manifest.read_text())
            del document['splits']['test']
            manifest.write_text(json.dumps(document))
        model = {'backend_id': 'fixture', 'model_id': 'fixture-model', 'revision': 'v1'}
        config = root / 'launch.json'
        config.write_text(json.dumps({
            'objective': 'Compare DRSI solvers', 'data_dir': str(root / 'run'), 'max_decision_steps': 200,
            'backends': {'fixture': {'kind': 'mock'}}, 'roles': {'actor': model, 'decision_maker': model},
            'framework': {'method': {'name': 'drsi', 'config': {
                'controller': controller,
                'labs': {'math': {'manifest': str(manifest), 'split_roles': roles}}}}}}))
        argv = ['rsicomposer', 'run', '--config', str(config), '--no-monitor']
        with (patch.object(sys, 'argv', argv), redirect_stdout(StringIO()) as output,
              patch.object(MockModelBackend, 'generate', side_effect=generate)):
            main()
    result = json.loads(output.getvalue())
    report = result['controller_report']
    keys = ('instruction', 'inference_settings')

    def arm(row):
        return {**{k: row[k] for k in keys if k in row}, 'status': row['status'], 'score': row.get('score')}

    return {
        'status': result['status'],
        'model_requests': len(log),
        'model_requests_sha256': sha256(json.dumps(log).encode()).hexdigest(),
        'proposals': [row[8] for row in log if row[0] == 'decision_maker'],
        'baseline': report['baseline']['score'],
        'rounds': [{'unlocked': row['unlocked'], 'candidate_rule': row['candidate_rule'], 'winner': row['winner'],
                    'rule_adopted': row['rule_adopted'], 'control': arm(row['control']),
                    'challenger': arm(row['challenger'])} for row in report['rounds']],
        'selected': {'instruction': report['solver_instruction'], 'inference_settings': report.get('inference_settings'),
                     'mutation_rule': report['mutation_rule'], 'score': report['development']['score']},
        'sealed': [event['receipt']['data']['quality_metrics']['accuracy']
                   for event in result['events'] if event.get('phase') == 'host_finish'],
    }


EXPECTED = {'prompt_search': {'status': 'finished',
                   'model_requests': 30,
                   'model_requests_sha256': '3112ba720f745f1b5f1a685b04ac2b36844190592264f4fd3b26c0613f2a83e8',
                   'proposals': ['no solver',
                                 'no solver',
                                 '{"rule": "Rule 2: change one detail of the instruction."}',
                                 '{"instruction": "Approach 1: verify the result."}',
                                 '{"instruction": "Approach 4: verify the result."}',
                                 '{"instruction": "Approach 3: verify the result."}',
                                 '{"instruction": "Approach 3: verify the result."}',
                                 'no rule',
                                 '{"instruction": "Approach 3: verify the result."}',
                                 '{"instruction": "Approach 3: verify the result."}',
                                 'no rule',
                                 '{"instruction": "Approach 3: verify the result."}',
                                 '{"instruction": "Approach 4: verify the result."}',
                                 '{"rule": "Rule 0: change one detail of the instruction."}',
                                 '{"instruction": "Approach 3: verify the result."}',
                                 '{"instruction": "Approach 1: verify the result."}'],
                   'baseline': 0.0,
                   'rounds': [{'unlocked': False,
                               'candidate_rule': None,
                               'winner': 'incumbent',
                               'rule_adopted': False,
                               'control': {'instruction': None, 'status': 'invalid', 'score': None},
                               'challenger': {'instruction': None, 'status': 'invalid', 'score': None}},
                              {'unlocked': True,
                               'candidate_rule': 'Rule 2: change one detail of the instruction.',
                               'winner': 'challenger',
                               'rule_adopted': True,
                               'control': {'instruction': 'Approach 1: verify the result.',
                                           'status': 'evaluated',
                                           'score': 0.3333333333333333},
                               'challenger': {'instruction': 'Approach 4: verify the result.',
                                              'status': 'evaluated',
                                              'score': 0.6666666666666666}},
                              {'unlocked': False,
                               'candidate_rule': None,
                               'winner': 'incumbent',
                               'rule_adopted': False,
                               'control': {'instruction': 'Approach 3: verify the result.',
                                           'status': 'evaluated',
                                           'score': 0.6666666666666666},
                               'challenger': {'instruction': 'Approach 3: verify the result.',
                                              'status': 'reused',
                                              'score': 0.6666666666666666}},
                              {'unlocked': True,
                               'candidate_rule': None,
                               'winner': 'incumbent',
                               'rule_adopted': False,
                               'control': {'instruction': 'Approach 3: verify the result.',
                                           'status': 'reused',
                                           'score': 0.6666666666666666},
                               'challenger': {'instruction': 'Approach 3: verify the result.',
                                              'status': 'reused',
                                              'score': 0.6666666666666666}},
                              {'unlocked': True,
                               'candidate_rule': None,
                               'winner': 'incumbent',
                               'rule_adopted': False,
                               'control': {'instruction': 'Approach 3: verify the result.',
                                           'status': 'reused',
                                           'score': 0.6666666666666666},
                               'challenger': {'instruction': 'Approach 4: verify the result.',
                                              'status': 'reused',
                                              'score': 0.6666666666666666}},
                              {'unlocked': True,
                               'candidate_rule': 'Rule 0: change one detail of the instruction.',
                               'winner': 'incumbent',
                               'rule_adopted': False,
                               'control': {'instruction': 'Approach 3: verify the result.',
                                           'status': 'reused',
                                           'score': 0.6666666666666666},
                               'challenger': {'instruction': 'Approach 1: verify the result.',
                                              'status': 'reused',
                                              'score': 0.3333333333333333}}],
                   'selected': {'instruction': 'Approach 4: verify the result.',
                                'inference_settings': None,
                                'mutation_rule': 'Rule 2: change one detail of the instruction.',
                                'score': 0.6666666666666666},
                   'sealed': [0.5]},
 'prompt_search_always': {'status': 'finished',
                          'model_requests': 30,
                          'model_requests_sha256': 'b78a7d074f0fc937986d91e046f9faa8e2a4d6f64eec07aa5aeb352a2cc36fdf',
                          'proposals': ['{"rule": "Rule 2: change one detail of the instruction."}',
                                        'no solver',
                                        'no solver',
                                        'no rule',
                                        '{"instruction": "Approach 1: verify the result."}',
                                        '{"instruction": "Approach 0: verify the result."}',
                                        'no rule',
                                        '{"instruction": "Approach 2: verify the result."}',
                                        '{"instruction": "Approach 1: verify the result."}',
                                        '{"rule": "Rule 1: change one detail of the instruction."}',
                                        '{"instruction": "Approach 0: verify the result."}',
                                        '{"instruction": "Approach 3: verify the result."}',
                                        'no rule',
                                        '{"instruction": "Approach 0: verify the result."}',
                                        '{"instruction": "Approach 1: verify the result."}'],
                          'baseline': 0.0,
                          'rounds': [{'unlocked': True,
                                      'candidate_rule': 'Rule 2: change one detail of the instruction.',
                                      'winner': 'incumbent',
                                      'rule_adopted': False,
                                      'control': {'instruction': None, 'status': 'invalid', 'score': None},
                                      'challenger': {'instruction': None, 'status': 'invalid', 'score': None}},
                                     {'unlocked': True,
                                      'candidate_rule': None,
                                      'winner': 'control',
                                      'rule_adopted': False,
                                      'control': {'instruction': 'Approach 1: verify the result.',
                                                  'status': 'evaluated',
                                                  'score': 0.3333333333333333},
                                      'challenger': {'instruction': 'Approach 0: verify the result.',
                                                     'status': 'evaluated',
                                                     'score': 0.0}},
                                     {'unlocked': True,
                                      'candidate_rule': None,
                                      'winner': 'incumbent',
                                      'rule_adopted': False,
                                      'control': {'instruction': 'Approach 2: verify the result.',
                                                  'status': 'evaluated',
                                                  'score': 0.3333333333333333},
                                      'challenger': {'instruction': 'Approach 1: verify the result.',
                                                     'status': 'reused',
                                                     'score': 0.3333333333333333}},
                                     {'unlocked': True,
                                      'candidate_rule': 'Rule 1: change one detail of the instruction.',
                                      'winner': 'challenger',
                                      'rule_adopted': True,
                                      'control': {'instruction': 'Approach 0: verify the result.',
                                                  'status': 'reused',
                                                  'score': 0.0},
                                      'challenger': {'instruction': 'Approach 3: verify the result.',
                                                     'status': 'evaluated',
                                                     'score': 0.6666666666666666}},
                                     {'unlocked': True,
                                      'candidate_rule': None,
                                      'winner': 'incumbent',
                                      'rule_adopted': False,
                                      'control': {'instruction': 'Approach 0: verify the result.',
                                                  'status': 'reused',
                                                  'score': 0.0},
                                      'challenger': {'instruction': 'Approach 1: verify the result.',
                                                     'status': 'reused',
                                                     'score': 0.3333333333333333}}],
                          'selected': {'instruction': 'Approach 3: verify the result.',
                                       'inference_settings': None,
                                       'mutation_rule': 'Rule 1: change one detail of the instruction.',
                                       'score': 0.6666666666666666},
                          'sealed': []},
 'inference_search': {'status': 'finished',
                      'model_requests': 33,
                      'model_requests_sha256': '92000998a92119e61c9867ccc8dd6178db7067df78978acf4b481856843d7075',
                      'proposals': ['{"rule": "Rule 0: change one detail of the instruction."}',
                                    '{"instruction": "Approach 3: verify the result.", "inference_settings": '
                                    '{"temperature": 0.5, "top_p": 1.0, "max_output_tokens": 128, '
                                    '"enable_thinking": true}}',
                                    '{"instruction": "Approach 1: verify the result.", "inference_settings": '
                                    '{"temperature": 0.5, "top_p": 1.0, "max_output_tokens": 64, '
                                    '"enable_thinking": false}}',
                                    '{"rule": "Rule 1: change one detail of the instruction."}',
                                    '{"instruction": "Approach 0: verify the result.", "inference_settings": '
                                    '{"temperature": 0.0, "top_p": 1.0, "max_output_tokens": 64, '
                                    '"enable_thinking": true}}',
                                    '{"instruction": "Approach 2: verify the result.", "inference_settings": '
                                    '{"temperature": 0.0, "top_p": 1.0, "max_output_tokens": 128, '
                                    '"enable_thinking": true}}',
                                    '{"rule": "Rule 1: change one detail of the instruction."}',
                                    '{"instruction": "Approach 0: verify the result.", "inference_settings": '
                                    '{"temperature": 0.0, "top_p": 1.0, "max_output_tokens": 64, '
                                    '"enable_thinking": false}}',
                                    '{"instruction": "Approach 3: verify the result.", "inference_settings": '
                                    '{"temperature": 0.5, "top_p": 1.0, "max_output_tokens": 128, '
                                    '"enable_thinking": true}}',
                                    '{"rule": "Rule 2: change one detail of the instruction."}',
                                    '{"instruction": "Approach 3: verify the result.", "inference_settings": '
                                    '{"temperature": 0.5, "top_p": 1.0, "max_output_tokens": 128, '
                                    '"enable_thinking": true}}',
                                    '{"instruction": "Approach 3: verify the result.", "inference_settings": '
                                    '{"temperature": 0.0, "top_p": 1.0, "max_output_tokens": 64, '
                                    '"enable_thinking": false}}'],
                      'baseline': 0.6666666666666666,
                      'rounds': [{'unlocked': True,
                                  'candidate_rule': 'Rule 0: change one detail of the instruction.',
                                  'winner': 'incumbent',
                                  'rule_adopted': False,
                                  'control': {'instruction': 'Approach 3: verify the result.',
                                              'inference_settings': {'temperature': 0.5,
                                                                     'top_p': 1.0,
                                                                     'max_output_tokens': 128,
                                                                     'enable_thinking': True},
                                              'status': 'evaluated',
                                              'score': 0.3333333333333333},
                                  'challenger': {'instruction': 'Approach 1: verify the result.',
                                                 'inference_settings': {'temperature': 0.5,
                                                                        'top_p': 1.0,
                                                                        'max_output_tokens': 64,
                                                                        'enable_thinking': False},
                                                 'status': 'evaluated',
                                                 'score': 0.3333333333333333}},
                                 {'unlocked': True,
                                  'candidate_rule': 'Rule 1: change one detail of the instruction.',
                                  'winner': 'incumbent',
                                  'rule_adopted': False,
                                  'control': {'instruction': 'Approach 0: verify the result.',
                                              'inference_settings': {'temperature': 0.0,
                                                                     'top_p': 1.0,
                                                                     'max_output_tokens': 64,
                                                                     'enable_thinking': True},
                                              'status': 'evaluated',
                                              'score': 0.3333333333333333},
                                  'challenger': {'instruction': 'Approach 2: verify the result.',
                                                 'inference_settings': {'temperature': 0.0,
                                                                        'top_p': 1.0,
                                                                        'max_output_tokens': 128,
                                                                        'enable_thinking': True},
                                                 'status': 'evaluated',
                                                 'score': 0.6666666666666666}},
                                 {'unlocked': True,
                                  'candidate_rule': 'Rule 1: change one detail of the instruction.',
                                  'winner': 'incumbent',
                                  'rule_adopted': False,
                                  'control': {'instruction': 'Approach 0: verify the result.',
                                              'inference_settings': {'temperature': 0.0,
                                                                     'top_p': 1.0,
                                                                     'max_output_tokens': 64,
                                                                     'enable_thinking': False},
                                              'status': 'evaluated',
                                              'score': 0.3333333333333333},
                                  'challenger': {'instruction': 'Approach 3: verify the result.',
                                                 'inference_settings': {'temperature': 0.5,
                                                                        'top_p': 1.0,
                                                                        'max_output_tokens': 128,
                                                                        'enable_thinking': True},
                                                 'status': 'reused',
                                                 'score': 0.3333333333333333}},
                                 {'unlocked': True,
                                  'candidate_rule': 'Rule 2: change one detail of the instruction.',
                                  'winner': 'incumbent',
                                  'rule_adopted': False,
                                  'control': {'instruction': 'Approach 3: verify the result.',
                                              'inference_settings': {'temperature': 0.5,
                                                                     'top_p': 1.0,
                                                                     'max_output_tokens': 128,
                                                                     'enable_thinking': True},
                                              'status': 'reused',
                                              'score': 0.3333333333333333},
                                  'challenger': {'instruction': 'Approach 3: verify the result.',
                                                 'inference_settings': {'temperature': 0.0,
                                                                        'top_p': 1.0,
                                                                        'max_output_tokens': 64,
                                                                        'enable_thinking': False},
                                                 'status': 'evaluated',
                                                 'score': 0.0}}],
                      'selected': {'instruction': 'Solve the math problem and check your answer.',
                                   'inference_settings': {'temperature': 0.0,
                                                          'top_p': 1.0,
                                                          'max_output_tokens': 32768,
                                                          'enable_thinking': False},
                                   'mutation_rule': 'Make one concrete change to the incumbent instruction to '
                                                    'improve performance on the described task. Use the '
                                                    'development scores to decide what to retain or change. '
                                                    'Preserve the task requirements and output format.',
                                   'score': 0.6666666666666666},
                      'sealed': []}}


class ProfileEquivalenceTest(unittest.TestCase):
    def test_proposals_scores_winners_and_selection_match_the_private_protocol(self):
        for mode, expected in EXPECTED.items():
            with self.subTest(mode=mode):
                self.assertEqual(scenario(mode), expected)


if __name__ == '__main__':
    print(json.dumps({mode: scenario(mode) for mode in SCENARIOS}, indent=1))
