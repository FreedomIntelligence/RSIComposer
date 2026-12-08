"""Exercise joint search with the real math grader and the existing three-question dev fixture."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from rsicomposer.algorithms.drsi import AIME_TASK_DESCRIPTION, INSTRUCTION
from rsicomposer.algorithms.drsi.inference_lab import InferenceSearchMathLab
from rsicomposer.algorithms.drsi.inference_settings import baseline_settings
from rsicomposer.algorithms.drsi.proposer import SEED_RULE
from rsicomposer.algorithms.drsi.search import InferenceSearchController, PromptSearchController
from rsicomposer.algorithms.drsi.lab import DRSIMathLab
from rsicomposer.api import DecisionInput, ExecutionStatus, GenerationResponse, ModelRef
from rsicomposer.runtime.storage.artifacts import InMemoryArtifactStore
from verification.test_drsi import PROBLEMS, write_manifest


CEILING = 64
HISTORY = ('instruction', 'inference_settings', 'score', 'count', 'simulated')


def candidate(**settings):
    return {'instruction': INSTRUCTION, 'inference_settings': {**baseline_settings(CEILING), **settings}}


class InferenceSearchTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        model = ModelRef('mock', 'fixture', 'v1')
        self.requests = []
        self.context = SimpleNamespace(roles={'actor': model, 'decision_maker': model},
                                       models=SimpleNamespace(generate=self.reply), artifacts=InMemoryArtifactStore())
        self.lab_config = {'manifest': str(write_manifest(root)), 'split_roles': {'dev': 'dev', 'test': 'sealed'},
                           'max_output_tokens': CEILING}
        self.lab = InferenceSearchMathLab(self.context, self.lab_config)
        self.context.lab_catalog = SimpleNamespace(primary_metric=lambda alias: self.lab.primary_metric())
        self.options = {'mode': 'inference_search', 'unlock': 'always', 'max_output_tokens': CEILING,
                        'task_description': AIME_TASK_DESCRIPTION, 'initial_instruction': INSTRUCTION}

    def reply(self, request):
        self.requests.append(request)
        if request.role == 'decision_maker':
            value = next(self.replies)
            text = value if isinstance(value, str) else json.dumps(value)
        else:
            # Two constant actors. The Lab grades each answer against the frozen dev questions.
            text = r'\boxed{7}' if request.enable_thinking else r'\boxed{0}'
        return GenerationResponse(text, request.model, simulated=True)

    def assert_receipt_must_match(self, controller, call, receipt):
        data = receipt.data
        operation = call.name.removeprefix('math.')
        drop = lambda *keys: {k: v for k, v in data.items() if k not in keys}
        if operation == 'evaluate':
            corruptions = [drop('scores'), drop('valid'), {**data, 'valid': False}, {**data, 'scored': False},
                           {**data, 'scores': []}, {**data, 'quality_metrics': {}},
                           # A later measurement must cover as many items as the baseline.
                           *([{**data, 'scores': data['scores'][:-1]}] if controller.evaluations else [])]
        elif operation == 'register':
            corruptions = [drop('candidate_id'), {**data, 'candidate_id': ' '}]
        else:
            corruptions = [drop('candidate_id'), {**data, 'candidate_id': data['candidate_id'] + '!'}]
        before = controller.state()
        for bad in corruptions:
            with self.subTest(phase=controller.phase, operation=operation, fields=tuple(bad)), self.assertRaises(ValueError):
                controller.decide(DecisionInput('', feedbacks=(replace(receipt, data=bad),)))
            self.assertEqual(controller.state(), before)

    def search(self, rounds, replies, *, check_binding=False):
        self.replies = iter(replies)
        config = {**self.options, 'rounds': rounds}
        controller = InferenceSearchController(self.context, config)
        window = DecisionInput('')
        for _ in range(4 * rounds + 4):  # baseline, up to two registrations and measurements per round, selection, finish
            action = controller.decide(window)
            if action.kind == 'finish':
                break
            self.assertEqual(action.kind, 'invoke')
            call, = action.operations
            # Restore after dispatch, before the receipt. Waiting must spend no proposal or actor calls.
            state = json.loads(json.dumps(controller.state(), sort_keys=True))
            controller = InferenceSearchController(self.context, config)
            controller.restore(state)
            self.assertEqual(controller.decide(DecisionInput('', pending=(call.call_id,))).kind, 'wait')
            if call.name == 'math.register':
                self.assertEqual(set(call.arguments['candidate']), {'instruction', 'inference_settings'})
            elif call.name == 'math.evaluate':
                self.assertEqual({k: v for k, v in call.arguments.items() if k not in ('candidate_id', 'baseline')},
                                 {'split': 'dev', 'indices': None})
            else:
                self.assertEqual(call.name, 'math.select')
                self.assertEqual(set(call.arguments), {'candidate_id'})
            receipt = self.lab.execute(replace(call, name=call.name.removeprefix('math.')))
            self.assertEqual(receipt.status, ExecutionStatus.COMPLETED)
            if check_binding:
                self.assert_receipt_must_match(controller, call, receipt)
            window = DecisionInput('', feedbacks=(receipt,))
        else:
            self.fail('Search exceeded the two-arm operation budget')
        restored = InferenceSearchController(self.context, config)
        restored.restore(json.loads(json.dumps(controller.state())))
        self.assertEqual(restored.report(), controller.report())
        self.assertEqual(restored.decide(DecisionInput('')).kind, 'finish')
        return restored

    def test_pair_cache_and_tied_winner_survive_restore_through_every_phase(self):
        control = candidate(top_p=0.8)  # Distinct from the greedy baseline even at temperature zero.
        winner = candidate(enable_thinking=True, temperature=0.4, top_p=0.8, max_output_tokens=48)
        tied = candidate(enable_thinking=True, max_output_tokens=32)
        rule = 'Retain the useful instruction and try a change in actor settings.'
        policy = self.search(2, [{'rule': rule}, control, winner, {'rule': 'Try a smaller output cap.'}, control, tied],
                             check_binding=True)
        report = policy.report()
        first, second = report['rounds']
        self.assertEqual((first['winner'], first['rule_adopted']), ('challenger', True))
        self.assertEqual((second['winner'], second['rule_adopted']), ('incumbent', False))
        self.assertEqual(first['rule_before'], SEED_RULE)
        self.assertEqual(first['control']['rule'], SEED_RULE)
        self.assertEqual(first['challenger']['rule'], rule)
        self.assertEqual(first['control']['status'], 'evaluated')
        self.assertEqual((second['control']['status'], second['control']['call_id']), ('reused', first['control']['call_id']))
        self.assertEqual((report['solver_instruction'], report['inference_settings'], report['mutation_rule']),
                         (winner['instruction'], winner['inference_settings'], rule))
        self.assertEqual(report['baseline']['inference_settings'], candidate()['inference_settings'])
        self.assertEqual(report['development']['inference_settings'], winner['inference_settings'])
        self.assertEqual(report['selection'], {'call_id': report['selection']['call_id'],
                         'candidate_id': first['challenger']['candidate_id'],
                         'evaluation_call_id': first['challenger']['call_id'], **winner})
        self.assertEqual(second['incumbent_before']['call_id'], first['challenger']['call_id'])
        self.assertEqual(second['challenger']['score'], first['challenger']['score'])
        proposals = [r for r in self.requests if r.role == 'decision_maker']
        self.assertEqual(len(proposals), 6)
        self.assertEqual(sum(r.role == 'actor' for r in self.requests), 4 * len(PROBLEMS['dev']))
        for i, request in enumerate(proposals):
            payload = json.loads(request.prompt)
            measured = policy.evaluations[:1 if i < 3 else 3]
            self.assertEqual(payload['development_history'], [{k: row[k] for k in HISTORY} for row in measured])
            self.assertEqual(payload['incumbent'], candidate() if i < 3 else winner)
            self.assertEqual((request.temperature, request.max_output_tokens), (0.7, CEILING))
        # A checkpoint must keep every measured arm attached to its own evidence ID.
        invalid = policy.state()
        invalid['rounds'][0]['control']['inference_settings'] = winner['inference_settings']
        for corrupted in (invalid, {**policy.state(), 'selection': None}):
            with self.assertRaises(ValueError):
                policy.restore(corrupted)
        self.assertEqual(policy.report(), report)

    def test_invalid_control_cannot_adopt_new_rule_or_receive_baseline_settings(self):
        policy = self.search(1, [{'rule': 'Try a different actor configuration.'},
                                {'instruction': INSTRUCTION}, candidate(enable_thinking=True)])
        trial, = policy.report()['rounds']
        self.assertEqual((trial['control']['status'], trial['control']['inference_settings'], trial['control']['call_id']),
                         ('invalid', None, None))
        self.assertEqual((trial['winner'], trial['rule_adopted'], policy.mutation_rule), ('challenger', False, SEED_RULE))
        self.assertEqual(len(policy.evaluations), 2)

    def test_equal_improving_arms_keep_the_control_rule(self):
        control = candidate(enable_thinking=True)
        policy = self.search(1, [{'rule': 'Try another token cap.'}, control,
                                candidate(enable_thinking=True, max_output_tokens=32)])
        trial, = policy.report()['rounds']
        self.assertGreater(trial['control']['score'], trial['incumbent_before']['score'])
        self.assertEqual(trial['control']['score'], trial['challenger']['score'])
        self.assertEqual((trial['winner'], trial['rule_adopted'], policy.mutation_rule), ('control', False, SEED_RULE))
        self.assertEqual(policy.report()['inference_settings'], control['inference_settings'])

    def test_twenty_unique_rounds_have_historical_call_budget_and_bounded_history(self):
        replies = []
        for n in range(20):
            replies.extend([{'rule': 'Try a different token cap.'}, candidate(max_output_tokens=2 * n + 1),
                            candidate(max_output_tokens=2 * n + 2)])
        policy = self.search(20, replies)
        proposals = [r for r in self.requests if r.role == 'decision_maker']
        self.assertEqual(Counter(r.system.splitlines()[0] for r in proposals),
                         {'DRSI rule proposal': 20, 'DRSI solver proposal': 40})
        self.assertEqual(sum(r.role == 'actor' for r in self.requests), 41 * len(PROBLEMS['dev']))
        measured = policy.evaluations[:-2]  # History is captured before both arms of the last round.
        for request in proposals[-3:]:
            self.assertEqual(json.loads(request.prompt)['development_history'],
                             [{k: row[k] for k in HISTORY} for row in measured[-8:]])

    def test_proposal_validation_rejects_duplicates_missing_or_forbidden_fields_and_bad_bounds(self):
        policy = InferenceSearchController(self.context, self.options)
        good = candidate()
        encoded = json.dumps(good)
        invalid = [encoded[:-1], {'instruction': INSTRUCTION}, {'inference_settings': good['inference_settings']},
                   {**good, 'seed': 10}, {**good, 'instruction': ' '}, candidate(model='replace'),
                   encoded.replace('"instruction":', '"instruction":"conflict","instruction":'),
                   encoded.replace('"top_p":', '"top_p":0.8,"top_p":'),
                   *[candidate(**{key: value}) for key, value in [
                       ('temperature', True), ('temperature', -0.1), ('temperature', 2.1), ('temperature', float('nan')),
                       ('top_p', 0), ('top_p', 1.1), ('max_output_tokens', True), ('max_output_tokens', CEILING + 1),
                       ('max_output_tokens', 0), ('enable_thinking', 1)]],
                   {**good, 'inference_settings': {k: v for k, v in good['inference_settings'].items() if k != 'top_p'}}]
        for reply in invalid:
            self.replies = iter([reply])
            with self.subTest(reply=reply):
                self.assertIsNone(policy.proposer.solver(SEED_RULE, good, []))
        self.replies = iter(['{"rule":"a","rule":"b"}', candidate(temperature=2, top_p=0.01, max_output_tokens=1)])
        self.assertIsNone(policy.proposer.mutation_rule(SEED_RULE, good, []))
        self.assertEqual(policy.proposer.solver(SEED_RULE, good, []), candidate(temperature=2, top_p=0.01, max_output_tokens=1))
        self.assertEqual(len(self.requests), len(invalid) + 2)
        for request in self.requests:
            for constraint in ('0 <= temperature <= 2', '0 < top_p <= 1', f'1 <= max_output_tokens <= {CEILING}',
                               'enable_thinking', 'boolean'):
                self.assertIn(constraint, request.system)

    def test_initial_rule_matches_prompt_search_and_prompt_state_is_text_only(self):
        options = {**self.options, 'mode': 'prompt_search', 'unlock': 'fixed', 'rounds': 1}
        policy = PromptSearchController(self.context, options)
        joint = InferenceSearchController(self.context, self.options)
        self.assertEqual(policy.mutation_rule, joint.mutation_rule)
        self.assertEqual(policy.mutation_rule, SEED_RULE)
        lab = DRSIMathLab(self.context, self.lab_config)
        register, = policy.decide(DecisionInput('')).operations
        self.assertEqual(register.arguments, {'candidate': {'instruction': INSTRUCTION}})
        receipt = lab.execute(replace(register, name='register'))
        baseline, = policy.decide(DecisionInput('', feedbacks=(receipt,))).operations
        self.assertEqual(baseline.arguments, {'candidate_id': receipt.data['candidate_id'], 'split': 'dev',
                                              'indices': None, 'baseline': True})
        receipt = lab.execute(replace(baseline, name='evaluate'))
        self.replies = iter([{'instruction': INSTRUCTION}] * 2)
        policy.decide(DecisionInput('', feedbacks=(receipt,)))
        state = policy.state()
        self.assertEqual((state['version'], state['incumbent']), (10, INSTRUCTION))
        self.assertNotIn('inference_settings', json.dumps(state))
        resumed = PromptSearchController(self.context, options)
        resumed.restore(json.loads(json.dumps(state, sort_keys=True)))
        self.assertEqual(resumed.state(), state)
        self.assertEqual(resumed.report(), policy.report())
        with self.assertRaises(ValueError):
            joint.restore(state)


if __name__ == '__main__':
    unittest.main()
