"""PromptPG keeps its test cohort sealed: the Controller trains and selects, the Host scores.

The TabMWP files, the BERT encoder and PyTorch are not needed. The Controller and
the Lab's catalog, admission and final plan are real; the full run replaces only
the Lab's tensor work (encoder, selector, solver) with a stand-in.

    PYTHONPATH=src python -m unittest verification.test_promptpg
"""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsicomposer.api import ArtifactRef, ExecutionStatus, OperationCall, Registry
from rsicomposer.application import Application, ApplicationConfig
from rsicomposer.algorithms import promptpg
from rsicomposer.algorithms.promptpg.controller import PromptPGController
from rsicomposer.algorithms.promptpg.lab import ARMS, PromptPGLab, validate_config
from rsicomposer.runtime.orchestration.profiles import ProfileBinding

PRESET = Path(__file__).resolve().parents[1] / 'src/rsicomposer/algorithms/promptpg/configs/tabmwp.json'
TRAIN = [f'train-{index}' for index in range(5)]
TEST = [f'test-{index}' for index in range(3)]
# Per-batch correct answers by epoch: epoch 2 is the best training epoch.
CORRECT = {1: 0, 2: 1, 3: 0}


def preset():
    return json.loads(PRESET.read_text())


def lab_config():
    return preset()['framework']['method']['config']['labs']['tabmwp']


def lab_context():
    return SimpleNamespace(model_session=None, backends={}, roles={})


class TensorFreeLab(PromptPGLab):
    """Stands in for the encoder, selector and solver over fixed cohorts."""

    def prepare(self, request):
        self.train_ids, self.test_ids, self.steps = set(TRAIN), TEST, 0
        return {'train': TRAIN}, ()

    def train_batch(self, request):
        self.steps += 1
        return {'correct': CORRECT[(self.steps - 1) // 3 + 1]}, ()

    def save(self, request):
        self.best = request['epoch'], None
        return {}, ()

    def select(self, request):
        self.selected = request['epoch']
        return {}, ()

    def evaluate(self, request):
        rows = [{'id': key, 'correct': index == 0} for index, key in enumerate(self.test_ids)]
        artifact = self.context.artifacts.put(json.dumps(rows).encode(), kind='promptpg-heldout')
        return {'correct': 1, 'quality_metrics': {'accuracy': 1 / 3, 'examples': 3}}, (artifact,)


def drive(controller, lab):
    """Run the Controller against a Lab directly, returning every call it issued."""
    calls, feedback = [], None
    while True:
        decision = controller.decide(SimpleNamespace(feedbacks=[feedback] if feedback else []))
        if decision.kind == 'finish':
            return calls
        call, = decision.operations
        calls.append(call)
        result = lab.execute(OperationCall(call.name.removeprefix('tabmwp.'), call.arguments, call.call_id))
        feedback = SimpleNamespace(call_id=call.call_id, status=ExecutionStatus.COMPLETED, data=result.data)


class PromptPGTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()

    def controller(self):
        return PromptPGController(SimpleNamespace(data_dir=self.root), {'epochs': 3, 'batch_size': 2})

    def test_the_controller_trains_selects_and_never_requests_the_test_split(self):
        controller = self.controller()
        calls = drive(controller, TensorFreeLab(lab_context(), lab_config()))
        self.assertEqual([call.name.removeprefix('tabmwp.') for call in calls],
                         ['prepare', *['train_batch'] * 3, 'save', *['train_batch'] * 3, 'save', *['train_batch'] * 3, 'select'])
        self.assertEqual({call.name for call in calls}, set(controller.required_operations()))
        self.assertEqual({call.arguments.get('split') for call in calls}, {'train', None})
        self.assertEqual(calls[-1].arguments, {'epoch': 2})
        self.assertEqual(controller.report(), {'method': 'promptpg', 'training_steps': 9, 'best_train_epoch': 2,
                                               'best_train_correct': 3, 'status': 'completed'})
        self.assertNotIn('test', repr((controller.state(), controller.report())))

    def test_controller_state_replays_into_a_new_controller(self):
        controller, lab = self.controller(), TensorFreeLab(lab_context(), lab_config())
        feedback = None
        for _ in range(3):
            call, = controller.decide(SimpleNamespace(feedbacks=[feedback] if feedback else [])).operations
            result = lab.execute(OperationCall(call.name.removeprefix('tabmwp.'), call.arguments, call.call_id))
            feedback = SimpleNamespace(call_id=call.call_id, status=ExecutionStatus.COMPLETED, data=result.data)
        resumed = self.controller()
        resumed.restore(deepcopy(controller.state()))
        self.assertEqual(resumed.decide(SimpleNamespace(feedbacks=[feedback])).operations[0].arguments,
                         {'split': 'train', 'ids': TRAIN[4:]})

    def test_the_lab_refuses_evaluate_before_a_selection_and_plans_three_sealed_arms_after(self):
        lab = PromptPGLab(lab_context(), lab_config())
        self.assertEqual(lab.split_roles()['test'].after_finish_only, True)
        self.assertEqual(lab.split_roles()['train'].per_item_results, True)
        self.assertEqual(lab.evaluation_operations(), ('evaluate',))
        self.assertEqual(lab.primary_metric().name, 'accuracy')
        self.assertEqual({spec.name for spec in lab.describe()}, {'prepare', 'train_batch', 'save', 'select', 'evaluate'})
        self.assertEqual(lab.final_evaluations(), ())
        with self.assertRaisesRegex(ValueError, 'only after the Controller has selected'):
            lab.execute(OperationCall('evaluate', {'split': 'test', 'arm': 'trained'}))
        for name, request in (('evaluate', {'split': 'test', 'arm': 'trained', 'ids': TEST}),
                              ('evaluate', {'split': 'train', 'arm': 'trained'}),
                              ('train_batch', {'ids': TRAIN}),
                              ('prepare', {})):
            with self.assertRaises(ValueError):
                lab.execute(OperationCall(name, request))
        with self.assertRaisesRegex(ValueError, 'No matching saved'):
            lab.execute(OperationCall('select', {'epoch': 1}))
        lab.selected = 2
        plan = lab.final_evaluations()
        self.assertEqual([(call.name, call.arguments) for call in plan],
                         [('evaluate', {'split': 'test', 'arm': arm}) for arm in ARMS])
        self.assertEqual(len({call.call_id for call in plan}), 3)
        binding = ProfileBinding('tabmwp', lab, lab.describe())
        with self.assertRaisesRegex(ValueError, 'sealed split'):
            binding.check(OperationCall('evaluate', {'split': 'test', 'arm': 'trained'}))
        for call in plan:
            binding.check(call, finishing=True, history=False)

    def test_the_host_scores_the_three_arms_after_the_controller_finishes(self):
        raw = preset()
        selection = raw.pop('framework')
        selection['method']['config']['controller'] = {'epochs': 3, 'batch_size': 2}
        raw.update(backends={'local': {'kind': 'mock'}}, data_dir=str(self.root / 'run'))
        executed = []
        execute = PromptPGLab.execute

        def record(lab, call):
            executed.append((call.name, call.arguments))
            return execute(lab, call)

        with patch.object(promptpg, 'PromptPGLab', TensorFreeLab), patch.object(PromptPGLab, 'execute', record), \
                Application(ApplicationConfig.from_dict(raw, base_dir=self.root),
                            modules=Registry().build(selection)) as app:
            result = app.run(wait_for_jobs=True)
            self.assertEqual((result.status, result.stop_reason), ('finished', 'researcher_finished'))
            finals = [event for event in result.events if event.get('phase') == 'host_finish']
            self.assertEqual([(event['operation']['name'], event['operation']['arguments']) for event in finals],
                             [('tabmwp.evaluate', {'split': 'test', 'arm': arm}) for arm in ARMS])
            self.assertEqual(executed[-4:], [('select', {'epoch': 2}),
                                             *[('evaluate', {'split': 'test', 'arm': arm}) for arm in ARMS]])
            self.assertNotIn('test', {arguments.get('split') for _, arguments in executed[:-3]})
            policy = app.assembly.controller_host.active.policy
            self.assertEqual(policy.report()['best_train_epoch'], 2)
            self.assertNotIn('test-', repr((policy.state(), app.controller_report())))
            ref = finals[0]['receipt']['artifacts'][0]
            with self.assertRaises(PermissionError):
                app.assembly.evidence_view().read(ArtifactRef(**ref))

    def test_validators_reject_unknown_and_invalid_options(self):
        validate_config(lab_config())
        PromptPGController.validate_config({'epochs': 30, 'batch_size': 20})
        for config, message in (({'epochs': 1, 'batch_size': 2, 'evaluation_batch_size': 40}, 'Unknown option'),
                                ({'epochs': 0, 'batch_size': 2}, 'epochs'),
                                ({'epochs': 1}, 'batch_size')):
            with self.assertRaisesRegex(ValueError, message):
                PromptPGController.validate_config(config)
        for change, message in (({'evaluation_batch_size': 40}, 'Unknown option'),
                                ({'candidate_count': 1}, 'candidate_count'),
                                ({'test_count': 7687}, 'TabMWP release'),
                                ({'learning_rate': 0}, 'learning_rate'),
                                ({'seed': True}, 'seed'),
                                ({'encoder_path': ''}, 'encoder_path')):
            with self.assertRaisesRegex(ValueError, message):
                validate_config(lab_config() | change)
        selection = preset()['framework']
        selection['method']['config']['controller']['evaluation_batch_size'] = 40
        with self.assertRaisesRegex(ValueError, 'Unknown option `evaluation_batch_size`'):
            Registry().build(selection)


if __name__ == '__main__':
    unittest.main()
