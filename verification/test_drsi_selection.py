"""The DRSI Lab over artifact-search/v1 with the real math scorer and the existing DRSI fixture."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsicomposer.algorithms.drsi.lab import DRSIMathLab
from rsicomposer.api import DomainAgent, ExecutionStatus, ModelRef, OperationCall
from rsicomposer.backends.serving.chat_completions import MockModelBackend
from rsicomposer.method_state import LabGroupState
from rsicomposer.runtime.orchestration.lab_group import LabGroup
from rsicomposer.runtime.storage.artifacts import InMemoryArtifactStore
from verification.test_drsi import PROBLEMS, write_manifest


class PromptSearchSelectionTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.manifest = write_manifest(self.root)
        self.config = {'manifest': str(self.manifest), 'split_roles': {'dev': 'dev', 'test': 'sealed'}}
        self.context = SimpleNamespace(roles={'actor': ModelRef('mock', 'fixture', 'v1')},
                                       models=MockModelBackend(), artifacts=InMemoryArtifactStore())

    def mount(self):
        group = LabGroup(artifacts=self.context.artifacts, receipts=self.root / 'receipts')
        self.addCleanup(group.close)
        group.add('math', DRSIMathLab(self.context, self.config))
        return group

    @staticmethod
    def register(group, instruction):
        receipt = group.execute(OperationCall('math.register', {'candidate': {'instruction': instruction}}))
        assert receipt.status == ExecutionStatus.COMPLETED, receipt.error
        return receipt.data['candidate_id']

    @staticmethod
    def evaluate(group, candidate_id, split='dev', indices=None, **options):
        return group.execute(OperationCall('math.evaluate', {'candidate_id': candidate_id, 'split': split,
                                                             'indices': indices, **options}))

    @staticmethod
    def select(group, candidate_id):
        return group.execute(OperationCall('math.select', {'candidate_id': candidate_id}))

    def test_sealed_actor_uses_only_the_selected_full_dev_candidate_after_restore(self):
        group = self.mount()
        with self.assertRaisesRegex(ValueError, 'measured selection'):
            group.finish_step()
        instruction = 'Check each algebraic step.'
        key = self.register(group, instruction)
        self.assertEqual(key, DomainAgent.from_data('instruction', {'instruction': instruction}).sha256)
        self.assertEqual(self.register(group, instruction), key)
        # The call shape of another artifact-search Controller (OPRO's) is accepted as is.
        reordered = self.evaluate(group, key, indices=list(reversed(range(len(PROBLEMS['dev'])))),
                                  baseline=True, request_id='op-1', round=-1, label='search')
        self.assertEqual(reordered.status, ExecutionStatus.COMPLETED)
        self.assertTrue(reordered.simulated)
        self.assertEqual((reordered.data['valid'], reordered.data['scored'], len(reordered.data['scores'])),
                         (True, True, len(PROBLEMS['dev'])))
        # A listed subset, even of every item, is screening rather than a measurement.
        self.assertIn('successfully measured', self.select(group, key).error)
        other = self.register(group, 'Use a different approach.')
        self.assertEqual(self.evaluate(group, other).status, ExecutionStatus.COMPLETED)
        self.assertEqual(self.select(group, other).status, ExecutionStatus.COMPLETED)
        measured = self.evaluate(group, key)
        self.assertEqual(measured.data['request'], {'candidate_id': key, 'split': 'dev', 'indices': None})
        trace = json.loads(self.context.artifacts.read(measured.artifacts[0]))
        self.assertEqual((trace['candidate'], trace['request']), ({'instruction': instruction}, measured.data['request']))
        self.assertEqual(trace['binding'], group.labs['math'].binding())
        selected = self.select(group, key)
        self.assertEqual(selected.status, ExecutionStatus.COMPLETED)
        self.assertEqual(selected.data['candidate_id'], key)

        restored = self.mount()
        LabGroupState(restored).restore(LabGroupState(group).capture())
        with patch.object(self.context.models, 'generate', wraps=self.context.models.generate) as actor:
            final = restored.finish_step()
        self.assertEqual(final['operation']['arguments'], {
            'candidate_id': key, 'split': 'test', 'indices': None, 'request_id': 'host-final-test_selected',
            'round': -1, 'label': 'test_selected'})
        self.assertEqual(final['receipt']['status'], ExecutionStatus.COMPLETED)
        self.assertEqual(final['receipt']['data']['count'], len(PROBLEMS['test']))
        self.assertNotIn('scores', final['receipt']['data'])
        requests = [args[0] for args, kwargs in actor.call_args_list]
        self.assertCountEqual([r.prompt for r in requests], [prompt for prompt, _ in PROBLEMS['test']])
        self.assertTrue(all(r.system.startswith(instruction + '\n\n') for r in requests))
        self.assertIsNone(restored.finish_step())
        self.assertEqual(self.select(restored, other).status, ExecutionStatus.FAILED)

    def test_partial_failed_unknown_and_unregistered_cannot_replace_a_selection(self):
        group = self.mount()
        key = self.register(group, 'Retain this measured solver.')
        self.assertEqual(self.select(group, key).error, 'select requires a successful baseline evaluation')
        self.assertEqual(self.evaluate(group, key, baseline=True).status, ExecutionStatus.COMPLETED)
        self.assertEqual(self.select(group, key).status, ExecutionStatus.COMPLETED)
        partial_key = self.register(group, 'Partial solver.')
        self.assertEqual(self.evaluate(group, partial_key, indices=[0]).status, ExecutionStatus.COMPLETED)
        failures = [self.evaluate(group, partial_key, indices=[len(PROBLEMS['dev'])]),
                    self.evaluate(group, partial_key, indices=[0, 0]),
                    self.evaluate(group, key, split='test'), self.evaluate(group, key, split='train'),
                    self.evaluate(group, 'unregistered'),
                    group.execute(OperationCall('math.register', {'candidate': {'instruction': ' '}})),
                    group.execute(OperationCall('math.register', {'candidate': {'instruction': 'X', 'seed': 1}}))]
        for receipt in failures:
            self.assertEqual(receipt.status, ExecutionStatus.FAILED)
        for candidate in (partial_key, 'unregistered', 'Partial solver.'):
            with self.subTest(candidate=candidate):
                self.assertEqual(self.select(group, candidate).status, ExecutionStatus.FAILED)
        final, = group.labs['math'].final_evaluations()
        self.assertEqual(final.arguments['candidate_id'], key)

    def test_restore_rejects_misassociated_candidates_atomically(self):
        group = self.mount()
        first, second = self.register(group, 'First solver.'), self.register(group, 'Second solver.')
        self.evaluate(group, first, baseline=True)
        self.select(group, first)
        lab = group.labs['math']
        saved = lab.state()
        swapped = deepcopy(saved)
        candidates = swapped['search']['candidates']
        candidates[first], candidates[second] = candidates[second], candidates[first]
        wrong_text = deepcopy(saved)
        wrong_text['search']['candidates'][first]['instruction'] = 'Unmeasured solver.'
        unknown = deepcopy(saved)
        unknown['search']['selected'] = 'unknown'
        for invalid in (swapped, wrong_text, unknown):
            with self.assertRaises(ValueError):
                lab.restore(invalid)
            self.assertEqual(lab.state(), saved)
        different_binding = DRSIMathLab(self.context, {**self.config, 'max_output_tokens': 512})
        with self.assertRaisesRegex(ValueError, 'binding'):
            different_binding.restore(saved)

    def test_dev_only_configuration_has_no_sealed_plan(self):
        document = json.loads(self.manifest.read_text())
        del document['splits']['test']
        self.manifest.write_text(json.dumps(document))
        self.config['split_roles'] = {'dev': 'dev'}
        group = self.mount()
        key = self.register(group, 'Use only development data.')
        undeclared = self.evaluate(group, key, split='test')
        self.assertEqual(undeclared.status, ExecutionStatus.FAILED)
        self.assertEqual(self.evaluate(group, key).status, ExecutionStatus.COMPLETED)
        self.assertEqual(self.select(group, key).status, ExecutionStatus.COMPLETED)
        self.assertIsNone(group.finish_step())


if __name__ == '__main__':
    unittest.main()
