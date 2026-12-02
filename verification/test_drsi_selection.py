"""Verify prompt selection with the real math scorer and the existing DRSI fixture."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsicomposer.algorithms.drsi.search_lab import PromptSearchMathLab
from rsicomposer.api import ExecutionStatus, LabToolError, ModelRef, OperationCall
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
        group.add('math', PromptSearchMathLab(self.context, self.config))
        return group

    def evaluate(self, group, instruction, split='dev', **selectors):
        return group.execute(OperationCall('math.evaluate', {'split': split, 'instruction': instruction, **selectors}))

    def select(self, group, **arguments):
        return group.execute(OperationCall('math.select', arguments))

    def test_sealed_actor_uses_only_the_selected_full_dev_instruction_after_restore(self):
        group = self.mount()
        with self.assertRaisesRegex(ValueError, 'selected'):
            group.finish_step()
        instruction = 'Check each algebraic step.'
        ids = [f'dev-{i}' for i in reversed(range(len(PROBLEMS['dev'])))]
        measured = self.evaluate(group, instruction, task_ids=ids)
        self.assertEqual(measured.status, ExecutionStatus.COMPLETED)
        self.assertTrue(measured.simulated)
        self.assertEqual(measured.data['count'], len(ids))
        self.assertEqual(measured.data['evaluation_call_id'], measured.call_id)
        other = self.evaluate(group, 'Use a different approach.')
        self.assertEqual(self.select(group, evaluation_call_id=other.call_id).status, ExecutionStatus.COMPLETED)
        selected = self.select(group, evaluation_call_id=measured.call_id)
        self.assertEqual(selected.status, ExecutionStatus.COMPLETED)
        self.assertEqual(selected.data['evaluation_call_id'], measured.call_id)
        self.assertNotEqual(selected.call_id, measured.call_id)

        restored = self.mount()
        LabGroupState(restored).restore(LabGroupState(group).capture())
        with patch.object(self.context.models, 'generate', wraps=self.context.models.generate) as actor:
            final = restored.finish_step()
        self.assertEqual(final['operation']['arguments'], {'split': 'test', 'instruction': instruction})
        self.assertEqual(final['receipt']['status'], ExecutionStatus.COMPLETED)
        self.assertEqual(final['receipt']['data']['count'], len(PROBLEMS['test']))
        requests = [args[0] for args, kwargs in actor.call_args_list]
        self.assertCountEqual([r.prompt for r in requests], [prompt for prompt, _ in PROBLEMS['test']])
        self.assertTrue(all(r.system.startswith(instruction + '\n\n') for r in requests))
        self.assertIsNone(restored.finish_step())
        with self.assertRaises(LabToolError):
            restored.labs['math'].execute(OperationCall('select', {'evaluation_call_id': final['receipt']['call_id']}))

    def test_partial_failed_unknown_and_direct_text_cannot_replace_a_selection(self):
        group = self.mount()
        measured = self.evaluate(group, 'Retain this measured solver.')
        self.assertEqual(self.select(group, evaluation_call_id=measured.call_id).status, ExecutionStatus.COMPLETED)
        partial = self.evaluate(group, 'Partial solver.', task_ids=['dev-0'])
        self.assertEqual(partial.status, ExecutionStatus.COMPLETED)
        self.assertNotIn('evaluation_call_id', partial.data)
        invalid = self.evaluate(group, 'Invalid request.', task_ids=['missing'])
        other_split = self.evaluate(group, 'Unauthorized solver.', split='test')
        unknown_split = self.evaluate(group, 'Unknown split.', split='train')
        for receipt in (invalid, other_split, unknown_split):
            self.assertEqual(receipt.status, ExecutionStatus.FAILED)
        for args in ({'evaluation_call_id': partial.call_id}, {'evaluation_call_id': invalid.call_id},
                     {'evaluation_call_id': other_split.call_id}, {'evaluation_call_id': unknown_split.call_id},
                     {'evaluation_call_id': 'unknown'}, {'evaluation_call_id': 'Partial solver.'},
                     {'instruction': 'Replace the solver.'}, {'evaluation_call_id': measured.call_id, 'instruction': 'X'}):
            with self.subTest(args=args):
                self.assertEqual(self.select(group, **args).status, ExecutionStatus.FAILED)
        final, = group.labs['math'].final_evaluations()
        self.assertEqual(final.arguments['instruction'], 'Retain this measured solver.')

    def test_restore_rejects_misassociated_real_evidence_atomically(self):
        group = self.mount()
        first = self.evaluate(group, 'First solver.')
        second = self.evaluate(group, 'Second solver.')
        self.select(group, evaluation_call_id=first.call_id)
        lab = group.labs['math']
        saved = lab.state()
        swapped = deepcopy(saved)
        swapped['evaluations'][first.call_id] = swapped['evaluations'][second.call_id]
        wrong_text = deepcopy(saved)
        wrong_text['evaluations'][first.call_id]['instruction'] = 'Unmeasured solver.'
        for invalid in (swapped, wrong_text, {**saved, 'selected_call_id': 'unknown'}):
            with self.assertRaises(ValueError):
                lab.restore(invalid)
            self.assertEqual(lab.state(), saved)
        fresh = SimpleNamespace(roles=self.context.roles, models=self.context.models, artifacts=InMemoryArtifactStore())
        with self.assertRaisesRegex(ValueError, 'verify'):
            PromptSearchMathLab(fresh, self.config).restore(saved)
        different_binding = PromptSearchMathLab(self.context, {**self.config, 'max_output_tokens': 512})
        with self.assertRaisesRegex(ValueError, 'binding'):
            different_binding.restore(saved)

    def test_dev_only_configuration_has_no_sealed_plan(self):
        document = json.loads(self.manifest.read_text())
        del document['splits']['test']
        self.manifest.write_text(json.dumps(document))
        self.config['split_roles'] = {'dev': 'dev'}
        group = self.mount()
        undeclared = self.evaluate(group, 'Unknown test split.', split='test')
        self.assertEqual(undeclared.status, ExecutionStatus.FAILED)
        measured = self.evaluate(group, 'Use only development data.')
        self.assertEqual(self.select(group, evaluation_call_id=measured.call_id).status, ExecutionStatus.COMPLETED)
        self.assertIsNone(group.finish_step())


if __name__ == '__main__':
    unittest.main()
