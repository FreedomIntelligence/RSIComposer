"""Receipt, iteration and checkpoint contracts for the fixed schedules."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsicomposer.algorithms.drsi import INSTRUCTION, VERSION
from rsicomposer.algorithms.drsi.controller import StaticController
from rsicomposer.algorithms.drsi.lab import DRSIMathLab
from rsicomposer.algorithms.single_loop import SingleLoopController
from rsicomposer.api import (BackendBinding, DecisionInput, ExecutionStatus, LabToolError, ModelRef,
                             OperationCall, build_serving_backend)
from rsicomposer.component_context import LabCatalog
from rsicomposer.runtime.orchestration.lab_group import LabGroup
from rsicomposer.runtime.storage.artifacts import InMemoryArtifactStore
from verification.test_drsi import PROBLEMS, write_manifest


class FixedScheduleTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        artifacts = InMemoryArtifactStore()
        context = SimpleNamespace(roles={'actor': ModelRef('mock', 'fixture', 'v1')}, artifacts=artifacts,
                                  models=build_serving_backend(BackendBinding('mock', 'mock')))
        self.math = DRSIMathLab(context, {'manifest': str(write_manifest(root)),
                                          'split_roles': {'dev': 'dev', 'test': 'sealed'}})
        self.labs = LabGroup(artifacts=artifacts, receipts=root / 'receipts')
        self.addCleanup(self.labs.close)
        self.labs.add('math', self.math)
        self.context = SimpleNamespace(lab_catalog=LabCatalog(self.labs))
        self.empty = DecisionInput('Measure the fixed solver')

    def resumed(self, state):
        policy = StaticController(self.context, {})
        policy.restore(state)
        return policy

    def test_static_resumes_its_original_calls_and_consumes_only_their_receipts(self):
        policy = StaticController(self.context, {})
        self.labs.validate_controller(policy)
        register, = policy.decide(self.empty).operations
        self.assertEqual((register.name, register.arguments), ('math.register', {'candidate': {'instruction': INSTRUCTION}}))
        pending = policy.state()
        policy = self.resumed(pending)
        unrelated = self.labs.execute(OperationCall('math.register', {'candidate': {'instruction': 'Other.'}}))
        with self.assertRaisesRegex(RuntimeError, 'register receipt'):
            policy.decide(DecisionInput('measure', feedbacks=(unrelated,), pending=('unrelated',)))
        self.assertEqual(policy.decide(DecisionInput('measure', pending=(register.call_id,))).kind, 'wait')
        self.assertEqual(policy.state(), pending)

        registered = self.labs.execute(register)
        call, = policy.decide(DecisionInput('measure', feedbacks=(unrelated, registered))).operations
        key = registered.data['candidate_id']
        self.assertEqual((call.name, call.arguments),
                         ('math.evaluate', {'candidate_id': key, 'split': 'dev', 'indices': None, 'baseline': True}))
        policy = self.resumed(policy.state())
        receipt = self.labs.execute(call)
        self.assertEqual(receipt.status, ExecutionStatus.COMPLETED)
        select, = policy.decide(DecisionInput('measure', feedbacks=(receipt,))).operations
        self.assertEqual((select.name, select.arguments), ('math.select', {'candidate_id': key}))
        policy = self.resumed(policy.state())
        self.assertEqual(policy.decide(DecisionInput('measure', feedbacks=(self.labs.execute(select),))).kind, 'finish')
        measured = {'accuracy': receipt.data['quality_metrics']['accuracy'], 'count': len(PROBLEMS['dev']),
                    'simulated': True, 'call_id': call.call_id, 'candidate_id': key}
        report = {'mode': VERSION, 'solver_instruction': INSTRUCTION, 'development': measured}
        self.assertEqual(policy.report(), report)
        resumed = self.resumed(policy.state())
        self.assertEqual(resumed.decide(self.empty).kind, 'finish')
        self.assertEqual(resumed.report(), report)
        final, = self.math.final_evaluations()
        self.assertEqual((final.arguments['candidate_id'], final.arguments['split']), (key, 'test'))

    def test_failed_static_measurement_cannot_finish(self):
        policy = StaticController(self.context, {})
        register, = policy.decide(self.empty).operations
        call, = policy.decide(DecisionInput('measure', feedbacks=(self.labs.execute(register),))).operations
        state = policy.state()
        with patch.object(self.math, 'execute', side_effect=LabToolError('Evaluation unavailable')):
            receipt = self.labs.execute(call)
        self.assertEqual(receipt.status, ExecutionStatus.FAILED)
        with self.assertRaisesRegex(RuntimeError, 'failed DRSI evaluate receipt'):
            policy.decide(DecisionInput('measure', feedbacks=(receipt,)))
        self.assertEqual(policy.state(), state)

    def test_single_loop_counts_failed_attempts_and_honors_stop_policy(self):
        for stop in (True, False):
            with self.subTest(stop_on_failure=stop):
                policy = SingleLoopController('math.evaluate', iterations=2, stop_on_failure=stop,
                                              arguments={'candidate_id': 'unknown', 'split': 'unknown', 'indices': None})
                decision = policy.decide(self.empty)
                for _ in range(1 if stop else 2):
                    self.assertEqual(decision.kind, 'invoke')
                    receipt = self.labs.execute(decision.operations[0])
                    self.assertEqual(receipt.status, ExecutionStatus.FAILED)
                    decision = policy.decide(DecisionInput('measure', feedbacks=(receipt,)))
                self.assertEqual(decision.kind, 'finish')
                self.assertIn('failed' if stop else 'Configured iterations completed', decision.reason)


if __name__ == '__main__':
    unittest.main()
