"""Receipt, iteration and checkpoint contracts for the fixed schedules."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsicomposer.algorithms.drsi import INSTRUCTION, VERSION, evaluation
from rsicomposer.algorithms.drsi.controller import StaticController
from rsicomposer.algorithms.drsi.lab import StaticMathLab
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
        self.math = StaticMathLab(context, {'manifest': str(write_manifest(root)),
                                            'split_roles': {'dev': 'dev', 'test': 'sealed'}})
        self.labs = LabGroup(artifacts=artifacts, receipts=root / 'receipts')
        self.addCleanup(self.labs.close)
        self.labs.add('math', self.math)
        self.context = SimpleNamespace(lab_catalog=LabCatalog(self.labs))
        self.empty = DecisionInput('Measure the fixed solver')

    def test_static_resumes_its_original_call_and_consumes_only_that_receipt(self):
        policy = StaticController(self.context, {})
        policy.restore({'call_id': None, 'development': None})
        call, = policy.decide(self.empty).operations
        self.assertEqual((call.name, call.arguments), ('math.evaluate', evaluation('dev')))
        pending = {'call_id': call.call_id, 'development': None}
        self.assertEqual(policy.state(), pending)

        policy = StaticController(self.context, {})
        policy.restore(pending)
        other = self.labs.execute(OperationCall('math.inspect', {}))
        with self.assertRaisesRegex(RuntimeError, 'previous iteration receipt'):
            policy.decide(DecisionInput('measure', feedbacks=(other,), pending=('unrelated',)))
        wait = policy.decide(DecisionInput('measure', feedbacks=(other,), pending=(call.call_id,)))
        self.assertEqual(wait.kind, 'wait')
        self.assertEqual(policy.state(), pending)

        receipt = self.labs.execute(call)
        self.assertEqual(receipt.status, ExecutionStatus.COMPLETED)
        self.assertEqual(policy.decide(DecisionInput('measure', feedbacks=(other, receipt))).kind, 'finish')
        measured = {'accuracy': receipt.data['quality_metrics']['accuracy'], 'count': len(PROBLEMS['dev']),
                    'simulated': True, 'call_id': call.call_id}
        report = {'mode': VERSION, 'solver_instruction': INSTRUCTION, 'development': measured}
        self.assertEqual(policy.report(), report)
        terminal = {'call_id': call.call_id, 'development': measured}
        self.assertEqual(policy.state(), terminal)
        resumed = StaticController(self.context, {})
        resumed.restore(terminal)
        self.assertEqual(resumed.decide(self.empty).kind, 'finish')
        self.assertEqual(resumed.report(), report)

    def test_failed_static_measurement_cannot_finish(self):
        policy = StaticController(self.context, {})
        call, = policy.decide(self.empty).operations
        with patch.object(self.math, 'execute', side_effect=LabToolError('Evaluation unavailable')):
            receipt = self.labs.execute(call)
        self.assertEqual(receipt.status, ExecutionStatus.FAILED)
        with self.assertRaisesRegex(RuntimeError, 'failed DRSI development evaluation'):
            policy.decide(DecisionInput('measure', feedbacks=(receipt,)))
        self.assertEqual(policy.state(), {'call_id': call.call_id, 'development': None})

    def test_single_loop_counts_failed_attempts_and_honors_stop_policy(self):
        for stop in (True, False):
            with self.subTest(stop_on_failure=stop):
                policy = SingleLoopController('math.evaluate', iterations=2, arguments=evaluation('unknown'),
                                              stop_on_failure=stop)
                decision = policy.decide(self.empty)
                for _ in range(1 if stop else 2):
                    self.assertEqual(decision.kind, 'invoke')
                    receipt = self.labs.execute(decision.operations[0])
                    self.assertEqual(receipt.status, ExecutionStatus.FAILED)
                    decision = policy.decide(DecisionInput('measure', feedbacks=(receipt,)))
                self.assertEqual(decision.kind, 'finish')
                self.assertIn('failed' if stop else 'Configured iterations completed', decision.reason)
