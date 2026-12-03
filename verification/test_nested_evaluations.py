"""A nested run states what its child measured, and the Monitor records it once."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rsicomposer.runtime.execution.nested import _child_evaluations
from rsicomposer.runtime.orchestration.monitor_snapshot import RunSnapshot


def receipt(call_id, name, data, *, source='lab', status='completed'):
    return {'kind': 'receipt', 'source': source, 'request': {'call_id': call_id, 'name': name, 'arguments': {}},
            'output': {'call_id': call_id, 'status': status, 'simulated': False, 'data': data}}


SCORED = {'candidate_id': 'c' * 64, 'split': 'dev', 'model': 'actor', 'benchmarks': {'aime2024': 'a' * 64},
          'quality_metrics': {'accuracy': 0.5, 'correct': 30}, 'scores': [1, 0], 'count': 60}


class NestedEvaluationsTest(unittest.TestCase):
    def test_only_completed_scored_lab_receipts_are_reported(self):
        events = [receipt('register', 'math.register', {'candidate_id': 'c' * 64}),
                  receipt('scored', 'math.evaluate', SCORED),
                  receipt('failed', 'math.evaluate', SCORED, status='failed'),
                  receipt('host', 'host.adopt_controller', SCORED, source='host'),
                  {'kind': 'reflection_trial', 'source': 'controller', 'output': {'development': SCORED}}]
        self.assertEqual(_child_evaluations(events), [{
            'call_id': 'scored', 'operation': 'math.evaluate', 'simulated': False, 'candidate_id': 'c' * 64,
            'split': 'dev', 'model': 'actor', 'benchmarks': {'aime2024': 'a' * 64},
            'quality_metrics': {'accuracy': 0.5, 'correct': 30}}])
        self.assertEqual(_child_evaluations(None), [])

    def test_monitor_records_each_child_evaluation_once(self):
        nested = _child_evaluations([receipt('child-call', 'math.evaluate', SCORED)])
        with TemporaryDirectory() as temp:
            snapshot = RunSnapshot(Path(temp), 'run', 'objective',
                                   metrics={'math': {'name': 'accuracy', 'direction': 'maximize', 'scorer': 'exact'}})
            # The terminal poll and the result call return the same nested result.
            for decision, call, name in (('d1', 'poll-call', 'reflect.poll'), ('d2', 'result-call', 'reflect.result')):
                snapshot.start(decision, name, {}, call_id=call)
                snapshot.record({'decision_id': decision, 'operation_result': {
                    'call_id': call, 'status': 'completed', 'data': {'child_run_id': 'child', 'evaluations': nested}}})
            row, = snapshot.data['evaluations']
            self.assertEqual((row['evaluation_id'], row['call_id'], row['split'], row['benchmark'], row['metrics']),
                             ('child-call', 'poll-call', 'dev', 'aime2024', {'accuracy': 0.5, 'correct': 30}))
            fact, = [event for event in snapshot.data['observation_events'] if event['kind'] == 'host.evaluated']
            self.assertEqual((fact['subject'], fact['call_id'], fact['fields']['primary_metric']),
                             ('c' * 64, 'poll-call', 'accuracy'))


if __name__ == '__main__':
    unittest.main()
