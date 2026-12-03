"""Child control contract on the checked-in DRSI CPU fixture, using the real MathLab grader."""
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from rsicomposer.algorithms.drsi import reflection_trial as trial
from rsicomposer.algorithms.drsi.proposer import SEED_RULE
from rsicomposer.algorithms.drsi.lab import DRSIMathLab
from rsicomposer.api import BackendBinding, DecisionInput, ModelRef, OperationCall, build_serving_backend
from rsicomposer.runtime.orchestration.lab_group import LabGroup
from rsicomposer.runtime.storage.artifacts import InMemoryArtifactStore
from verification.test_drsi import PROBLEMS, write_manifest


class ReflectionTrialTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        manifest = write_manifest(root)
        spec = json.loads(manifest.read_bytes())
        del spec['splits']['test']
        manifest.write_text(json.dumps(spec))
        self.seed = 'Solve the arithmetic problem.'
        self.proposal = json.dumps({'instruction': self.seed})
        self.requests = []
        owner = self

        class ArithmeticFixture(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                owner.requests.append(payload)
                system, user = (m['content'] for m in payload['messages'])
                # A CPU transport double intentionally proposes the incumbent. The native Lab
                # generates every receipt and trace by actually grading the fixture answers.
                text = (owner.proposal if system.startswith('DRSI solver proposal') else
                        r'\boxed{' + str(sum(map(int, re.findall(r'\d+', user)))) + '}')
                body = json.dumps({'model': payload['model'], 'choices': [{'finish_reason': 'stop',
                                   'message': {'role': 'assistant', 'content': text}}]}).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = self.enterContext(HTTPServer(('127.0.0.1', 0), ArithmeticFixture))
        worker = Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01})
        worker.start()
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)
        transport = build_serving_backend(BackendBinding('cpu', 'chat_completions',
            endpoint=f'http://127.0.0.1:{server.server_port}/v1', json_mode=False))
        model = ModelRef('cpu', 'arithmetic-unit-fixture', 'v1')
        self.context = SimpleNamespace(roles={'actor': model, 'decision_maker': model}, models=transport,
            artifacts=InMemoryArtifactStore(), record=Mock(), parent_run_id='cpu-test-parent')
        options = {'manifest': str(manifest), 'split_roles': {'dev': 'dev'},
                   'primary_metric': {'aggregate': 'pooled-accuracy'}}
        math = DRSIMathLab(self.context, options)
        self.group = LabGroup(artifacts=self.context.artifacts, receipts=root / 'receipts')
        self.group.add('math', math)
        self.addCleanup(self.group.close)
        self.context.lab_catalog = SimpleNamespace(primary_metric=lambda alias: math.primary_metric())
        self.seed_id = self.register(self.seed)
        seed = self.group.execute(OperationCall('math.evaluate', self.request(self.seed_id)))
        self.config = {'baseline': {'instruction': self.seed, 'call_id': seed.call_id,
                       'score': math.primary_metric().value(seed.data), 'count': seed.data['count'],
                       'simulated': seed.simulated}, 'rule': SEED_RULE,
                       'task_description': 'Answer the arithmetic question.', 'max_output_tokens': 32768}
        self.requests.clear()
        self.manifest_hash = sha256(manifest.read_bytes()).hexdigest()

    def register(self, instruction):
        receipt = self.group.execute(OperationCall('math.register', {'candidate': {'instruction': instruction}}))
        return receipt.data['candidate_id']

    @staticmethod
    def request(candidate_id):
        return {'candidate_id': candidate_id, 'split': 'dev', 'indices': None}

    def use_fixture_cohort(self):
        # Scope the protocol to the checked-in tiny fixture in this process only.
        cohort = {f'dev-{i}': 'math' for i in range(len(PROBLEMS['dev']))}
        self.enterContext(patch.object(trial, '_COHORT', cohort))
        self.enterContext(patch.object(trial, 'MANIFEST_SHA256', self.manifest_hash))

    def test_one_proposal_remeasures_seed_and_selects_exact_fresh_evaluation(self):
        self.use_fixture_cohort()
        child = trial.build_trial(self.context, self.config)
        window = DecisionInput('fixture objective')
        register, = child.decide(window).operations
        self.assertEqual((register.name, register.arguments), ('math.register', {'candidate': {'instruction': self.seed}}))
        restored = trial.build_trial(self.context, self.config)
        restored.restore(child.state())
        self.assertEqual(restored.decide(DecisionInput(window.objective, pending=(register.call_id,))).kind, 'wait')
        registered = self.group.execute(register)
        call, = restored.decide(DecisionInput(window.objective, feedbacks=(registered,))).operations
        self.assertEqual((call.name, call.arguments), ('math.evaluate', self.request(self.seed_id)))
        self.assertNotEqual(call.call_id, self.config['baseline']['call_id'])
        evaluating = restored.state()
        restored = trial.build_trial(self.context, self.config)
        restored.restore(evaluating)
        receipt = self.group.execute(call)
        select, = restored.decide(DecisionInput(window.objective, feedbacks=(receipt,))).operations
        self.assertEqual((select.name, select.arguments), ('math.select', {'candidate_id': self.seed_id}))
        again = trial.build_trial(self.context, self.config)
        again.restore(restored.state())
        ack = self.group.execute(select)
        self.assertEqual(again.decide(DecisionInput(window.objective, feedbacks=(ack,))).kind, 'finish')
        self.assertEqual(again.decide(window).kind, 'finish')
        report = again.report()
        self.context.record.assert_called_once_with('reflection_trial', report)
        self.assertEqual(report['status'], 'evaluated')
        self.assertEqual(report['selection'], {'call_id': ack.call_id, 'candidate_id': self.seed_id})
        self.assertEqual((report['candidate_id'], report['evaluation_call_id']), (self.seed_id, receipt.call_id))
        self.assertEqual(report['development']['candidate_id'], self.seed_id)
        self.assertEqual(report['development']['score'], receipt.data['quality_metrics']['accuracy'])
        self.assertEqual(report['development']['count'], receipt.data['count'])
        self.assertEqual(report['development']['trace'], receipt.data['evidence_refs'][0])
        proposer, *actors = self.requests
        prompt = json.loads(proposer['messages'][-1]['content'])
        self.assertEqual((proposer['temperature'], proposer['max_tokens']), (0.7, 32768))
        self.assertEqual(prompt['mutation_rule'], self.config['rule'])
        self.assertEqual(prompt['incumbent'], self.seed)
        self.assertEqual(prompt['development_history'], report['solver_history'])
        self.assertEqual(report['solver_history'], [{k: v for k, v in self.config['baseline'].items() if k != 'call_id'}])
        self.assertCountEqual([r['messages'][-1]['content'] for r in actors], [p for p, _ in PROBLEMS['dev']])
        self.assertTrue(all(r['temperature'] == 0 and r['max_tokens'] == 32768 for r in actors))
        self.assertIsNone(self.group.finish_step())
        swapped = restored.state()
        swapped['instruction'] = 'A different instruction.'
        with self.assertRaisesRegex(ValueError, 'instruction'):
            again.restore(swapped)
        self.assertEqual(again.report(), report)

    def test_trace_binding_and_cohort_survive_projection_checks(self):
        self.use_fixture_cohort()
        call = OperationCall('math.evaluate', self.request(self.seed_id))
        measured = self.group.execute(call)
        output = measured.payload()
        trace = json.loads(self.context.artifacts.read(measured.artifacts[0]))
        prove = lambda instruction, arguments, document: trial.validate_development(
            instruction, arguments, output, document, metric=trial.METRIC)
        point = prove(self.seed, call.arguments, trace)
        self.assertEqual((point['call_id'], point['candidate_id']), (call.call_id, self.seed_id))
        other = self.register('Another instruction.')
        for instruction, changed_args, changed_trace in (
            (self.seed, {**call.arguments, 'indices': [0]}, trace),
            (self.seed, {**call.arguments, 'candidate_id': other}, trace),
            (self.seed, {**call.arguments, 'baseline': True}, trace),
            ('Another instruction.', call.arguments, trace),
            (self.seed, call.arguments, {**trace, 'candidate': {'instruction': 'Another instruction.'}}),
            (self.seed, call.arguments, {**trace, 'binding': {**trace['binding'], 'manifest_sha256': None}}),
            (self.seed, call.arguments, {**trace, 'records': [trace['records'][0]] * len(trace['records'])}),
        ):
            with self.subTest(instruction=instruction, arguments=changed_args), self.assertRaises(ValueError):
                prove(instruction, changed_args, changed_trace)

    def test_invalid_or_simulated_reply_finishes_without_substituting_a_candidate(self):
        self.use_fixture_cohort()
        self.proposal = 'No instruction in the required format.'
        child = trial.build_trial(self.context, self.config)
        self.assertEqual(child.decide(DecisionInput('fixture')).kind, 'finish')
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(child.report()['status'], 'invalid')
        self.assertIsNone(child.report()['instruction'])
        self.assertIsNone(child.report()['development'])
        self.context.models = build_serving_backend(BackendBinding('cpu', 'mock'))
        child = trial.build_trial(self.context, self.config)
        self.assertEqual(child.decide(DecisionInput('fixture')).kind, 'finish')
        self.assertEqual(child.report()['status'], 'failed')
        self.assertIsNone(child.report()['evaluation_call_id'])

    def test_formal_trial_rejects_small_seed_and_failed_child_call(self):
        with self.assertRaisesRegex(ValueError, '60 dev'):
            trial.build_trial(self.context, self.config)
        self.use_fixture_cohort()
        with self.assertRaisesRegex(ValueError, 'real native baseline'):
            trial.build_trial(self.context, {**self.config, 'baseline': {**self.config['baseline'], 'simulated': True}})
        child = trial.build_trial(self.context, self.config)
        call, = child.decide(DecisionInput('fixture')).operations
        different = self.group.execute(OperationCall(call.name, call.arguments))
        self.assertEqual(child.decide(DecisionInput('fixture', feedbacks=(different,))).kind, 'finish')
        self.assertEqual(child.report()['status'], 'failed')
        self.assertIsNone(child.report()['development'])
        self.assertIsNone(child.report()['selection'])


if __name__ == '__main__':
    unittest.main()
