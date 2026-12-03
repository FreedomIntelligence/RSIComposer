"""Exercise solver decoding through the native Lab using the existing DRSI math fixture."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsicomposer.algorithms.drsi.inference_lab import InferenceSearchMathLab
from rsicomposer.algorithms.drsi.lab import DRSIMathLab
from rsicomposer.api import (BackendBinding, DomainAgent, ExecutionStatus, GenerationRequest, GenerationResponse,
                             LabToolError, ModelRef, OperationCall)
from rsicomposer.backends.serving.chat_completions import MockModelBackend, RemoteModelBackend
from rsicomposer.method_state import LabGroupState
from rsicomposer.runtime.orchestration.lab_group import LabGroup
from rsicomposer.runtime.storage.artifacts import InMemoryArtifactStore
from verification.test_drsi import PROBLEMS, write_manifest


def solver(instruction='Check each algebraic step.', **settings):
    return {'instruction': instruction, 'inference_settings': {
        'temperature': 0.0, 'top_p': 1.0, 'max_output_tokens': 64, 'enable_thinking': False, **settings}}


class InferenceLabTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.manifest = write_manifest(self.root)
        self.config = {'manifest': str(self.manifest), 'split_roles': {'dev': 'dev', 'test': 'sealed'},
                       'max_output_tokens': 128}
        self.context = SimpleNamespace(roles={'actor': ModelRef('mock', 'fixture', 'v1')},
                                       models=MockModelBackend(), artifacts=InMemoryArtifactStore())

    def mount(self, cls=InferenceSearchMathLab):
        group = LabGroup(artifacts=self.context.artifacts, receipts=self.root / 'receipts')
        self.addCleanup(group.close)
        group.add('math', cls(self.context, self.config))
        return group

    @staticmethod
    def register(group, candidate):
        return group.execute(OperationCall('math.register', {'candidate': candidate}))

    def evaluate(self, group, candidate, split='dev', indices=None, **kwargs):
        key = self.register(group, candidate).data['candidate_id']
        return group.execute(OperationCall('math.evaluate', {'candidate_id': key, 'split': split, 'indices': indices,
                                                             **kwargs}))

    @staticmethod
    def select(group, candidate_id):
        return group.execute(OperationCall('math.select', {'candidate_id': candidate_id}))

    def test_protocol_and_one_typed_request_per_problem(self):
        group = self.mount()
        lab = group.labs['math']
        self.assertEqual(group.candidate_identity_fields(), {'math.evaluate': ('candidate_id',),
                                                             'math.select': ('candidate_id',)})
        protocol = lab.binding()['runtime']
        self.assertEqual(protocol, lab.benchmarks['math'].protocol['runtime'])
        self.assertEqual((protocol['name'], protocol['version'], protocol['model_access']),
                         ('drsi-instruction-inference', '1', 'lab-mediated'))
        self.assertEqual(protocol['accepts']['kind'], 'config')
        self.assertEqual(set(protocol['accepts']['fields']), {'instruction', 'inference_settings'})
        schema = protocol['settings']['inference_settings']
        self.assertEqual(schema['properties']['max_output_tokens']['maximum'], 128)
        self.assertIn('SHA256', protocol['settings']['seed_policy'])
        prompt_only = DRSIMathLab(self.context, self.config)
        self.assertEqual(prompt_only.binding()['runtime']['accepts']['kind'], 'instruction')
        self.assertNotEqual(prompt_only.binding()['benchmarks'], lab.binding()['benchmarks'])
        rows = lab.datasets['dev']
        candidates = (solver(temperature=0.7, top_p=0.8, enable_thinking=True),
                      solver('Work backwards.', temperature=2.0, top_p=0.4, max_output_tokens=32),
                      solver(top_p=0.9, max_output_tokens=1))
        for index, candidate in enumerate(candidates):
            order = list(reversed(range(len(rows)))) if index == 1 else None
            with patch.object(self.context.models, 'generate', wraps=self.context.models.generate) as actor:
                receipt = self.evaluate(group, candidate, indices=order)
            self.assertEqual(receipt.status, ExecutionStatus.COMPLETED)
            self.assertTrue(receipt.simulated)
            self.assertEqual(receipt.data['count'], len(rows))
            self.assertEqual(actor.call_count, len(rows))
            settings = candidate['inference_settings']
            for invocation, row in zip(actor.call_args_list, [rows[i] for i in order or range(len(rows))], strict=True):
                request, = invocation.args
                self.assertIsInstance(request, GenerationRequest)
                self.assertEqual((request.role, request.model), ('actor', self.context.roles['actor']))
                self.assertEqual((request.system, request.prompt),
                                 (candidate['instruction'] + '\n\n' + row.verifier.answer_format, row.prompt))
                self.assertEqual({key: getattr(request, key) for key in settings}, settings)
                if settings['temperature']:
                    encoded = f'["math","{row.id}"]'.encode('utf-8')
                    self.assertEqual(request.seed, int(sha256(encoded).hexdigest()[:8], 16) % 2**31)
                else:
                    self.assertIsNone(request.seed)
                    self.assertNotIn('seed', request.sampling_options())
            trace = json.loads(self.context.artifacts.read(receipt.artifacts[0]))
            digest = DomainAgent.from_data('config', candidate).sha256
            self.assertEqual(receipt.data['request']['candidate_id'], digest)
            self.assertEqual((trace['candidate'], trace['request']), (candidate, receipt.data['request']))
            self.assertEqual(trace['binding'], lab.binding())
            self.assertEqual(receipt.data['benchmarks'], lab.binding()['benchmarks'])

    def test_configured_concurrency_overlaps_actor_calls_and_keeps_problem_order(self):
        rows = PROBLEMS['dev']
        barrier, lock, active, peak, seen = Barrier(len(rows), timeout=10), Lock(), [0], [0], []

        def generate(request):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            barrier.wait()  # Every problem's call is in flight before any answer returns.
            with lock:
                active[0] -= 1
                seen.append(request)
            answer = dict(rows)[request.prompt]
            return GenerationResponse(rf'\boxed{{{answer}}}', request.model, simulated=True)

        self.context.models = SimpleNamespace(generate=generate, max_concurrent=1)
        self.config['evaluation_concurrency'] = len(rows)
        group = self.mount()
        lab = group.labs['math']
        self.assertEqual(lab.binding()['runtime']['settings']['evaluation_concurrency'], len(rows))
        self.assertNotIn('evaluation_concurrency', InferenceSearchMathLab(
            self.context, {**self.config, 'evaluation_concurrency': 1}).binding()['runtime']['settings'])
        receipt = self.evaluate(group, solver(temperature=0.7))
        self.assertEqual(receipt.status, ExecutionStatus.COMPLETED, receipt.error)
        self.assertEqual((peak[0], len(seen), receipt.data['scores']), (len(rows), len(rows), [1] * len(rows)))
        trace = json.loads(self.context.artifacts.read(receipt.artifacts[0]))
        self.assertEqual([row['question'] for row in trace['records']], [prompt for prompt, _ in rows])
        for request in seen:
            problem = next(row for row in lab.datasets['dev'] if row.prompt == request.prompt)
            encoded = f'["math","{problem.id}"]'.encode('utf-8')
            self.assertEqual(request.seed, int(sha256(encoded).hexdigest()[:8], 16) % 2**31)

    def test_only_final_visible_content_reaches_the_verifier(self):
        actor = RemoteModelBackend(BackendBinding('mock', 'chat_completions', 'http://127.0.0.1:1/v1', json_mode=False))
        self.context.models = actor
        group = self.mount()
        message = {'content': r'\boxed{4}', 'reasoning_content': r'\boxed{7}'}
        reply = {'model': 'fixture', 'choices': [{'message': message, 'finish_reason': 'stop'}]}
        with patch.object(actor, '_post', return_value=reply):
            receipt = self.evaluate(group, solver(enable_thinking=True), indices=[0])
        self.assertEqual(receipt.data['quality_metrics']['correct'], 0)
        trace = json.loads(self.context.artifacts.read(receipt.artifacts[0]))
        record, = trace['records']
        self.assertEqual((record['completion'], record['predicted'], record['expected']), (r'\boxed{4}', '4', '7'))

    def test_same_instruction_selects_exact_settings_through_sealed_restore(self):
        group = self.mount()
        with self.assertRaisesRegex(ValueError, 'measured selection'):
            group.finish_step()
        first, second = solver(temperature=0.8, enable_thinking=True), solver()
        left = self.evaluate(group, first, baseline=True)
        right = self.evaluate(group, second)
        self.assertNotEqual(left.data['request']['candidate_id'], right.data['request']['candidate_id'])
        selected = self.select(group, left.data['request']['candidate_id'])
        self.assertEqual(selected.data['candidate_id'], left.data['request']['candidate_id'])
        early = group.execute(OperationCall('math.evaluate', {**left.data['request'], 'split': 'test'}))
        self.assertEqual(early.status, ExecutionStatus.FAILED)
        self.assertIn('only to the host', early.error)
        restored = self.mount()
        LabGroupState(restored).restore(LabGroupState(group).capture())
        with patch.object(self.context.models, 'generate', wraps=self.context.models.generate) as actor:
            final = restored.finish_step()
        arguments = final['operation']['arguments']
        self.assertEqual((arguments['candidate_id'], arguments['split']), (left.data['request']['candidate_id'], 'test'))
        self.assertEqual(final['receipt']['status'], ExecutionStatus.COMPLETED)
        self.assertEqual(final['receipt']['data']['count'], len(PROBLEMS['test']))
        self.assertEqual(actor.call_count, len(PROBLEMS['test']))
        for invocation in actor.call_args_list:
            self.assertEqual({key: getattr(invocation.args[0], key) for key in first['inference_settings']},
                             first['inference_settings'])
        self.assertIsNone(restored.finish_step())
        self.assertNotIn('records', final['receipt']['data'])
        self.assertEqual(final['receipt']['artifacts'][0]['kind'], 'sealed-evaluation')

    def test_equivalent_settings_register_one_canonical_candidate(self):
        group = self.mount()
        canonical = solver(temperature=0.0, top_p=1.0)
        loose = {'instruction': canonical['instruction'],
                 'inference_settings': {**canonical['inference_settings'], 'temperature': 0, 'top_p': 1}}
        keys = {self.register(group, candidate).data['candidate_id'] for candidate in (canonical, loose)}
        self.assertEqual(keys, {DomainAgent.from_data('config', canonical).sha256})
        stored = group.labs['math'].state()['search']['candidates'][keys.pop()]
        self.assertEqual(json.dumps(stored), json.dumps(canonical))

    def test_restore_rejects_a_candidate_that_differs_from_its_identity(self):
        group = self.mount()
        lab = group.labs['math']
        left, right = solver(), solver(enable_thinking=True)
        keys = [self.register(group, candidate).data['candidate_id'] for candidate in (left, right)]
        self.evaluate(group, left, baseline=True)
        self.select(group, keys[0])
        saved = lab.state()
        for change in ({'instruction': 'Other solver.'}, {'inference_settings': right['inference_settings']},
                       {'inference_settings': {**left['inference_settings'], 'enable_thinking': 0}}):
            invalid = deepcopy(saved)
            invalid['search']['candidates'][keys[0]].update(change)
            with self.assertRaises(ValueError):
                lab.restore(invalid)
            self.assertEqual(lab.state(), saved)
        with self.assertRaisesRegex(ValueError, 'binding'):
            DRSIMathLab(self.context, self.config).restore(saved)
        saved['search']['candidates'][keys[0]]['inference_settings']['enable_thinking'] = True
        self.assertEqual(lab.final_evaluations()[0].arguments['candidate_id'], keys[0])

    def test_invalid_settings_rejected_before_actor(self):
        lab = self.mount().labs['math']
        candidate = solver()
        base = candidate['inference_settings']
        invalid = [None, [], {key: value for key, value in base.items() if key != 'top_p'}]
        for key, values in (('temperature', [True, -0.1, 2.1, float('nan')]), ('top_p', [0, 1.1, '1']),
                            ('max_output_tokens', [0, True, 64.5, 129]), ('enable_thinking', [1, 'false']),
                            ('seed', [10])):
            invalid.extend({**base, key: v} for v in values)
        with patch.object(self.context.models, 'generate') as actor:
            for settings in invalid:
                with self.subTest(settings=settings), self.assertRaises(LabToolError):
                    lab.execute(OperationCall('register', {'candidate': {**candidate, 'inference_settings': settings}}))
            for extra in ({'seed': 1}, {'domain_agent_sha256': 'claim'}):
                with self.subTest(extra=extra), self.assertRaises(LabToolError):
                    lab.execute(OperationCall('register', {'candidate': {**candidate, **extra}}))
            actor.assert_not_called()
        self.assertEqual(lab.state()['search']['candidates'], {})

    def test_mixed_problem_budgets_checked_before_any_actor_call(self):
        document = json.loads(self.manifest.read_text())
        dev, test = document['splits'].values()
        document['splits'] = {'dev': [{**dev, 'benchmark': 'a', 'max_output_tokens': 128},
                                     {**test, 'benchmark': 'b', 'max_output_tokens': 32}]}
        self.manifest.write_text(json.dumps(document))
        self.config.update(split_roles={'dev': 'dev'}, primary_metric={'aggregate': 'pooled-accuracy'})
        group = self.mount()
        with patch.object(self.context.models, 'generate', wraps=self.context.models.generate) as actor:
            rejected = self.evaluate(group, solver(max_output_tokens=64))
            self.assertEqual(rejected.status, ExecutionStatus.FAILED)
            self.assertIn('problem limit', rejected.error)
            actor.assert_not_called()
            scored = self.evaluate(group, solver(max_output_tokens=32))
            self.assertEqual(scored.status, ExecutionStatus.COMPLETED)
            self.assertEqual(actor.call_count, scored.data['count'])
            self.assertTrue(all(call.args[0].max_output_tokens == 32 for call in actor.call_args_list))
        self.assertIsNone(group.finish_step())


if __name__ == '__main__':
    unittest.main()
