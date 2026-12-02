"""Exercise solver decoding through the native Lab using the existing DRSI math fixture."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsicomposer.algorithms.drsi.inference_lab import InferenceSearchMathLab
from rsicomposer.algorithms.drsi.search_lab import PromptSearchMathLab
from rsicomposer.api import BackendBinding, DomainAgent, ExecutionStatus, GenerationRequest, LabToolError, ModelRef, OperationCall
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
    def evaluate(group, candidate, split='dev', **kwargs):
        return group.execute(OperationCall('math.evaluate', {'split': split, **candidate, **kwargs}))

    @staticmethod
    def select(group, call_id, **kwargs):
        return group.execute(OperationCall('math.select', {'evaluation_call_id': call_id, **kwargs}))

    def test_protocol_and_one_typed_request_per_problem(self):
        group = self.mount()
        lab = group.labs['math']
        self.assertEqual(group.candidate_identity_fields(), {'math.evaluate': ('instruction', 'inference_settings')})
        protocol = lab.binding()['runtime']
        self.assertEqual(protocol, lab.benchmarks['math'].protocol['runtime'])
        self.assertEqual((protocol['name'], protocol['version'], protocol['model_access']),
                         ('drsi-instruction-inference', '1', 'lab-mediated'))
        self.assertEqual(protocol['accepts']['kind'], 'config')
        self.assertEqual(set(protocol['accepts']['fields']), {'instruction', 'inference_settings'})
        schema = lab.evaluate_schema()['properties']['inference_settings']
        self.assertEqual(protocol['settings']['inference_settings'], schema)
        self.assertEqual(schema['properties']['max_output_tokens']['maximum'], 128)
        self.assertIn('SHA256', protocol['settings']['seed_policy'])
        legacy = PromptSearchMathLab(self.context, self.config)
        self.assertNotIn('inference_settings', legacy.evaluate_schema()['properties'])
        self.assertNotEqual(legacy.binding()['benchmarks'], lab.binding()['benchmarks'])
        rows = lab.datasets['dev']
        candidates = (solver(temperature=0.7, top_p=0.8, enable_thinking=True),
                      solver('Work backwards.', temperature=2.0, top_p=0.4, max_output_tokens=32),
                      solver(top_p=0.9, max_output_tokens=1))
        for index, candidate in enumerate(candidates):
            order = list(reversed(rows)) if index == 1 else rows
            with patch.object(self.context.models, 'generate', wraps=self.context.models.generate) as actor:
                receipt = self.evaluate(group, candidate, task_ids=[p.id for p in order])
            self.assertEqual(receipt.status, ExecutionStatus.COMPLETED)
            self.assertTrue(receipt.simulated)
            self.assertEqual(receipt.data['count'], len(order))
            self.assertEqual(actor.call_count, len(order))
            settings = candidate['inference_settings']
            for invocation, row in zip(actor.call_args_list, order, strict=True):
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
            for data in (receipt.data, trace):
                self.assertEqual(data['evaluation_call_id'], receipt.call_id)
                self.assertEqual(data['domain_agent_sha256'], digest)
                self.assertEqual({key: data[key] for key in candidate}, candidate)
            self.assertEqual(trace['binding'], lab.binding())
            self.assertEqual(receipt.data['benchmarks'], lab.binding()['benchmarks'])

    def test_only_final_visible_content_reaches_the_verifier(self):
        actor = RemoteModelBackend(BackendBinding('mock', 'chat_completions', 'http://127.0.0.1:1/v1', json_mode=False))
        self.context.models = actor
        group = self.mount()
        message = {'content': r'\boxed{4}', 'reasoning_content': r'\boxed{7}'}
        reply = {'model': 'fixture', 'choices': [{'message': message, 'finish_reason': 'stop'}]}
        with patch.object(actor, '_post', return_value=reply):
            receipt = self.evaluate(group, solver(enable_thinking=True), task_ids=['dev-0'])
        self.assertEqual(receipt.data['quality_metrics']['correct'], 0)
        trace = json.loads(self.context.artifacts.read(receipt.artifacts[0]))
        record, = trace['records']
        self.assertEqual((record['completion'], record['predicted'], record['expected']), (r'\boxed{4}', '4', '7'))

    def test_same_instruction_selects_exact_settings_through_sealed_restore(self):
        group = self.mount()
        with self.assertRaisesRegex(ValueError, 'selected'):
            group.finish_step()
        first, second = solver(temperature=0.8, enable_thinking=True), solver()
        left = self.evaluate(group, first)
        right = self.evaluate(group, second)
        self.assertNotEqual(left.data['domain_agent_sha256'], right.data['domain_agent_sha256'])
        selected = self.select(group, left.call_id)
        self.assertEqual(selected.data, {'evaluation_call_id': left.call_id, **first,
                                        'domain_agent_sha256': left.data['domain_agent_sha256']})
        early = self.evaluate(group, first, split='test')
        self.assertEqual(early.status, ExecutionStatus.FAILED)
        self.assertIn('only to the host', early.error)
        restored = self.mount()
        LabGroupState(restored).restore(LabGroupState(group).capture())
        with patch.object(self.context.models, 'generate', wraps=self.context.models.generate) as actor:
            with self.assertRaisesRegex(LabToolError, 'selected solver'):
                restored.labs['math'].evaluate('direct', {'split': 'test', **second})
            actor.assert_not_called()
            final = restored.finish_step()
        self.assertEqual(final['operation']['arguments'], {'split': 'test', **first})
        self.assertEqual(final['receipt']['status'], ExecutionStatus.COMPLETED)
        self.assertEqual(final['receipt']['data']['count'], len(PROBLEMS['test']))
        self.assertEqual(actor.call_count, len(PROBLEMS['test']))
        for invocation in actor.call_args_list:
            self.assertEqual({key: getattr(invocation.args[0], key) for key in first['inference_settings']},
                             first['inference_settings'])
        self.assertIsNone(restored.finish_step())
        self.assertNotIn('records', final['receipt']['data'])
        self.assertEqual(final['receipt']['artifacts'][0]['kind'], 'sealed-evaluation')

    def test_partial_failed_and_injected_selections_cannot_replace_measured_pair(self):
        group = self.mount()
        candidate = solver()
        measured = self.evaluate(group, candidate)
        self.assertEqual(self.select(group, measured.call_id).status, ExecutionStatus.COMPLETED)
        partial = self.evaluate(group, solver(enable_thinking=True), task_ids=['dev-1'])
        self.assertNotIn('evaluation_call_id', partial.data)
        failed = self.evaluate(group, solver(enable_thinking=True), task_ids=['missing'])
        self.assertEqual(failed.status, ExecutionStatus.FAILED)
        for call_id, injected in ((partial.call_id, {}), (failed.call_id, {}), ('unknown', {}),
                                  (measured.call_id, candidate), (measured.call_id, {'inference_settings': {}})):
            self.assertEqual(self.select(group, call_id, **injected).status, ExecutionStatus.FAILED)
        lab = group.labs['math']
        with self.assertRaisesRegex(ValueError, 'owns this call_id'):
            lab.evaluate(measured.call_id, {'split': 'dev', **solver(enable_thinking=True)})
        final, = lab.final_evaluations()
        self.assertEqual(final.arguments, {'split': 'test', **candidate})

    def test_restore_validates_trace_call_and_both_candidate_fields_atomically(self):
        lab = self.mount().labs['math']
        left, right = solver(), solver(enable_thinking=True)
        lab.evaluate('left', {'split': 'dev', **left})
        lab.evaluate('right', {'split': 'dev', **right})
        lab.execute(OperationCall('select', {'evaluation_call_id': 'left'}))
        saved = lab.state()
        for change in ({'instruction': 'Other solver.'}, {'inference_settings': right['inference_settings']},
                       {'inference_settings': {**left['inference_settings'], 'enable_thinking': 0}},
                       {'trace': saved['evaluations']['right']['trace']}):
            invalid = deepcopy(saved)
            invalid['evaluations']['left'].update(change)
            with self.assertRaises(ValueError):
                lab.restore(invalid)
            self.assertEqual(lab.state(), saved)
        with self.assertRaisesRegex(ValueError, 'binding'):
            PromptSearchMathLab(self.context, self.config).restore(saved)
        saved['evaluations']['left']['inference_settings']['enable_thinking'] = True
        self.assertEqual(lab.final_evaluations()[0].arguments, {'split': 'test', **left})

    def test_settings_and_proof_fields_rejected_before_actor(self):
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
                    lab.execute(OperationCall('evaluate', {'split': 'dev', **candidate, 'inference_settings': settings}))
            for extra in ({'seed': 1}, {'domain_agent_sha256': 'claim'}, {'evaluation_call_id': 'claim'}):
                with self.subTest(extra=extra), self.assertRaises(LabToolError):
                    lab.evaluate('direct', {'split': 'dev', **candidate, **extra})
            actor.assert_not_called()
        self.assertEqual(lab.state()['evaluations'], {})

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
