"""Installed feedback targets, from receipt to attributable (never executable) proposals."""
import json
import unittest
from concurrent.futures import Future
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from rsicomposer.api import (ActionPermissions, Application, ApplicationConfig, BackendBinding, ControllerDefinition,
    Decision, MemoryAssembly, MethodDefinition, ModelRef, OperationCall, OperationResult, OperationSpec, ResearchAssembly)
from rsicomposer.harnesses.decision.attempts import AttemptContract
from rsicomposer.harnesses.decision.feedback import (
    CallbackContextMemory, CallbackFeedbackProcessor, FeedbackEvidence, FeedbackLearning, FeedbackLearningService,
    FeedbackPipeline, HARNESS_CHANGE, ModelImprovementProposer, POLICY_TRAINING, ProposalTarget, SerializedLearningBackend,
)
from rsicomposer.harnesses.decision.learning_harness import feedback_read_capability
from rsicomposer.host.ledger import DecisionResearchMetadata, admit_decision_metadata
from rsicomposer.loops.contracts.feedback_modules import FeedbackAdmission
from rsicomposer.loops.contracts.model_service import GenerationResponse
from rsicomposer.loops.contracts.profiles import DEV, SEALED, MetricSpec
from rsicomposer.method_state import FeedbackJournalState


RETRIEVAL = ProposalTarget('retrieval_change', 'retrieval', ('index',))
MODEL = ModelRef('mock', 'fixture', 'v1')


def proposal(event, **changes):
    return {'proposals': [{'kind': 'retrieval_change', 'subject': 'index', 'content': 'Compare two indexes.',
            'validation_plan': 'Compare recall on the same frozen queries.', 'applicability': 'Same corpus.',
            'source_refs': [event.source_refs[0]], **changes}]}


def suggest(event, model):
    return proposal(event)


class Inline:
    def submit(self, function, *args):
        future = Future()
        future.set_result(function(*args))
        return future


class DeclaredProposalsTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def service(self, proposer=None, *, path=None, backend=None, memory_processor=None, **options):
        processor = FeedbackPipeline(proposer=proposer, memory_processor=memory_processor)
        learning = FeedbackLearning(backend, processor=processor, path=path, executor=Inline(),
            context_memory=CallbackContextMemory(lambda _: ''), trajectory_archive=None, **options)
        service = FeedbackLearningService(learning, SimpleNamespace(model=lambda: MODEL))
        self.addCleanup(service.close)
        return service

    def callback(self, process=suggest, *, targets=(RETRIEVAL,), **options):
        return CallbackFeedbackProcessor(process, proposal_targets=targets, **options)

    def capture(self, service, task='task', **options):
        job = service.observe_output({'matches': 3}, task_id=task, status='completed', **options)
        service.refresh()
        return job

    def test_custom_target_is_published_queryable_and_attributable(self):
        proposer = self.callback()
        research = ResearchAssembly(proposer=proposer)
        self.assertEqual(research.configuration()['proposal_targets'], [RETRIEVAL.configuration()])
        path = self.root / 'journal.json'
        service = self.service(proposer, path=path)
        job = self.capture(service)
        row, = service.proposals(target='retrieval')
        ident = row['proposal_id']
        self.assertEqual((row['job_id'], row['subject'], row['authority'], row['applied']),
                         (job, 'index', 'unverified_interpretation', False))
        read = feedback_read_capability(service.learning)
        self.assertTrue(read.definition.spec.read_only)
        self.assertEqual(read.definition.spec.input_schema['properties']['target']['enum'], ['retrieval'])
        args = {'view': 'proposals', 'target': 'retrieval', 'limit': 16}
        self.assertEqual(json.loads(read.handler(read.definition.validate(args).arguments).data['text'])[0]['proposal_id'], ident)
        with self.assertRaises(ValueError):
            read.definition.validate({**args, 'target': 'not_installed'})
        admitted = admit_decision_metadata(Decision.invoke(OperationCall('demo.compare', {})),
            DecisionResearchMetadata(feedback_proposal_ids=(ident,)), {}, attempt_contract=AttemptContract(),
            proposal_resolver=service.resolve_proposals)
        record, = admitted['feedback_proposals']
        self.assertEqual((record['kind'], record['target'], record['subject']), ('retrieval_change', 'retrieval', 'index'))
        self.assertNotIn('operations', admitted)
        with self.assertRaisesRegex(ValueError, 'Unknown improvement'):
            service.resolve_proposals([ident + ':bad'])
        service.close()
        reopened = self.service(proposer, path=path)
        self.assertEqual(reopened.resolve_proposals([ident]), (record,))
        with self.assertRaisesRegex(ValueError, 'changed limits'):
            self.service(self.callback(targets=(ProposalTarget('retrieval_change', 'other', ('index',)),)), path=path)

    def test_wrong_kind_subject_sources_or_plan_never_publish(self):
        for changes, reason in (({'kind': 'other'}, 'kind'), ({'subject': 'meta_agent'}, 'subject'),
                ({'subject': None}, 'subject'), ({'source_refs': ['unseen']}, 'evidence'),
                ({'validation_plan': ' '}, 'validation_plan'), ({'proposal_targets': []}, 'fields')):
            with self.subTest(changes=changes):
                service = self.service(self.callback(lambda e, m: proposal(e, **changes)))
                job = self.capture(service)
                self.assertEqual(service.learning.read(job)['status'], 'failed')
                self.assertIn(reason, service.learning.read(job)['error'])
                self.assertEqual(service.proposals(), [])
                with self.assertRaisesRegex(ValueError, 'Unknown improvement'):
                    service.resolve_proposals([job + ':0'])

    def test_controller_sees_target_and_can_cite_it_but_not_execute_it(self):
        windows, effects = [], []
        class Policy:
            linked = ()
            def decide(self, window):
                windows.append(window)
                if len(windows) == 1:
                    return Decision.invoke(OperationCall('search.measure', {}))
                nav = json.loads(window.context)['research_agenda']['feedback_learning']['proposals']
                self.linked = (nav['recent'][0]['proposal_id'],)
                if len(windows) == 2:
                    return Decision.invoke(OperationCall('feedback_learning_read', {'view': 'proposals', 'target': 'retrieval', 'limit': 16}))
                return Decision('finish')

            def decision_metadata(self, ident):
                return DecisionResearchMetadata(feedback_proposal_ids=self.linked)

        class Lab:
            def describe(self):
                return (OperationSpec('measure', 'Measure.', {'type': 'object'}),
                        OperationSpec('replace_index', 'Actually change the index.', {'type': 'object'}))
            def execute(self, call):
                effects.append(call.name)
                return OperationResult('Measured', (), False)

        research = ResearchAssembly(proposer=self.callback(), trajectory_archive=None)
        method = MethodDefinition.from_factories(controller=ControllerDefinition(lambda *_: Policy(),
            memory=lambda _: MemoryAssembly(research, options={'executor': Inline()})),
            labs={'search': lambda *_: Lab()}, version='1')
        cfg = ApplicationConfig('Review the index', self.root/'app', {'mock': BackendBinding('mock', 'mock')},
                                {'decision_maker': MODEL})
        with Application(cfg, modules=method.factory({'controller': {}, 'labs': {'search': {}}}),
                         action_permissions=ActionPermissions(['search.measure', 'feedback_learning_read'])) as app:
            result = app.run(wait_for_jobs=True)
            self.assertEqual(result.status, 'finished')
            nav = json.loads(windows[1].context)['research_agenda']['feedback_learning']['proposals']
            self.assertEqual((nav['recent'][0]['target'], nav['recent'][0]['subject']), ('retrieval', 'index'))
            schema = next(c['input_schema'] for c in windows[1].capabilities if c['name'] == 'feedback_learning_read')
            self.assertEqual(schema['properties']['target']['enum'], ['retrieval'])
            record = next(r for r in app.assembly.host_execution.state.decision_records.values()
                          if r.get('feedback_proposals'))['feedback_proposals'][0]
            self.assertEqual(record['kind'], RETRIEVAL.kind)
            self.assertEqual(json.loads(windows[2].feedbacks[0].data['text'])[0]['proposal_id'], record['proposal_id'])
            with self.assertRaises(PermissionError):
                app.runner.decision_making.action_space.validate(OperationCall('search.replace_index', {}))
        self.assertEqual(effects, ['measure'])

    def test_stock_rules_cannot_be_widened_and_memory_output_is_opaque(self):
        for rule in (ProposalTarget('policy_training', 'weights', ('lab',)),
                     ProposalTarget('harness_change', 'weights', ('lab',)),
                     ProposalTarget('training_data', 'weights', ('lab',))):
            with self.subTest(rule=rule), self.assertRaises(ValueError):
                ResearchAssembly(proposer=self.callback(targets=(rule,)))
        with self.assertRaisesRegex(ValueError, 'proposal_targets'):
            ResearchAssembly(proposer=suggest)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            ResearchAssembly(proposer=self.callback(targets=(RETRIEVAL, RETRIEVAL)))
        service = self.service(self.callback(lambda e, m: proposal(e, kind='policy_training', subject='lab'),
                                              targets=(HARNESS_CHANGE, POLICY_TRAINING)))
        job = self.capture(service)
        self.assertIn('subject', service.learning.read(job)['error'])
        memory = self.service(memory_processor=self.callback())
        self.capture(memory)
        self.assertEqual(memory.proposals(), [])
        self.assertIn('proposals', memory.outputs(product='context_memory')[0]['output'])

    def test_disk_and_snapshot_reject_tampered_published_rows(self):
        path = self.root / 'journal.json'
        proposer = self.callback()
        service = self.service(proposer, path=path)
        job = self.capture(service)
        service.close()
        journal = FeedbackJournalState(service).capture()['journal']
        self.assertTrue(journal['jobs'][job]['published'])
        for changes, reason in (({'kind': 'undeclared'}, 'kind'), ({'subject': 'other'}, 'subject'),
                                ({'source_refs': ['forged']}, 'evidence'), ({'content': 'Edited after generation.'}, 'output')):
            with self.subTest(changes=changes):
                bad = deepcopy(journal)
                bad['jobs'][job]['proposals'][0].update(changes)
                path.write_text(json.dumps(bad))
                with self.assertRaisesRegex(ValueError, reason):
                    self.service(proposer, path=path)
                fresh = self.service(proposer)
                with self.assertRaisesRegex(ValueError, reason):
                    FeedbackJournalState(fresh).restore({'journal': bad})
                self.assertEqual(fresh.proposals(), [])

    def test_recovered_product_is_rechecked_without_repeating_processing(self):
        path = self.root / 'journal.json'
        calls = []
        def run(event, model):
            calls.append(event.event_id)
            return proposal(event)
        saved = {}
        def recover(event):
            return proposal(event, **saved)
        proposer = self.callback(run, recover=recover)
        service = self.service(proposer, path=path)
        job = self.capture(service)
        service.close()
        journal = json.loads(path.read_text())
        journal['jobs'][job].update(status='running', published=False, proposals=[])
        journal['jobs'][job].pop('publication_delivery')
        for changes, expected in (({}, 'completed'), ({'subject': 'other'}, 'failed')):
            saved.update(changes)
            path.write_text(json.dumps(journal))
            recovered = self.service(proposer, path=path)
            recovered.refresh()
            self.assertEqual(recovered.learning.read(job)['status'], expected)
            self.assertEqual(len(recovered.proposals()), int(expected == 'completed'))
            recovered.close()
        self.assertEqual(calls, [job])

    def test_candidate_claims_still_bind_to_measured_candidate(self):
        @dataclass
        class Evaluation:
            candidate_id: str = 'A'
            directive_id: str = 'measure'
            protocol_ref: str = 'frozen'
            status: str = 'completed'
            simulated: bool = False
            quality_metrics: dict = None

        def misattribute(e, m):
            ref = e.candidate_evidence['evaluations'][0]['source_ref']
            return proposal(e, source_refs=[ref], evaluation_claims=[{'candidate_id': 'B',
                'evaluation_ref': ref, 'protocol_ref': 'frozen', 'metrics': {'recall': .5}, 'simulated': False}])

        service = self.service(self.callback(misattribute))
        job = self.capture(service, evidence=FeedbackEvidence(evaluations=(Evaluation(quality_metrics={'recall': .5}),)))
        self.assertIn('claim candidate', service.learning.read(job)['error'])
        self.assertEqual(service.proposals(), [])

    def test_native_feedback_cites_only_host_confirmed_open_measurements(self):
        seen, executed = {}, []
        cases = iter(('ordinary', 'unscored', 'evaluate'))

        class Policy:
            def decide(self, window):
                mode = next(cases, None)
                return (Decision.invoke(OperationCall('work.' + mode, {'target': 'A', 'split': 'dev'}, call_id=mode))
                        if mode else Decision('finish'))

        class Scores:
            def describe(self):
                return tuple(OperationSpec(name, 'Fixture', {'type': 'object'})
                             for name in ('ordinary', 'unscored', 'evaluate'))
            def evaluation_operations(self): return ('evaluate', 'unscored')
            def candidate_identity_fields(self): return {k: ('target',) for k in self.evaluation_operations()}
            def primary_metric(self): return MetricSpec('accuracy', 'maximize', 'frozen/v1')
            def split_roles(self): return {'dev': DEV, 'test': SEALED}
            def final_evaluations(self):
                return (OperationCall('evaluate', {'target': 'A', 'split': 'test'}, call_id='final'),)
            def execute(self, call):
                executed.append(call.call_id)
                data = {'quality_metrics': {'accuracy': .75}}
                if call.name == 'ordinary':
                    data.update(measured_evaluation=True, candidate_id='A', protocol_ref='frozen/v1', input_refs=['split:dev'])
                if call.name == 'unscored': data['scored'] = False
                return OperationResult('Fixture', (), True, data=data)

        def propose(event, model):
            ident = event.request['call_id']
            seen[ident] = event.candidate_evidence
            if event.candidate_evidence is None:
                return {'proposals': []}
            source, = event.candidate_evidence['evaluations']
            ref = source['source_ref']
            return proposal(event, source_refs=[ref], evaluation_claims=[{'candidate_id': 'A',
                'evaluation_ref': ref, 'protocol_ref': 'frozen/v1', 'metrics': {'accuracy': .75}, 'simulated': True}])

        research = ResearchAssembly(proposer=self.callback(propose), trajectory_archive=None)
        modules = MethodDefinition.from_factories(controller=ControllerDefinition(lambda *_: Policy(),
            memory=lambda _: MemoryAssembly(research, options={'executor': Inline()})),
            labs={'work': lambda *_: Scores()}, version='1').factory({})
        cfg = ApplicationConfig('Check evidence', self.root / 'measurements', {'mock': BackendBinding('mock', 'mock')},
                                {'decision_maker': MODEL})
        with Application(cfg, modules=modules) as app:
            host = app.assembly.host_execution
            later = []
            host.add_receipt_listener(lambda receipt: receipt.result['data'].clear(), owner=host.harness)
            host.add_receipt_listener(later.append, owner=host.harness)
            self.assertEqual(app.run(wait_for_jobs=True).status, 'finished')
            service = app.assembly.controller_host.active.endpoint.integration
            service.refresh()
            published, = service.proposals()
            self.assertEqual(published['proposal']['evaluation_claims'][0]['metrics'], {'accuracy': .75})
            self.assertEqual(later[-1].result['data']['quality_metrics'], {'accuracy': .75})
            from rsicomposer.harnesses.decision.feedback.evidence import admitted_candidate_evidence
            saved = deepcopy(service.learning.state['jobs'][published['job_id']])
            saved['input']['candidate_evidence']['evaluations'][0]['simulated'] = 1
            with self.assertRaisesRegex(ValueError, 'changed candidate evidence'):
                admitted_candidate_evidence(saved)
        self.assertEqual(executed, ['ordinary', 'unscored', 'evaluate', 'final'])
        self.assertEqual(set(seen), {'ordinary', 'unscored', 'evaluate'})
        self.assertIsNone(seen['ordinary'])
        self.assertIsNone(seen['unscored'])
        evidence = seen['evaluate']
        self.assertEqual(evidence['current_candidate_ids'], ['A'])
        item, = evidence['evaluations']
        self.assertEqual((item['call_id'], item['protocol_ref'], item['input_refs']), ('evaluate', 'frozen/v1', ['split:dev']))

    def test_model_schema_budget_and_admission_follow_installed_product(self):
        requests = []
        class Backend:
            supports_response_schema = True
            def generate(self, request):
                requests.append(request)
                event = SimpleNamespace(source_refs=json.loads(request.prompt)['source_refs'])
                return GenerationResponse(json.dumps(proposal(event)), request.model, True)

        proposer = ModelImprovementProposer(self.root / 'model-results', proposal_targets=(RETRIEVAL,))
        backend = SerializedLearningBackend(Backend())
        service = self.service(proposer, backend=backend, max_calls=1)
        job = self.capture(service)
        self.assertEqual(service.proposals()[0]['job_id'], job)
        branch, = requests[0].response_schema['properties']['proposals']['items']['oneOf']
        self.assertEqual(branch['properties']['subject']['enum'], ['index'])
        self.assertEqual(branch['properties']['kind']['const'], RETRIEVAL.kind)
        self.assertTrue({'subject', 'validation_plan', 'source_refs'} <= set(branch['required']))
        self.assertIn(RETRIEVAL.kind, requests[0].system)
        second = self.capture(service, 'second')
        self.assertEqual(service.learning.read(second)['status'], 'budget_exhausted')
        blocked = self.service(proposer, backend=backend, admission=SimpleNamespace(
            admit=lambda *_: FeedbackAdmission(organize=False, reason='archival only')))
        third = self.capture(blocked, 'third')
        self.assertEqual(blocked.learning.read(third)['status'], 'archived')
        self.assertEqual((len(requests), blocked.proposals()), (1, []))
