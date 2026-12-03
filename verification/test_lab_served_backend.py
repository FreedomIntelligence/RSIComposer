"""Keyless regressions for a `lab` backend: a Lab serves a declared Host backend from its own engine."""
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from rsicomposer.api import (
    AccountedModelBackend, Application, ApplicationConfig, BackendBinding, Candidate, ControllerDefinition,
    ExecutionStatus, GenerationRequest, GenerationResponse, LocalSnapshotCapture, MethodDefinition,
    ModelActivationPending, ModelTransportError, NullHarness, TrainingResult, build_serving_backend, restore_snapshot,
)
from rsicomposer.runtime.models.delegation import prepare_nested_models
from rsicomposer.runtime.models.model_session import HostModelSession
from verification import test_model_admission as admission
from verification.test_model_admission import BASE, KEY


SRC = Path(__file__).resolve().parents[1] / 'src'
ENGINE = BackendBinding(BASE.backend_id, 'lab')
ENDPOINT = 'http://127.0.0.1:9/v1'  # Never contacted: backends bind without opening a connection.
ADMIT = {'lab': 'work', 'model': 'adapter-1', 'role': 'actor'}


class Engine:
    """Fixture weights held by a Lab: the base revision answers at once, an adapter only once activated."""
    def __init__(self, lab):
        self.lab, self.loaded, self.ready = lab, {BASE.revision}, True
        self.served, self.activations = [], []

    def generate(self, request):
        revision = request.model.revision
        if revision not in self.loaded:
            raise ModelTransportError(f'fixture engine has not loaded revision {revision!r}')
        self.served.append(revision)
        return GenerationResponse(f'{revision}: {request.prompt}', request.model, simulated=False)

    def activate(self, result, *, idempotency_key):
        self.activations.append((result.model, idempotency_key))
        if not self.ready:
            raise ModelActivationPending('fixture adapter still loading')
        # Fails unless the Lab already holds this model, which on restore means its state came back first.
        self.lab.export_model(result.model.revision)
        self.loaded.add(result.model.revision)
        return result.model

    def deactivate(self, result, *, idempotency_key):
        self.activations.append(('released', result.model, idempotency_key))
        self.loaded.discard(result.model.revision)


class EngineWithoutActivation(Engine):
    activate = None


class EngineWithoutRelease(Engine):
    deactivate = None


class ServingLab(admission.TrainingLab):
    """The admission fixture Lab with real (not simulated) results, serving the backend its models name."""
    def __init__(self, context, engine=Engine, *, backend=BASE.backend_id):
        super().__init__(simulated=False)
        self.engine = engine(self)
        context.serve_backend(backend, self.engine)


class LabServedBackendTests(unittest.TestCase):
    def modules(self, root, labs=None, *, session=False, activator=None):
        """The admission Controller over Labs that are built from their own LabContext."""
        self.labs, self.policies = {}, []

        def lab(alias, build):
            def factory(context, options):
                self.labs[alias] = build(context)
                return self.labs[alias]
            return factory

        def policy(context, options):
            self.policies.append(admission.Controller(context, 'actor'))
            return self.policies[-1]

        definition = ControllerDefinition(policy, harness=lambda context, options: NullHarness())
        modules = MethodDefinition.from_factories(controller=definition, version='1', labs={
            alias: lab(alias, build) for alias, build in (labs or {'work': ServingLab}).items()}).factory({})
        if session:
            account = AccountedModelBackend(build_serving_backend(ENGINE), None, root / 'account', max_calls=8,
                                            max_input_tokens=None, allowed_models=(BASE,))
            self.session = HostModelSession({BASE.backend_id: account}, (BASE,))
            modules = replace(modules, model_session=self.session)
        return replace(modules, controller_activator=activator)

    def application(self, labs=None, *, roles=None, **options):
        root = Path(self.enterContext(TemporaryDirectory()))
        backends = {binding.backend_id: binding for binding in (
            ENGINE, BackendBinding('mock', 'mock'), BackendBinding('remote', 'chat_completions', ENDPOINT))}
        app = self.enterContext(Application(ApplicationConfig('test lab backend', root / 'run', backends, roles or {}),
                                            modules=self.modules(root, labs, **options)))
        return app, app.assembly.controller_host

    def train(self, app):
        app.run(max_decision_steps=1, wait_for_jobs=True)
        return self.labs['work'].trained['adapter-1'].model

    def test_only_a_declared_lab_backend_is_served_and_only_once(self):
        with self.assertRaisesRegex(ValueError, 'backends.engine has kind "lab".*remove endpoint and credential_env'):
            ApplicationConfig('test', Path('unused'), {'engine': replace(ENGINE, endpoint=ENDPOINT)}, {})
        cases = (
            ({'work': lambda context: ServingLab(context, backend='mock')},
             "Lab 'work' cannot serve backend 'mock': it is a MockModelBackend, and only a backend declared with "
             'kind "lab" takes its transport from a Lab'),
            ({'work': lambda context: ServingLab(context, backend='remote')},
             "Lab 'work' cannot serve backend 'remote': it is declared with kind 'chat_completions'"),
            ({'work': lambda context: ServingLab(context, backend='missing')},
             "Lab 'work' cannot serve backend 'missing': this run declares no such backend.*declared backends: "
             'engine, mock, remote'),
            ({'work': ServingLab, 'second': ServingLab},
             r"Lab 'second' cannot serve backend 'engine' \(kind lab\): it is already served by Lab 'work', and a "
             'lab backend is served once per run'),
        )
        for labs, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.application(labs)
        with self.assertRaisesRegex(TypeError, 'its transport must implement generate'):
            self.application({'work': lambda context: context.serve_backend('engine', object())})

        self.application({'work': lambda context: admission.TrainingLab()})
        policy, = self.policies
        with self.assertRaisesRegex(ModelTransportError, "No Lab serves backend 'engine' yet; the Lab that holds the "
                                                         'weights must serve it when it is constructed'):
            policy.context.models.generate(GenerationRequest('actor', BASE, 'hello'))
        # Only a Lab lives for the whole run; a Controller version gets no serving port.
        self.assertFalse(hasattr(policy.context, 'serve_backend'))

    def test_controller_calls_the_admitted_revision_on_the_labs_engine(self):
        app, host = self.application(roles={'actor': BASE})
        (policy,), engine = self.policies, self.labs['work'].engine
        self.assertEqual(policy.context.models.generate(GenerationRequest('actor', BASE, 'hello')).text, 'r1: hello')
        model = self.train(app)
        # Without a model session nothing filters by ref: the Lab's engine refuses weights it has not loaded.
        with self.assertRaisesRegex(ModelTransportError, "has not loaded revision 'adapter-1'"):
            policy.context.models.generate(GenerationRequest('actor', model, 'hello'))
        self.assertEqual(app.run().status, 'finished')
        # No assembly activator was supplied: the backend that serves the model activated it.
        self.assertEqual(engine.activations, [(model, KEY)])
        self.assertEqual((policy.reply.text, policy.reply.model), ('adapter-1: hello', model))
        self.assertEqual(engine.served, ['r1', 'adapter-1'])
        account, = app.assembly._model_access.component('controller')._accounts.values()
        self.assertEqual(account.calls, 3)  # the refused attempt was reserved like any other call
        # A Controller swap activates its trained model through the same helper, under the swap's key.
        self.labs['work'].execute(None)
        swapped = self.labs['work'].trained['adapter-2']
        self.assertEqual(host._activate_model(swapped, 'controller-version:v2'), swapped.model)
        self.assertEqual(engine.activations[1:], [(swapped.model, 'controller-version:v2')])

    def test_model_session_authorizes_the_ref_and_reaches_activation_through_its_account(self):
        app, _ = self.application(session=True)
        (policy,), engine = self.policies, self.labs['work'].engine
        model = self.train(app)
        with self.assertRaisesRegex(PermissionError, 'not registered in this host session'):
            policy.context.models.generate(GenerationRequest('actor', model, 'hello'))
        self.assertEqual(app.run().status, 'finished')
        self.assertEqual(engine.activations, [(model, KEY)])
        self.assertTrue(self.session.is_model_authorized(model))
        self.assertEqual(policy.reply.text, 'adapter-1: hello')
        self.assertEqual((engine.served, self.session.backends[BASE.backend_id].calls), (['adapter-1'], 1))

    def test_backend_activation_in_flight_holds_the_checkpoint_boundary(self):
        app, _ = self.application()
        (policy,), engine = self.policies, self.labs['work'].engine
        engine.ready = False
        model = self.train(app)
        waiting = app.run()
        self.assertEqual((waiting.status, waiting.events[-1]['reason']),
                         ('waiting', 'Model admission activation pending'))
        engine.ready = True
        self.assertEqual(app.run().status, 'finished')
        self.assertEqual((engine.activations, policy.reply.text), ([(model, KEY)] * 2, 'adapter-1: hello'))

    def test_retirement_lets_the_lab_engine_release_what_it_holds(self):
        for engine, session, refusal in ((Engine, False, (ModelTransportError, "has not loaded revision 'adapter-1'")),
                                         (Engine, True, (PermissionError, 'not registered in this host session')),
                                         (EngineWithoutRelease, True, (PermissionError, 'not registered'))):
            with self.subTest(engine=engine.__name__, session=session):
                app, host = self.application({'work': lambda context: ServingLab(context, engine)}, session=session)
                (policy,), lab = self.policies, self.labs['work']
                model = self.train(app)
                self.assertEqual(app.run().status, 'finished')
                self.assertEqual(host.request_retirement({'lab': 'work', 'model': 'adapter-1'}).data['status'],
                                 'pending')
                self.assertEqual(host.advance().reason, 'Model retired: work:adapter-1')
                released = engine is Engine
                self.assertEqual(lab.engine.activations,
                                 [(model, KEY)] + ([('released', model, KEY)] if released else []))
                self.assertEqual('adapter-1' in lab.engine.loaded, not released)
                with self.assertRaisesRegex(*refusal):
                    policy.context.models.generate(GenerationRequest('actor', model, 'again'))
                # The Lab still holds the trained model, so it can be admitted again.
                self.assertEqual(host.request_admission(ADMIT).data['status'], 'pending')
                self.assertEqual(host.advance().reason, 'Model admitted: work:adapter-1')
                self.assertEqual(policy.context.models.generate(GenerationRequest('actor', model, 'again')).text,
                                 'adapter-1: again')

    def test_host_input_limit_uses_the_token_counter_of_the_serving_transport(self):
        class CountingEngine(Engine):
            def count_tokens(self, request):
                return len(request.prompt)

        root, backend = Path(self.enterContext(TemporaryDirectory())), build_serving_backend(ENGINE)
        account = AccountedModelBackend(backend, None, root, max_calls=2, max_input_tokens=5,
                                        provider_token_counter=True)
        backend.serve(CountingEngine(None), served_by="Lab 'work'")
        self.assertFalse(hasattr(backend, 'served'))  # only the declared ports of the transport are visible
        self.assertEqual(account.generate(GenerationRequest('actor', BASE, 'hello')).text, 'r1: hello')
        with self.assertRaisesRegex(ValueError, 'exceeds configured model input limit'):
            account.generate(GenerationRequest('actor', BASE, 'hello again'))
        self.assertEqual(account.calls, 1)

    def test_explicit_assembly_activator_wins_over_the_backend(self):
        activator = admission.Activator()
        app, host = self.application(activator=activator)
        model = self.train(app)
        self.assertEqual(host.request_admission(ADMIT).data['status'], 'pending')
        self.assertEqual(host.advance().reason, 'Model admitted: work:adapter-1')
        self.assertEqual((activator.calls, self.labs['work'].engine.activations), ([(model, KEY)], []))

    def test_real_result_on_a_transport_without_activate_is_rejected(self):
        app, host = self.application({'work': lambda context: ServingLab(context, EngineWithoutActivation)})
        self.train(app)
        rejected = host.request_admission(ADMIT)
        self.assertEqual(rejected.status, ExecutionStatus.FAILED)
        self.assertIn("it is a real training result and this assembly has no model activator for it: backend 'engine' "
                      'does not implement activate(result, *, idempotency_key)', rejected.error)
        self.assertEqual(host.admitted_models, {})

    def test_snapshot_restore_serves_again_before_the_admitted_model_is_reactivated(self):
        app, _ = self.application()
        model = self.train(app)
        self.assertEqual(app.run().status, 'finished')
        capture = LocalSnapshotCapture(app)
        snapshot = capture.store.directory(capture.capture('admitted').snapshot_id)

        target = Path(self.enterContext(TemporaryDirectory()))
        restored = self.enterContext(restore_snapshot(snapshot, target / 'run', modules=self.modules(target)))
        (policy,), engine = self.policies, self.labs['work'].engine
        # The rebuilt Lab served the backend from its constructor and had its state back before this call.
        self.assertEqual(engine.activations, [(model, KEY)])
        self.assertEqual(restored.assembly.controller_host.admitted_models['work', 'adapter-1']['status'], 'admitted')
        self.assertEqual(policy.context.models.generate(GenerationRequest('actor', model, 'again')).text,
                         'adapter-1: again')

    def test_nested_run_gets_no_route_to_lab_held_weights(self):
        app, host = self.application(roles={'actor': BASE, 'decision_maker': BASE})
        context = app.assembly

        def prepare(model, call_id):
            root = context.data_dir.parent / call_id
            child = context.budget.reserve_child(sha256(call_id.encode()).hexdigest()[:32], root, {'seconds': 60})
            return prepare_nested_models(context._model_access, child, call_id, context.host_config,
                                         SimpleNamespace(model=model), None)

        # A ref the run config names is served by the child's own Lab, so the parent delegates nothing.
        delegated, environment, cleanup = prepare(BASE, 'declared')
        self.assertEqual((delegated, environment), ({'backends': {}, 'routes': {}}, {}))
        cleanup()
        # A model trained in this run exists only in this run's Lab, even once a swap has prepared it.
        trained = replace(BASE, revision='adapter-1')
        host.prepared_models[trained] = {'activation_key': 'controller-version:v2', 'result': TrainingResult(
            BASE, trained, Candidate('adapter-1', BASE.revision, {}, ('decision_maker',)))}
        with self.assertRaisesRegex(PermissionError, r"weights@adapter-1 is held by the Lab that serves backend "
                                                     r"'engine' \(kind lab\) in this run. A child run builds its own"):
            prepare(trained, 'trained')


PLUGIN = '''
from dataclasses import asdict, replace
from rsicomposer.api import (
    Candidate, Decision, GenerationRequest, GenerationResponse, LabToolError, ModelRef, ModelTransportError,
    OperationCall, OperationResult, OperationSpec, TrainingResult,
)


class Engine:
    """In-process fixture weights: an adapter is the text it was trained on and answers only once loaded."""
    def __init__(self):
        self.adapters, self.loaded, self.served = {}, {'base': 'untrained'}, []

    def generate(self, request):
        revision = request.model.revision
        if revision not in self.loaded:
            raise ModelTransportError(f'fixture engine has not loaded revision {revision!r}')
        self.served.append(revision)
        return GenerationResponse(f'{self.loaded[revision]}|{request.prompt}', request.model, simulated=False)

    def activate(self, result, *, idempotency_key):
        revision = result.model.revision
        self.loaded[revision] = self.adapters[revision]
        return result.model


class Lab:
    def __init__(self, context):
        self.base, self.engine = context.roles['actor'], Engine()
        context.serve_backend(self.base.backend_id, self.engine)

    def describe(self):
        return (OperationSpec('train', 'Train one fixture adapter', {'type': 'object'}),
                OperationSpec('served', 'List the revisions this engine has answered for', {'type': 'object'}))

    def execute(self, call):
        if call.name == 'served':
            return OperationResult('served', (), False, data={'revisions': list(self.engine.served)})
        revision = f'adapter-{len(self.engine.adapters) + 1}'
        self.engine.adapters[revision] = call.arguments['text']
        return OperationResult('trained', (), False, data={'model': revision})

    def export_model(self, model_id):
        if model_id not in self.engine.adapters:
            raise LabToolError(f'no trained model {model_id!r}')
        return TrainingResult(self.base, replace(self.base, revision=model_id),
                              Candidate(model_id, self.base.revision, {}, ('actor',)))

    # Loaded weights are deliberately not state: after a restart only Host activation loads an adapter again.
    def state(self):
        return {'adapters': dict(self.engine.adapters)}

    def restore(self, state):
        self.engine.adapters = dict(state['adapters'])


class Policy:
    """Train, try the adapter before admission, admit it, then call it through the host model service."""
    def __init__(self, context):
        self.context = context
        self.saved = {'step': 0, 'model': None, 'before_admission': None, 'replies': []}

    def call(self):
        request = GenerationRequest('actor', ModelRef(**self.saved['model']), 'ping')
        return self.context.models.generate(request).text

    def decide(self, window):
        saved = self.saved
        saved['step'] += 1
        if saved['step'] == 1:
            return Decision.invoke(OperationCall('work.train', {'text': 'tuned'}))
        if saved['step'] == 2:
            revision = window.feedbacks[-1].data['model']
            saved['model'] = asdict(replace(self.context.roles['actor'], revision=revision))
            try:
                self.call()
            except ModelTransportError as error:
                saved['before_admission'] = str(error)
            return Decision.invoke(OperationCall('host.admit_model', {'lab': 'work', 'model': revision,
                                                                      'role': 'actor'}))
        if saved['step'] == 3:
            saved['model'] = window.feedbacks[-1].data['model']
        if saved['step'] in (3, 4):
            saved['replies'].append(self.call())
            return Decision.invoke(OperationCall('work.served', {}))
        return Decision('finish', reason='done')

    def report(self):
        return {name: self.saved[name] for name in ('before_admission', 'replies')}

    def state(self):
        return dict(self.saved, replies=list(self.saved['replies']))

    def restore(self, state):
        self.saved = dict(state, replies=list(state['replies']))


def register(registry):
    registry.register_lab('serving_fixture', lambda context, config: Lab(context), version='1')
    registry.register_controller('admitting_fixture', lambda context, config: Policy(context), version='1')
'''
ADAPTER = {'backend_id': 'engine', 'model_id': 'fixture-weights', 'revision': 'adapter-1'}


class RunConfigTests(unittest.TestCase):
    """The same feature from a run config and a plugin, through the real CLI in fresh interpreters."""
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.workspace = self.root / 'workspace'
        self.plugin = self.root / 'fixture.py'
        self.plugin.write_text(PLUGIN, encoding='utf-8')
        self.config = self.root / 'run.json'
        self.config.write_text(json.dumps({
            'objective': 'Call the model this Lab trained', 'data_dir': 'workspace',
            'backends': {'engine': {'kind': 'lab'}},
            'roles': {'actor': {**ADAPTER, 'revision': 'base'}},
            'budget': {'model_calls': 8},
            'framework': {'controller': {'name': 'admitting_fixture'}, 'labs': {'work': {'name': 'serving_fixture'}}},
        }), encoding='utf-8')

    def cli(self, *options):
        done = subprocess.run([sys.executable, '-m', 'rsicomposer', *options, '--no-monitor'], cwd=self.root,
                              env={**os.environ, 'PYTHONPATH': str(SRC)}, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        output = json.loads((self.workspace / 'result.json').read_text(encoding='utf-8'))
        return output, [event['operation_result'] for event in output['events'] if event.get('operation_result')]

    def journal(self, name):
        account, = (self.workspace / 'model_accounts').iterdir()
        return [json.loads(line) for line in (account / name).read_text(encoding='utf-8').splitlines()]

    def assert_host_accounted(self, calls):
        """Every Controller call, including the refused one, was journaled and debited by the Host."""
        requests = self.journal('model_requests.jsonl')
        self.assertEqual([(row['call'], row['component'], row['request']['model']) for row in requests],
                         [(number, 'controller', ADAPTER) for number in range(1, calls + 1)])
        failed, = self.journal('model_errors.jsonl')
        self.assertEqual(failed['call'], 1)
        self.assertIn("ModelTransportError: fixture engine has not loaded revision 'adapter-1'", failed['error'])
        self.assertEqual([(row['call'], row['response']['text']) for row in self.journal('model_responses.jsonl')],
                         [(number, 'tuned|ping') for number in range(2, calls + 1)])
        budget = json.loads((self.workspace / 'host_execution' / 'budget.json').read_text(encoding='utf-8'))
        self.assertEqual((budget['model_calls'], budget['limits']), (calls, {'model_calls': 8}))

    def test_run_config_admits_and_calls_a_model_its_lab_serves(self):
        output, receipts = self.cli('run', '--config', str(self.config), '--plugin', str(self.plugin))
        self.assertEqual(output['status'], 'finished')
        self.assertEqual([(receipt['summary'], receipt['data']) for receipt in receipts], [
            ('trained', {'model': 'adapter-1'}),
            ('Model admission queued for checkpoint boundary',
             {'model': ADAPTER, 'role': 'actor', 'simulated': False, 'status': 'pending'}),
            ('served', {'revisions': ['adapter-1']}),
            ('served', {'revisions': ['adapter-1', 'adapter-1']})])
        self.assertIn('Model admitted: work:adapter-1', [event.get('reason') for event in output['events']])
        self.assertEqual(output['controller_report'], {
            'before_admission': "fixture engine has not loaded revision 'adapter-1'",
            'replies': ['tuned|ping', 'tuned|ping']})
        self.assert_host_accounted(3)

    def test_durable_resume_keeps_the_admitted_model_callable(self):
        output, receipts = self.cli('run', '--durable', '--max-decision-steps', '3', '--config', str(self.config),
                                    '--plugin', str(self.plugin))
        self.assertEqual((output['status'], output['controller_report']['replies']), ('step_limit', ['tuned|ping']))
        self.assertEqual(receipts[-1]['data'], {'revisions': ['adapter-1']})

        # A fresh process: the rebuilt Lab holds the adapter again but has loaded nothing until the Host
        # re-activates the admitted model, so these replies prove the restored grant reaches the new engine.
        output, receipts = self.cli('resume', '--data-dir', str(self.workspace))
        self.assertEqual(output['status'], 'finished')
        self.assertEqual(output['controller_report']['replies'], ['tuned|ping', 'tuned|ping'])
        self.assertEqual([receipt['data'] for receipt in receipts if receipt['summary'] == 'served'][-1],
                         {'revisions': ['adapter-1']})
        self.assert_host_accounted(3)


if __name__ == '__main__':
    unittest.main()
