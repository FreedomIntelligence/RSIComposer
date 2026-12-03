"""Keyless Host model admission regressions using real Application, Lab group and model session ports."""
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import patch

from rsicomposer.api import (
    AccountedModelBackend, ActionPermissions, Application, ApplicationConfig, Candidate, ControllerDefinition,
    Decision, ExecutionStatus, GenerationRequest, LabToolError, LocalSnapshotCapture, MethodDefinition, ModelRef,
    NullHarness, OperationCall, OperationResult, OperationSpec, RunDecision, TrainingResult, restore_snapshot,
)
from rsicomposer.backends.serving import MockModelBackend
from rsicomposer.loops.contracts.decision import OperationArgumentError
from rsicomposer.loops.contracts.training import ModelActivationPending
from rsicomposer.runtime.models.model_session import HostModelSession
from verification import test_controller_adoption as adoption


BASE = ModelRef('engine', 'weights', 'r1')
KEY = 'admitted-model:work:adapter-1'


class TrainingLab:
    """Fake weight-training Lab: `train` names a new model and `export_model` describes it."""
    def __init__(self, *, roles=('actor',), simulated=True, backend=BASE.backend_id):
        self.roles, self.simulated, self.backend = roles, simulated, backend
        self.trained = {}

    def describe(self):
        return (OperationSpec('train', 'Train one fixture model', {'type': 'object'}),)

    def execute(self, call):
        model_id = f'adapter-{len(self.trained) + 1}'
        self.trained[model_id] = TrainingResult(BASE, ModelRef(self.backend, BASE.model_id, model_id),
            Candidate(model_id, BASE.revision, {}, self.roles), simulated=self.simulated)
        return OperationResult('trained', (), self.simulated, data={'model': model_id})

    def export_model(self, model_id):
        if model_id not in self.trained:
            raise LabToolError(f'no trained model {model_id!r}; trained models: ' + ', '.join(self.trained))
        return self.trained[model_id]

    def state(self):
        return {'trained': dict(self.trained)}

    def restore(self, state):
        self.trained = dict(state['trained'])


class Controller:
    """Scripted Policy: train, admit the trained model, then call it through the host model service.

    With `retire`, it then retires the model and calls it once more; `refusal` keeps that call's error.
    """
    def __init__(self, context, role, *, retire=False):
        self.context, self.role, self.retire = context, role, retire
        self.step, self.receipts, self.reply, self.refusal = 0, [], None, None

    def decide(self, window):
        self.step += 1
        self.receipts.extend(window.feedbacks)
        if self.step == 1:
            return Decision.invoke(OperationCall('work.train', {}))
        if self.step == 2:
            return Decision.invoke(OperationCall('host.admit_model', {
                'lab': 'work', 'model': window.feedbacks[-1].data['model'], 'role': self.role}))
        if self.step == 3 and window.feedbacks[-1].status == ExecutionStatus.COMPLETED:
            admitted = window.feedbacks[-1].data
            self.reply = self.context.models.generate(
                GenerationRequest(admitted['role'], ModelRef(**admitted['model']), 'hello'))
            if self.retire:
                return Decision.invoke(OperationCall('host.retire_model', {'lab': 'work', 'model': model_id(admitted)}))
        if self.step == 4 and self.retire:
            try:
                retired = window.feedbacks[-1].data
                self.context.models.generate(GenerationRequest(self.role, ModelRef(**retired['model']), 'again'))
            except PermissionError as error:
                self.refusal = error
        return Decision('finish', reason='done')

    def state(self):
        return {'step': self.step}

    def restore(self, state):
        self.step = state['step']


def model_id(receipt_data):
    return receipt_data['model']['revision']  # TrainingLab names each model by its revision


class Activator:
    """Fake deployment: records every call and reports pending until `ready` (activation) or `released` (release)."""
    def __init__(self, *, ready=True, released=True):
        self.ready, self.released, self.calls, self.releases = ready, released, [], []

    def activate(self, result, *, idempotency_key):
        self.calls.append((result.model, idempotency_key))
        if not self.ready:
            raise ModelActivationPending('fixture deployment still in flight')
        return result.model

    def deactivate(self, result, *, idempotency_key):
        self.releases.append((result.model, idempotency_key))
        if not self.released:
            raise ModelActivationPending('fixture release still in flight')


class ModelAdmissionTests(unittest.TestCase):
    def modules(self, root, lab=None, *, role='actor', activator=None, recovered=False, retire=False):
        """A hosted Controller and one training Lab over a model session that admits only BASE."""
        self.lab = lab if lab is not None else TrainingLab()
        self.policies = []

        def policy(context, options):
            self.policies.append(Controller(context, role, retire=retire))
            return self.policies[-1]

        definition = ControllerDefinition(policy, harness=lambda context, options: NullHarness())
        modules = MethodDefinition.from_factories(controller=definition, version='1',
                                                  labs={'work': lambda context, options: self.lab}).factory({})
        account = AccountedModelBackend(MockModelBackend(), None, root / 'account', max_calls=8,
                                        max_input_tokens=None, allowed_models=(BASE,), resume=recovered)
        self.session = HostModelSession({BASE.backend_id: account}, (BASE,))
        return replace(modules, model_session=self.session, controller_activator=activator)

    def application(self, lab=None, *, durable=False, permissions=None, **options):
        root = Path(self.enterContext(TemporaryDirectory()))
        app = self.enterContext(Application(ApplicationConfig('test admission', root / 'run', {}, {}),
            modules=self.modules(root, lab, **options), durable=durable, action_permissions=permissions))
        return app, app.assembly.controller_host

    def decide_once(self, app):
        """One Controller decision and its receipts; the following checkpoint boundary has not run yet."""
        return app.run(max_decision_steps=1, wait_for_jobs=True)

    def train(self, app):
        self.decide_once(app)
        return self.lab.trained['adapter-1'].model

    def request(self, host, *, lab='work', model='adapter-1', role='actor'):
        return host.request_admission({'lab': lab, 'model': model, 'role': role})

    def test_controller_admits_a_lab_trained_model_and_calls_it(self):
        app, host = self.application()
        policy, = self.policies
        self.assertIn('host.admit_model', {spec.name for spec in host.active.endpoint.action_space.describe()})
        model = self.train(app)
        request = GenerationRequest('actor', model, 'hello')
        with self.assertRaisesRegex(PermissionError, 'not registered in this host session'):
            policy.context.models.generate(request)

        receipt = self.decide_once(app).events[-1]['operation_result']
        self.assertEqual(receipt['summary'], 'Model admission queued for checkpoint boundary')
        self.assertEqual(receipt['data'], {'model': asdict(model), 'role': 'actor', 'simulated': True,
                                           'status': 'pending'})
        # The request only queues: activation and the grant belong to the checkpoint boundary.
        self.assertFalse(self.session.is_model_authorized(model))
        with self.assertRaises(PermissionError):
            policy.context.models.generate(request)

        result = app.run()
        self.assertEqual(result.status, 'finished')
        self.assertIn('Model admitted: work:adapter-1', [event.get('reason') for event in result.events])
        self.assertEqual(policy.reply.model, model)
        self.assertTrue(self.session.is_model_authorized(model))
        admitted, = [event['output'] for row in app.experience.retrieve(kinds=('controller_event',))
                     if (event := row.details['event'])['kind'] == 'model_admitted']
        self.assertEqual(admitted, {'lab': 'work', 'model_id': 'adapter-1', 'model': asdict(model),
                                    'roles': ['actor'], 'simulated': True})
        # Admission neither rebinds a role nor swaps the Controller, and it stays out of the swap inventory.
        self.assertEqual(dict(policy.context.roles), {})
        self.assertIs(host.active.policy, policy)
        self.assertEqual(host.prepared_models, {})
        self.assertEqual(self.session.configured_models, (BASE,))

        repeated = self.request(host)
        self.assertEqual((repeated.summary, repeated.data),
                         ('Model admitted', {**receipt['data'], 'status': 'admitted'}))
        self.assertIsNone(host.advance())

    def test_request_rejects_what_the_lab_does_not_offer(self):
        app, host = self.application()
        self.train(app)
        cases = (({'role': 'decision_maker'}, "model 'adapter-1' of Lab 'work' as decision_maker: Training result "
                                              'does not target decision_maker; its affected_roles are actor'),
                 ({'lab': 'missing'}, "Lab 'missing' is not mounted; mounted Labs: work"),
                 ({'model': 'adapter-9'}, "model 'adapter-9' of Lab 'work' as actor: no trained model 'adapter-9'; "
                                          'trained models: adapter-1'))
        for arguments, message in cases:
            with self.subTest(arguments=arguments):
                rejected = self.request(host, **arguments)
                self.assertEqual((rejected.summary, rejected.status),
                                 ('Model admission rejected', ExecutionStatus.FAILED))
                self.assertIn(message, rejected.error)
        with patch.object(self.lab, 'export_model', None):
            self.assertIn("Lab 'work' does not implement export_model(model_id)", self.request(host).error)
        with patch.object(host.context, 'lab_execution', adoption.Lab()):
            self.assertIn('no grouped Lab provider that can export models', self.request(host).error)
        with patch.object(self.lab, 'backend', 'lab-engine'):
            self.lab.execute(None)
            self.assertIn("its backend 'lab-engine' is not a host model backend",
                          self.request(host, model='adapter-2').error)
        with patch.object(self.lab, 'export_model', lambda model_id: 'adapter'):
            with self.assertRaisesRegex(TypeError, 'must return a TrainingResult'):
                self.request(host)

        # A stateful Lab is not read while one of its operations holds its state.
        lock, held, release = app.assembly.lab_execution._state_locks['work'], Event(), Event()

        def operate():
            with lock:
                held.set()
                release.wait()

        operation = Thread(target=operate)
        operation.start()
        held.wait()
        try:
            self.assertIn("Lab 'work' is running an operation", self.request(host).error)
        finally:
            release.set()
            operation.join()
        self.assertEqual(host.admitted_models, {})

    def test_malformed_arguments_are_rejected_before_dispatch(self):
        _, host = self.application()
        space = host.active.endpoint.action_space
        for arguments in ({'lab': 'work', 'model': 'adapter-1'}, {'lab': 'work', 'model': 'adapter-1', 'role': 'judge'},
                          {'lab': '', 'model': 'adapter-1', 'role': 'actor'},
                          {'lab': 'work', 'model': 'adapter-1', 'role': 'actor', 'revision': 'r2'}):
            with self.subTest(arguments=arguments):
                with self.assertRaisesRegex(OperationArgumentError, 'requires exactly lab .* model .* and role'):
                    space.validate(OperationCall('host.admit_model', arguments))

    def test_rejected_admission_is_feedback_for_the_controller(self):
        app, host = self.application(role='decision_maker')
        policy, = self.policies
        self.assertEqual(app.run(wait_for_jobs=True).status, 'finished')
        self.assertEqual(policy.receipts[-1].status, ExecutionStatus.FAILED)
        self.assertIn('does not target decision_maker', policy.receipts[-1].error)
        self.assertIsNone(policy.reply)
        self.assertEqual(host.admitted_models, {})

    def test_declared_roles_share_one_activation(self):
        activator = Activator()
        app, host = self.application(TrainingLab(roles=('decision_maker', 'actor'), simulated=False),
                                     activator=activator)
        model = self.train(app)
        self.assertEqual(self.request(host).data['status'], 'pending')
        self.assertEqual(host.advance().reason, 'Model admitted: work:adapter-1')
        second = self.request(host, role='decision_maker')
        self.assertEqual(second.data, {'model': asdict(model), 'role': 'decision_maker', 'simulated': False,
                                       'status': 'admitted'})
        self.assertEqual(host.admitted_models['work', 'adapter-1']['roles'], ('actor', 'decision_maker'))
        self.assertIsNone(host.advance())
        self.assertEqual(activator.calls, [(model, KEY)])
        # The Controller keeps its own decision model: a swap still needs host.adopt_controller.
        self.assertIsNone(host.active.endpoint.current_model())
        self.assertEqual(host.prepared_models, {})

        self.lab.trained['adapter-1'] = replace(self.lab.trained['adapter-1'], metrics={'loss': 0.5})
        self.assertIn('the Lab now reports a different training result', self.request(host).error)

    def test_real_result_needs_an_activator_and_waits_for_readiness(self):
        app, host = self.application(TrainingLab(simulated=False))
        self.train(app)
        rejected = self.request(host)
        self.assertEqual(rejected.status, ExecutionStatus.FAILED)
        self.assertIn('real training result and this assembly has no model activator', rejected.error)
        self.assertEqual(host.admitted_models, {})

        activator = Activator(ready=False)
        app, host = self.application(TrainingLab(simulated=False), activator=activator)
        policy, = self.policies
        model = self.train(app)
        self.decide_once(app)
        for _ in range(2):
            waiting = app.run()
            self.assertEqual((waiting.status, waiting.events[-1]['reason']),
                             ('waiting', 'Model admission activation pending'))
        self.assertEqual(host.admitted_models['work', 'adapter-1']['status'], 'activating')
        self.assertEqual(self.request(host).data['status'], 'pending')
        self.assertFalse(self.session.is_model_authorized(model))
        self.assertEqual(policy.step, 2)

        activator.ready = True
        self.assertEqual(app.run().status, 'finished')
        self.assertEqual(policy.reply.model, model)
        self.assertEqual(activator.calls, [(model, KEY)] * 3)
        self.assertEqual(self.request(host).data['status'], 'admitted')
        self.assertIsNone(host.advance())
        self.assertEqual(len(activator.calls), 3)

    def test_permissions_without_the_capability_block_admission(self):
        app, host = self.application(permissions=ActionPermissions(operations={'work.train'}))
        space = host.active.endpoint.action_space
        self.assertEqual({spec.name for spec in space.describe()}, {'work.train'})
        with self.assertRaisesRegex(PermissionError, 'not permitted during decision: host.admit_model'):
            space.validate(OperationCall('host.admit_model', {'lab': 'work', 'model': 'adapter-1', 'role': 'actor'}))
        model = self.train(app)
        with self.assertRaisesRegex(PermissionError, 'host.admit_model'):
            app.run()
        self.assertEqual(host.admitted_models, {})
        self.assertFalse(self.session.is_model_authorized(model))

    def test_admission_is_offered_without_controller_state_ports(self):
        class NoArchive(adoption.Policy):
            state = restore = None

        _, host = adoption.ControllerAdoptionTests.application(self, ControllerDefinition(lambda *_: NoArchive()),
                                                               old_policy=NoArchive())
        visible = {spec.name for spec in host.active.endpoint.action_space.describe()}
        self.assertIn('host.admit_model', visible)
        self.assertNotIn('host.adopt_controller', visible)
        rejected = host.request_admission({'lab': 'work', 'model': 'adapter-1', 'role': 'actor'})
        self.assertIn("Lab 'work' does not implement export_model(model_id)", rejected.error)

    def test_admission_cannot_expand_delegated_model_pins(self):
        activator = Activator()
        app, host = self.application(TrainingLab(simulated=False), activator=activator)
        model = self.train(app)
        pins = [asdict(BASE)]
        host.context._delegated_models = {'backends': {BASE.backend_id: {'models': pins}}}
        rejected = self.request(host)
        self.assertEqual(rejected.status, ExecutionStatus.FAILED)
        self.assertIn('outside the delegated model pins', rejected.error)
        self.assertEqual((host.admitted_models, activator.calls), ({}, []))

        # A pin withdrawn after the request still holds at the checkpoint boundary.
        pins.append(asdict(model))
        self.assertEqual(self.request(host).data['status'], 'pending')
        pins.pop()
        with self.assertRaisesRegex(PermissionError, 'delegated model pins'):
            host.advance()
        self.assertEqual(activator.calls, [])
        self.assertFalse(self.session.is_model_authorized(model))
        pins.append(asdict(model))
        self.assertEqual(host.advance().reason, 'Model admitted: work:adapter-1')
        self.assertTrue(self.session.is_model_authorized(model))

    def test_pending_admission_blocks_snapshot_and_clean_shutdown(self):
        activator = Activator(ready=False)
        app, host = self.application(TrainingLab(simulated=False), activator=activator, durable=True)
        model = self.train(app)
        self.decide_once(app)
        # A queued request is ordinary state; only an activation in flight is unsettled work.
        self.assertFalse(app.runner.decision_making.pending_stop_checkpoint())
        self.assertEqual(app.run().events[-1]['reason'], 'Model admission activation pending')
        self.assertTrue(app.runner.decision_making.pending_stop_checkpoint())
        self.assertEqual(host.capture()['admitted_models']['work', 'adapter-1']['status'], 'activating')
        with self.assertRaisesRegex(RuntimeError, 'A model activation or release in flight forbids a portable snapshot'):
            LocalSnapshotCapture(app).capture('pending')

        # A stopping run reports the unsettled activation and never starts another attempt.
        app.runner._begin_stop(RunDecision('stop', 'fixture stop', 'cancel'))
        waiting = app.runner.step(app.config.objective)
        self.assertEqual(waiting.kind, 'waiting')
        self.assertTrue(waiting.event['run_stop']['unresolved_checkpoint'])
        self.assertEqual(activator.calls, [(model, KEY)])

    def test_durable_resume_and_snapshot_revalidate_and_reauthorize_the_admitted_model(self):
        activator = Activator()
        app, _ = self.application(TrainingLab(simulated=False), activator=activator, durable=True)
        model = self.train(app)
        self.decide_once(app)
        self.assertEqual(app.runner.step(app.config.objective).event['reason'], 'Model admitted: work:adapter-1')
        self.assertEqual(activator.calls, [(model, KEY)])
        root = app.config.data_dir.parent
        app.close()

        activator = Activator()
        modules = self.modules(root, TrainingLab(simulated=False), activator=activator, recovered=True)
        app = self.enterContext(Application.resume(root / 'run', modules=modules))
        host, (policy,) = app.assembly.controller_host, self.policies
        # Restore confirms readiness under the original key, exactly as it does for a swapped-in model.
        self.assertEqual(activator.calls, [(model, KEY)])
        self.assertTrue(self.session.is_model_authorized(model))
        self.assertEqual(host.admitted_models['work', 'adapter-1'],
                         {'result': self.lab.trained['adapter-1'], 'roles': ('actor',), 'status': 'admitted'})
        self.assertEqual(app.run().status, 'finished')
        self.assertEqual(policy.reply.model, model)
        self.assertEqual(len(activator.calls), 1)

        saved = host.capture()
        forged = replace(model, revision='forged')
        entry = saved['admitted_models']['work', 'adapter-1']
        invalid = (('roles', ('decision_maker',)), ('roles', ()), ('status', 'ready'), ('result', model),
                   ('result', replace(entry['result'], candidate=replace(entry['result'].candidate,
                                                                         affected_roles=('decision_maker',)))))
        for field, value in invalid:
            with self.subTest(field=field, value=value):
                tampered = deepcopy(saved)
                tampered['admitted_models']['work', 'adapter-1'][field] = value
                with self.assertRaisesRegex(ValueError, 'Invalid admitted model inventory'):
                    host.restore(tampered)
        # A well-formed record still needs its route, its pins and the activator's readiness receipt.
        tampered = deepcopy(saved)
        tampered['admitted_models'] = {('work', 'forged'): {**entry, 'result': replace(entry['result'], model=forged)}}
        host.context._delegated_models = {'backends': {BASE.backend_id: {'models': [asdict(BASE), asdict(model)]}}}
        with self.assertRaisesRegex(PermissionError, 'delegated model pins'):
            host.restore(tampered)
        host.context._delegated_models = None
        activator.ready = False
        with self.assertRaises(ModelActivationPending):
            host.restore(tampered)
        self.assertEqual(activator.calls[1:], [(forged, 'admitted-model:work:forged')])
        self.assertFalse(self.session.is_model_authorized(forged))
        self.assertEqual(host.admitted_models, saved['admitted_models'])

        capture = LocalSnapshotCapture(app)
        snapshot = capture.store.directory(capture.capture('admitted').snapshot_id)
        target, activator = Path(self.enterContext(TemporaryDirectory())), Activator()
        modules = self.modules(target, TrainingLab(simulated=False), activator=activator)
        restored = self.enterContext(restore_snapshot(snapshot, target / 'run', modules=modules))
        self.assertEqual(activator.calls, [(model, KEY)])
        self.assertTrue(self.session.is_model_authorized(model))
        self.assertEqual(restored.assembly.controller_host.admitted_models['work', 'adapter-1']['status'], 'admitted')


if __name__ == '__main__':
    unittest.main()
