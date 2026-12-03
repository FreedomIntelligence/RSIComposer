"""Keyless Host model retirement regressions: host.retire_model withdraws exactly what host.admit_model granted."""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import patch

from rsicomposer.api import (
    ActionPermissions, Application, ExecutionStatus, GenerationRequest, LocalSnapshotCapture, OperationCall,
    restore_snapshot,
)
from rsicomposer.loops.contracts.decision import OperationArgumentError
from verification import test_model_admission as admission
from verification.test_model_admission import BASE, KEY, Activator, TrainingLab


RETIRE = {'lab': 'work', 'model': 'adapter-1'}
NOT_ADMITTED = ("Cannot retire model 'adapter-1' of Lab 'work': it is not admitted (never admitted, or its "
                "retirement already took effect); admitted models of Lab 'work': none")


def events(app, kind):
    return [event['output'] for row in app.experience.retrieve(kinds=('controller_event',))
            if (event := row.details['event'])['kind'] == kind]


class ModelRetirementTests(unittest.TestCase):
    modules = admission.ModelAdmissionTests.modules
    application = admission.ModelAdmissionTests.application
    decide_once = admission.ModelAdmissionTests.decide_once
    train = admission.ModelAdmissionTests.train
    request = admission.ModelAdmissionTests.request

    def retire(self, host, **arguments):
        return host.request_retirement({**RETIRE, **arguments})

    def admit(self, app, host):
        """Train adapter-1 and admit it outside a decision; returns its ref."""
        model = self.train(app)
        self.assertEqual(self.request(host).data['status'], 'pending')
        self.assertEqual(host.advance().reason, 'Model admitted: work:adapter-1')
        self.assertTrue(self.session.is_model_authorized(model))
        return model

    def admitted_by_the_controller(self, **options):
        """A durable run whose Controller admitted adapter-1, called it and requested its retirement."""
        app, host = self.application(TrainingLab(simulated=False), durable=True, retire=True, **options)
        model = self.train(app)
        self.decide_once(app)
        # The boundary admits the model, then the Controller calls it and asks to retire it.
        receipt = self.decide_once(app).events[-1]['operation_result']
        self.assertEqual(receipt['summary'], 'Model retirement queued for checkpoint boundary')
        return app, host, model, receipt

    def test_controller_retires_a_model_and_its_calls_are_then_refused_like_an_unadmitted_one(self):
        activator = Activator()
        app, host, model, receipt = self.admitted_by_the_controller(activator=activator)
        policy, = self.policies
        self.assertEqual(receipt['data'], {'model': asdict(model), 'roles': ['actor'], 'simulated': False,
                                           'status': 'pending'})
        # Retirement takes effect at the checkpoint boundary; until then the grant holds.
        self.assertEqual(host.admitted_models['work', 'adapter-1']['status'], 'retiring')
        self.assertTrue(self.session.is_model_authorized(model))
        self.assertEqual(activator.releases, [])

        result = app.run()
        self.assertEqual(result.status, 'finished')
        self.assertIn('Model retired: work:adapter-1', [event.get('reason') for event in result.events])
        self.assertEqual(str(policy.refusal), 'Model is not registered in this host session')
        self.assertFalse(self.session.is_model_authorized(model))
        self.assertEqual(self.session.configured_models, (BASE,))
        self.assertTrue(self.session.is_model_authorized(BASE))
        self.assertEqual((activator.calls, activator.releases), ([(model, KEY)], [(model, KEY)]))
        self.assertEqual(host.admitted_models, {})
        self.assertEqual(events(app, 'model_retired'), events(app, 'model_admitted'))
        self.assertEqual(events(app, 'model_retired'), [{'lab': 'work', 'model_id': 'adapter-1', 'model': asdict(model),
                                                         'roles': ['actor'], 'simulated': False}])

        # Once it took effect, a repeated request names the problem, and admitting it again is a fresh admission.
        repeated = self.retire(host)
        self.assertEqual((repeated.summary, repeated.status, repeated.error),
                         ('Model retirement rejected', ExecutionStatus.FAILED, NOT_ADMITTED))
        self.assertEqual(self.request(host).data['status'], 'pending')
        self.assertEqual(host.advance().reason, 'Model admitted: work:adapter-1')
        self.assertTrue(self.session.is_model_authorized(model))
        self.assertEqual(activator.calls, [(model, KEY)] * 2)

    def test_requests_that_name_no_admission_fail_and_change_nothing(self):
        activator = Activator()
        app, host = self.application(TrainingLab(simulated=False), activator=activator)
        self.train(app)
        never = self.retire(host)
        self.assertEqual((never.summary, never.status, never.error),
                         ('Model retirement rejected', ExecutionStatus.FAILED, NOT_ADMITTED))
        model = self.admit(app, host)
        self.assertIn("Cannot retire model 'adapter-1' of Lab 'other': it is not admitted",
                      self.retire(host, lab='other').error)
        self.assertIn("admitted models of Lab 'work': adapter-1", self.retire(host, model='adapter-9').error)
        space = host.active.endpoint.action_space
        for arguments in ({'lab': 'work'}, {'lab': 'work', 'model': ' '},
                          {'lab': 'work', 'model': 'adapter-1', 'role': 'actor'}):
            with self.subTest(arguments=arguments):
                with self.assertRaisesRegex(OperationArgumentError, 'requires exactly lab .* and model'):
                    space.validate(OperationCall('host.retire_model', arguments))
        self.assertEqual(host.admitted_models['work', 'adapter-1']['status'], 'admitted')
        self.assertIsNone(host.advance())
        self.assertTrue(self.session.is_model_authorized(model))
        self.assertEqual(activator.releases, [])

    def test_permissions_without_the_capability_block_retirement(self):
        app, host = self.application(permissions=ActionPermissions(operations={'work.train', 'host.admit_model'}),
                                     retire=True)
        space = host.active.endpoint.action_space
        self.assertEqual({spec.name for spec in space.describe()}, {'work.train', 'host.admit_model'})
        with self.assertRaisesRegex(PermissionError, 'not permitted during decision: host.retire_model'):
            space.validate(OperationCall('host.retire_model', RETIRE))
        model = self.train(app)
        with self.assertRaisesRegex(PermissionError, 'host.retire_model'):
            app.run()
        self.assertEqual(host.admitted_models['work', 'adapter-1']['status'], 'admitted')
        self.assertTrue(self.session.is_model_authorized(model))

    def test_retiring_a_queued_admission_cancels_it_without_activation(self):
        activator = Activator()
        app, host = self.application(TrainingLab(simulated=False), activator=activator)
        model = self.train(app)
        self.assertEqual(self.request(host).data['status'], 'pending')
        cancelled = self.retire(host)
        self.assertEqual((cancelled.summary, cancelled.data), ('Model retired', {
            'model': asdict(model), 'roles': ['actor'], 'simulated': False, 'status': 'retired'}))
        self.assertEqual(host.admitted_models, {})
        self.assertIsNone(host.advance())
        self.assertEqual((activator.calls, activator.releases), ([], []))
        self.assertFalse(self.session.is_model_authorized(model))
        self.assertEqual((events(app, 'model_admitted'), events(app, 'model_retired')), ([], []))

    def test_repeated_request_is_harmless_and_readmission_waits_for_the_boundary(self):
        activator = Activator()
        app, host = self.application(TrainingLab(simulated=False), activator=activator)
        model = self.admit(app, host)
        first, second = self.retire(host), self.retire(host)
        self.assertEqual(first.data, second.data)
        self.assertEqual(second.data['status'], 'pending')
        readmission = self.request(host)
        self.assertEqual(readmission.status, ExecutionStatus.FAILED)
        self.assertIn('its retirement has not taken effect yet; request admission again after the next checkpoint '
                      'boundary', readmission.error)
        self.assertEqual(host.advance().reason, 'Model retired: work:adapter-1')
        self.assertIsNone(host.advance())
        self.assertEqual(activator.releases, [(model, KEY)])
        self.assertEqual(len(events(app, 'model_retired')), 1)

    def test_a_call_in_flight_completes_and_the_next_one_is_refused(self):
        app, host = self.application()
        model = self.admit(app, host)
        account = self.session.backends[model.backend_id]
        started, finish, replies = Event(), Event(), []
        generate = account.transport.generate

        def slow(request):
            started.set()
            finish.wait()
            return generate(request)

        with patch.object(account.transport, 'generate', slow):
            call = Thread(target=lambda: replies.append(self.session.generate(GenerationRequest('actor', model, 'hi'))))
            call.start()
            started.wait()
            self.assertEqual(self.retire(host).data['status'], 'pending')
            self.assertEqual(host.advance().reason, 'Model retired: work:adapter-1')
            finish.set()
            call.join()
        self.assertEqual(replies[0].model, model)
        with self.assertRaisesRegex(PermissionError, 'not registered in this host session'):
            self.session.generate(GenerationRequest('actor', model, 'again'))

    def test_a_ref_still_used_by_a_controller_swap_keeps_its_grant(self):
        activator = Activator()
        app, host = self.application(TrainingLab(simulated=False), activator=activator)
        model = self.admit(app, host)
        host.prepared_models[model] = {'result': self.lab.trained['adapter-1'], 'activation_key': 'controller-version:v2'}
        self.retire(host)
        self.assertEqual(host.advance().reason, 'Model retired: work:adapter-1')
        self.assertTrue(self.session.is_model_authorized(model))
        self.assertEqual(activator.releases, [])

    def test_release_in_flight_holds_the_boundary_and_forbids_a_snapshot(self):
        activator = Activator(released=False)
        app, host, model, _ = self.admitted_by_the_controller(activator=activator)
        policy, = self.policies
        self.assertFalse(app.runner.decision_making.pending_stop_checkpoint())
        for _ in range(2):
            waiting = app.run()
            self.assertEqual((waiting.status, waiting.events[-1]['reason']),
                             ('waiting', 'Model retirement release pending'))
        # The grant is gone before the backend is asked to release; no decision runs meanwhile.
        self.assertFalse(self.session.is_model_authorized(model))
        self.assertEqual((host.admitted_models['work', 'adapter-1']['status'], policy.step), ('releasing', 3))
        self.assertTrue(app.runner.decision_making.pending_stop_checkpoint())
        with self.assertRaisesRegex(RuntimeError, 'A model activation or release in flight forbids a portable snapshot'):
            LocalSnapshotCapture(app).capture('releasing')
        self.assertIn('its retirement has not taken effect yet', self.request(host).error)

        activator.released = True
        self.assertEqual(app.run().status, 'finished')
        self.assertEqual(activator.releases, [(model, KEY)] * 3)
        self.assertEqual(host.admitted_models, {})
        self.assertIsNotNone(policy.refusal)

    def test_a_failed_release_raises_and_leaves_the_retirement_queued(self):
        activator = Activator()
        app, host = self.application(TrainingLab(simulated=False), activator=activator)
        model = self.admit(app, host)
        self.retire(host)
        with patch.object(activator, 'deactivate', side_effect=RuntimeError('fixture release failed')):
            with self.assertRaisesRegex(RuntimeError, 'fixture release failed'):
                host.advance()
        self.assertEqual(host.admitted_models['work', 'adapter-1']['status'], 'retiring')
        self.assertFalse(self.session.is_model_authorized(model))
        self.assertEqual(events(app, 'model_retired'), [])
        self.assertEqual(host.advance().reason, 'Model retired: work:adapter-1')
        self.assertEqual(activator.releases, [(model, KEY)])

    def resume(self, app, activator):
        root = app.config.data_dir.parent
        app.close()
        modules = self.modules(root, TrainingLab(simulated=False), activator=activator, recovered=True, retire=True)
        app = self.enterContext(Application.resume(root / 'run', modules=modules))
        return app, app.assembly.controller_host

    def test_durable_resume_finishes_the_retirement_and_never_reactivates_the_model(self):
        app, _, model, _ = self.admitted_by_the_controller(activator=Activator())
        activator = Activator()
        app, host = self.resume(app, activator)
        policy, = self.policies
        # The retirement was requested before the checkpoint: restore neither activates nor authorizes the model.
        self.assertEqual(host.admitted_models['work', 'adapter-1']['status'], 'retiring')
        self.assertEqual(activator.calls, [])
        self.assertFalse(self.session.is_model_authorized(model))
        self.assertEqual(app.run().status, 'finished')
        self.assertEqual((activator.calls, activator.releases), ([], [(model, KEY)]))
        self.assertEqual(str(policy.refusal), 'Model is not registered in this host session')
        self.assertEqual(len(events(app, 'model_retired')), 1)

        # After it took effect, nothing of the admission comes back.
        activator = Activator()
        app, host = self.resume(app, activator)
        self.assertEqual((host.admitted_models, activator.calls, activator.releases), ({}, [], []))
        self.assertFalse(self.session.is_model_authorized(model))
        self.assertEqual(len(events(app, 'model_retired')), 1)

    def test_durable_resume_repeats_a_release_in_flight_under_its_key(self):
        app, host, model, _ = self.admitted_by_the_controller(activator=Activator(released=False))
        self.assertEqual(app.run().events[-1]['reason'], 'Model retirement release pending')
        self.assertEqual(host.capture()['admitted_models']['work', 'adapter-1']['status'], 'releasing')
        activator = Activator()
        app, host = self.resume(app, activator)
        self.assertEqual(host.admitted_models['work', 'adapter-1']['status'], 'releasing')
        self.assertFalse(self.session.is_model_authorized(model))
        self.assertEqual(app.run().status, 'finished')
        self.assertEqual((activator.calls, activator.releases), ([], [(model, KEY)]))
        self.assertEqual(host.admitted_models, {})

    def test_snapshot_restore_finishes_a_queued_retirement_without_reactivation(self):
        app, host, model, _ = self.admitted_by_the_controller(activator=Activator())
        saved = host.capture()
        self.assertEqual(saved['admitted_models']['work', 'adapter-1']['status'], 'retiring')
        for status in ('retired', 'released'):
            with self.subTest(status=status):
                tampered = {**saved, 'admitted_models': {key: {**entry, 'status': status}
                                                         for key, entry in saved['admitted_models'].items()}}
                with self.assertRaisesRegex(ValueError, 'Invalid admitted model inventory'):
                    host.restore(tampered)
        capture = LocalSnapshotCapture(app)
        snapshot = capture.store.directory(capture.capture('retiring').snapshot_id)
        target, activator = Path(self.enterContext(TemporaryDirectory())), Activator()
        modules = self.modules(target, TrainingLab(simulated=False), activator=activator, retire=True)
        restored = self.enterContext(restore_snapshot(snapshot, target / 'run', modules=modules))
        self.assertEqual(restored.assembly.controller_host.admitted_models['work', 'adapter-1']['status'], 'retiring')
        self.assertEqual(activator.calls, [])
        self.assertFalse(self.session.is_model_authorized(model))
        self.assertEqual(restored.run().status, 'finished')
        self.assertEqual((activator.calls, activator.releases), ([], [(model, KEY)]))


if __name__ == '__main__':
    unittest.main()
