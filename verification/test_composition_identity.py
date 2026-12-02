"""Run-level regression tests for registered Lab and Controller artifact identity."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rsicomposer.api import (Application, ApplicationConfig, AssemblyRecovery, ControllerVersion, DatasetBinding, Decision,
                             LocalSnapshotCapture, MethodDefinition, ModelRef, OperationCall, OperationResult,
                             OperationSpec, Registry, config_json, restore_snapshot, save_controller_version)
from rsicomposer.methods import MethodCatalog
from rsicomposer.nested_worker import _build_modules


class Policy:
    def __init__(self, ctx, config):
        self.state_data = {'turn': 0}

    def decide(self, window):
        self.state_data['turn'] += 1
        if self.state_data['turn'] <= 2:
            return Decision.invoke(OperationCall('work.measure', {'candidate': 'A'}))
        return Decision('finish')

    def state(self):
        return deepcopy(self.state_data)

    def restore(self, state):
        self.state_data = deepcopy(state)


class Judge:
    def __init__(self, score):
        self.score, self.scores = score, []

    def describe(self):
        return (OperationSpec('measure', 'Measure the candidate', {'type': 'object'}),)

    def execute(self, call):
        self.scores.append(self.score)
        return OperationResult('measured', (), True, data={'score': self.score})

    def state(self):
        return {'scores': list(self.scores)}

    def restore(self, state):
        self.scores = list(state['scores'])


class CompositionIdentityTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.builds = []

    def modules(self, style='method', *, version='1', override=False, lab_name='judge'):
        def build_lab(ctx, params):
            self.builds.append(lab_name)
            value = params.get('override', False)
            return Judge((0.25 if version == '1' else 0.875) if value is False else value)

        r = Registry(builtins=False)
        r.register_controller('policy', Policy, version='1')
        r.register_lab(lab_name, build_lab, version=version)
        options = {'override': override}
        method = MethodDefinition.from_factories(controller=Policy, labs={
            'work': r.lab(lab_name), 'private': build_lab}, version='1')
        r.register_method('trial', method)
        config = {'labs': {'work': options}}
        if style == 'factory':
            return method.factory(config)
        if style == 'catalog':
            return MethodCatalog({'trial': method}).select({'method': 'trial', 'config': config})
        if style == 'method':
            return r.build({'method': {'name': 'trial', 'config': config}})
        return r.build({'controller': {'name': 'policy'}, 'labs': {'work': {'name': lab_name, 'config': options}}})

    def check_restore(self, original, changed):
        run = self.root / 'run'
        with Application(ApplicationConfig('measure A twice', run, {}, {}), modules=original, durable=True) as app:
            self.assertEqual(app.run(max_decision_steps=1, wait_for_jobs=True).status, 'step_limit')
            self.assertEqual(app.assembly.lab_execution.labs['work'].scores, [0.25])
            store = LocalSnapshotCapture(app)
            snapshot = store.store.directory(store.capture('between measurements').snapshot_id)

        for portable in (False, True):
            def reopen(modules):
                return (restore_snapshot(snapshot, self.root / 'target', modules=modules) if portable
                        else Application.resume(run, modules=modules))
            self.builds.clear()
            with self.subTest(portable=portable):
                with self.assertRaisesRegex(TypeError, 'original module assembly'):
                    reopen(changed)
                self.assertEqual(self.builds, [])  # Refuse before constructing the replacement scorer.
                with reopen(original) as resumed:
                    self.assertEqual(resumed.run(wait_for_jobs=True).status, 'finished')
                    self.assertEqual(resumed.assembly.lab_execution.labs['work'].scores, [0.25, 0.25])

    def test_method_cannot_resume_or_restore_with_upgraded_public_lab(self):
        self.check_restore(self.modules(), self.modules(version='2'))

    def test_pair_cannot_resume_or_restore_with_false_changed_to_zero(self):
        original, changed = self.modules('pair'), self.modules('pair', override=0)
        self.assertEqual(original.configuration(), changed.configuration())  # Python conflates the two intentionally.
        self.assertNotEqual(config_json(original.configuration()), config_json(changed.configuration()))
        self.check_restore(original, changed)

    def test_runtime_lab_profile_identity_does_not_coerce_metadata(self):
        from rsicomposer.loops.contracts.profiles import DEV

        provenance = {'normalized': False}
        class BoundJudge(Judge):
            def split_roles(self): return {'dev': DEV}
            def data_bindings(self):
                return (DatasetBinding('scores', 'dev', 'dev', 'fixture', '1', 'a' * 64, provenance=provenance),)

        modules = MethodDefinition.from_factories(controller=Policy, labs={'work': lambda *_: BoundJudge(.25)},
                                                 version='1').factory({})
        run = self.root / 'runtime'
        with Application(ApplicationConfig('runtime profile', run, {}, {}), modules=modules, durable=True):
            pass
        provenance['normalized'] = 0  # The static module selection is identical; the installed profile is not.
        with self.assertRaisesRegex(ValueError, 'differ from saved method identity'):
            Application.resume(run, modules=modules)

    def test_effective_public_bindings_for_all_method_builders(self):
        expected = {'work': {'name': 'judge', 'version': '1', 'config': {'override': False}}}
        for style in ('method', 'pair', 'catalog', 'factory'):
            with self.subTest(style=style):
                modules = self.modules(style)
                self.assertEqual(modules.registered_labs, expected)  # No fictitious public name for 'private'.
                self.assertNotEqual(modules.configuration(), self.modules(style, lab_name='other').configuration())
                self.assertNotEqual(modules.configuration(), self.modules(style, version='2').configuration())
                if modules.registration is not None:
                    self.assertEqual(modules.registration.lab_bindings, expected)
                    self.assertEqual(modules.method_identity.configuration()['config']['labs'], expected)
                else:
                    self.assertEqual(modules.configuration()['registered_labs'], expected)
                self.assertEqual(replace(modules, lab_factory=lambda ctx: None).registered_labs, {})

    def test_nested_workers_check_inherited_and_explicitly_replaced_lab_pins(self):
        parent = Registry().build({'controller': {'name': 'single_loop', 'config': {'operation': 'r.inspect'}},
                                   'labs': {'r': {'name': 'self_reflection'}}})
        with Application(ApplicationConfig('nested identity', self.root / 'nested', {}, {}), modules=parent) as app:
            for overrides in (None, {'new': {'name': 'self_reflection'}}):
                alias = 'r' if overrides is None else 'new'
                selection = {'name': 'single_loop', 'config': {'operation': alias + '.inspect', 'stop_on_failure': False}}
                manifest = app.assembly.nested_manifest(selection, overrides)
                self.assertEqual(set(manifest['selection']['lab_bindings']), {alias})
                changed = deepcopy(manifest)
                changed['selection']['lab_bindings'][alias]['version'] = 'other'
                with self.assertRaisesRegex(ValueError, 'Lab bindings differ'):
                    _build_modules(changed)
                changed = deepcopy(manifest)
                changed['selection']['controller']['config']['stop_on_failure'] = 0
                with self.assertRaisesRegex(ValueError, 'version differs'):
                    _build_modules(changed)
                self.assertEqual(_build_modules(manifest)[0].registered_labs, parent.registered_labs if overrides is None
                                 else {'new': parent.registered_labs['r']})

    def test_version_content_is_checked_for_active_pending_and_recovered_inventory(self):
        with Application(ApplicationConfig('adoption', self.root / 'adopt', {}, {}), modules=self.modules()) as app:
            host = app.assembly.controller_host
            typed = {'turn': 0, 'values': (False, frozenset({'b', 'a'}), ModelRef('test', 'm', 'r1'))}
            version = ControllerVersion('candidate', {'name': 'policy', 'config': {'z': 2, 'enabled': False}},
                                        policy_state=typed)
            ref = save_controller_version(app.artifacts, version)
            changed = replace(version, config={'name': 'policy', 'config': {'z': 2, 'enabled': 0}})
            changed_ref = save_controller_version(app.artifacts, changed)
            self.assertNotEqual(ref.digest, changed_ref.digest)
            self.assertEqual(host.request_version(ref).data['status'], 'pending')
            retry = host.request_version(save_controller_version(app.artifacts, version))
            self.assertEqual((retry.data['status'], retry.artifacts), ('pending', (ref,)))
            with self.assertRaisesRegex(ValueError, 'different content'):
                host.request_version(changed_ref)
            saved = host.capture()
            saved['pending']['version'] = changed
            with self.assertRaisesRegex(ValueError, 'Pending Controller version differs'):
                host.restore(saved)
            host.advance()
            duplicate = replace(version, config={'name': 'policy', 'config': {'enabled': False, 'z': 2}})
            duplicate_ref = save_controller_version(app.artifacts, duplicate)
            self.assertEqual(duplicate_ref.digest, ref.digest)
            self.assertEqual(host.request_version(duplicate_ref).data['status'], 'active')
            state_changed = replace(version, policy_state={**typed, 'values': (0, *typed['values'][1:])})
            for altered in (changed_ref, save_controller_version(app.artifacts, state_changed)):
                with self.assertRaisesRegex(ValueError, 'different content'):
                    host.request_version(altered)
            saved = host.capture()
            saved['adopted']['candidate'] = changed_ref
            with self.assertRaisesRegex(ValueError, 'Adopted Controller version differs'):
                host.restore(saved)
            host.restore(host.capture())
            self.assertIs(host.active.policy.state()['values'][0], False)

    def test_typed_component_metadata_rejects_boolean_numeric_aliases_before_restoring_state(self):
        class Adapter:
            state_id = 'test/v1'

            def __init__(self):
                self.settings = {'flags': (False, frozenset({'b', 'a'})), 'weights': ModelRef('test', 'm', 'r1')}
                self.restores = []

            def configuration(self): return self.settings
            def capture(self): return (False,)
            def restore(self, state): self.restores.append(state)

        port, recovery, modules = Adapter(), AssemblyRecovery(), self.modules()
        def adapters(ctx, decision):
            return {**modules.state_factory(ctx, decision), 'settings': port}
        with Application(ApplicationConfig('typed adapter', self.root / 'settings', {}, {}),
                         modules=replace(modules, state_factory=adapters)) as app:
            captured = recovery.capture(app)
            port.settings = {'weights': port.settings['weights'], 'flags': (0, frozenset({'a', 'b'}))}
            with self.assertRaisesRegex(TypeError, 'identity/configuration mismatch'):
                recovery.restore(app, captured)
            self.assertEqual(port.restores, [])
            port.settings['flags'] = (False, frozenset({'a', 'b'}))
            recovery.restore(app, captured)
            self.assertEqual(port.restores, [(False,)])


if __name__ == '__main__':
    unittest.main()
