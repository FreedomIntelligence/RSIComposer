"""MetaRSI decision calls: the Controller calls the model its Lab serves, and the Host admits each trained adapter."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsicomposer.api import (
    Application, ExecutionStatus, GenerationRequest, LabToolError, ModelRef, ModelTransportError, Registry,
)
from rsicomposer.algorithms.meta_rsi.engine import ADAPTER_FILES, FixtureEngine, digest
from rsicomposer.algorithms.meta_rsi.model_policy import compile_route_request
from verification import test_meta_rsi, test_meta_rsi_model_loop as loop


BASE = ModelRef('math_engine', FixtureEngine.name, 'base')
GUIDANCE = {'instruction': 'compact', 'exemplars': [], 'guidance': 'Check the sign of each intermediate result.'}
KEEP = ('rewrite_scheduler', {'action': 'keep'})
# Data then Model select a trained adapter; it then routes one Harness step and reviews the scheduler.
TRAIN_THEN_HARNESS = [('route', loop.DATA_MODEL), ('domain:data', {'tasks': []}), ('domain:model', loop.MODEL_PROPOSAL),
                      ('route', loop._routed('harness')), ('domain:harness', GUIDANCE), KEEP]
# seed, baseline, diagnose, prepare data, propose data, prepare model, propose model, search, validation, diagnose:
# the adapter is the working candidate and no decision has needed it yet.
STEPS_UNTIL_ADAPTER_IS_CURRENT = 10


def _probe(model, **changes):
    """A well-formed decision request, as the Controller sends it, for a direct call to the model service."""
    messages = compile_route_request(['data'], allow_stop=True).messages()
    return replace(GenerationRequest('decision_maker', model, '', messages=tuple(messages), max_output_tokens=768,
                                     temperature=0., seed=1, enable_thinking=False), **changes)


def _journal(root, name):
    account, = (root / 'model_accounts').iterdir()
    return [json.loads(line) for line in (account / name).read_text(encoding='utf-8').splitlines()]


def _events(app, kind):
    return [event for row in app.experience.retrieve(kinds=('controller_event',))
            if (event := row.details['event'])['kind'] == kind]


class DecisionModelTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())) / 'run'

    def start(self, script, *, durable=False, terms=1, steps=None, **options):
        """A model-driven campaign whose model replies are scripted at the engine; everything else is real."""
        self.config, self.selection = loop._configuration(self.root, terms=terms, **options)
        if steps is not None:
            self.selection['method']['config']['controller']['steps'] = steps
        self.actor = loop._ScriptedModel(self, script, reject_questions=())
        self.enterContext(patch.object(FixtureEngine, 'generate', autospec=True, side_effect=self.actor.complete))
        return self.open(Application(self.config, modules=Registry().build(self.selection), durable=durable))

    def open(self, app):
        self.app = app
        self.lab = app.assembly.lab_execution._labs['math']
        self.policy = app.assembly.controller_host.active.policy
        return app

    def decisions(self):
        """(request role, the weights that answered) for each decision call the engine served."""
        return [(kind, weights) for kind, _, _, weights, _ in self.actor.requests
                if not kind.startswith(('domain:', 'diagnose:'))]

    def authored(self):
        """(request kind, the weights that answered) for each proposal request the Controller authored."""
        return [(kind, weights) for kind, _, _, weights, _ in self.actor.requests
                if kind.startswith(('domain:', 'diagnose:'))]

    def test_lab_backend_refuses_every_revision_the_host_has_not_activated(self):
        probe = [('route', {'action': 'stop'})]  # the reply to each direct call below that the Lab serves
        with self.start(TRAIN_THEN_HARNESS[:3] + probe + TRAIN_THEN_HARNESS[3:] + probe) as app:
            self.assertEqual(app.run(wait_for_jobs=True, max_decision_steps=STEPS_UNTIL_ADAPTER_IS_CURRENT).status,
                             'step_limit')
            models, host = self.policy.context.models, app.assembly.controller_host
            trained = self.policy.s['current']
            adapter = self.policy.s['candidate_data'][trained]['model']
            self.assertEqual(adapter, app.controller_report()['attempts'][1]['transition']['training']['checkpoint'])
            # The Lab trained and holds the adapter, but only the base answers until the Host activates it.
            self.assertEqual(json.loads(models.generate(_probe(BASE)).text), {'action': 'stop'})
            refused = ((replace(BASE, revision=adapter), f"has not activated revision '{adapter}'"),
                       (replace(BASE, revision='0' * 64), "has not activated revision '" + '0' * 64),
                       (replace(BASE, model_id='another-model'), 'serves only'))
            for model, message in refused:
                with self.subTest(model=model), self.assertRaisesRegex(ModelTransportError, message):
                    models.generate(_probe(model))
            # One decode only, so the `decode` label in each record is what actually ran.
            for changes in ({'temperature': 0.7}, {'temperature': None}, {'max_output_tokens': 2048},
                            {'enable_thinking': None}, {'enable_thinking': True}, {'seed': None}, {'seed': 4097},
                            {'top_p': 0.9}, {'stop': ('}',)}, {'response_schema': {'type': 'object'}},
                            {'messages': None, 'prompt': 'Choose an action.'}):
                with self.subTest(changes=changes), self.assertRaisesRegex(ModelTransportError, 'one way only'):
                    models.generate(_probe(BASE, **changes))
            self.assertEqual(self.decisions(), [('route', None), ('route', None)])

            # Only an adapter of a published candidate is exported, and only for decision calls.
            exported = self.lab.export_model(adapter)
            self.assertEqual((exported.base, exported.model, exported.candidate.affected_roles, exported.simulated),
                             (BASE, replace(BASE, revision=adapter), ('decision_maker',), True))
            with self.assertRaisesRegex(LabToolError, 'holds no adapter'):
                self.lab.export_model('0' * 64)
            for arguments, message in (({'model': '0' * 64}, 'holds no adapter'),
                                       ({'role': 'actor'}, 'does not target actor')):
                rejected = host.request_admission({'lab': 'math', 'model': adapter, 'role': 'decision_maker', **arguments})
                self.assertEqual(rejected.status, ExecutionStatus.FAILED)
                self.assertIn(message, rejected.error)
            self.assertEqual(host.admitted_models, {})

            # The campaign admits the adapter itself the first time it has to act, and then it answers.
            self.assertEqual(app.run(wait_for_jobs=True).status, 'finished')
            self.assertEqual(self.decisions()[2:], [('route', adapter), ('rewrite_scheduler', adapter)])
            self.assertEqual(json.loads(models.generate(_probe(replace(BASE, revision=adapter))).text), {'action': 'stop'})
            # The Host journaled every call, refused or not, as the Controller's: its decisions and the proposal
            # requests it authored (Data, Model and Harness), and the probes above.
            requests = _journal(self.root, 'model_requests.jsonl')
            self.assertEqual({row['component'] for row in requests}, {'controller'})
            self.assertEqual(len(self.authored()), 3)
            self.assertEqual(len(requests), len(self.decisions()) + len(self.authored()) + len(refused) + 11)
            self.assertEqual(len(_journal(self.root, 'model_errors.jsonl')), len(refused) + 11)

    def test_one_admission_serves_every_candidate_that_shares_the_adapter(self):
        with self.start(TRAIN_THEN_HARNESS) as app:
            self.assertEqual(app.run(wait_for_jobs=True).status, 'finished')
            report, operations = app.controller_report(), loop._operations(app)
            _, model, harness = report['attempts']
            adapter = model['transition']['training']['checkpoint']
            # The Harness candidate differs from the trained one only in its prompt: same weights, by the Lab.
            self.assertNotEqual(harness['candidate'], model['candidate'])
            self.assertEqual([self.policy.s['candidate_data'][row['candidate']]['model'] for row in (model, harness)],
                             [adapter, adapter])
            self.assertEqual(self.lab._candidates[harness['candidate']]['model'],
                             self.lab._candidates[model['candidate']]['model'])
            self.assertEqual([args for name, args in operations if name == 'host.admit_model'],
                             [{'lab': 'math', 'model': adapter, 'role': 'decision_maker'}])
            self.assertEqual([event['output']['model_id'] for event in _events(app, 'model_admitted')], [adapter])
            self.assertEqual(report['admitted_models'], [adapter])
            self.assertEqual(self.decisions(), [('route', None), ('route', adapter), ('rewrite_scheduler', adapter)])
            # One record per decision, each naming the acting candidate, its weights and the decode.
            self.assertEqual([(row['phase'], row['actor_candidate_id'], row['model'], row['decode'])
                              for row in report['policy_decisions']], [
                ('model_route', report['initial'], vars(BASE), 'same-pinned-target-greedy-no-thinking-768-v1'),
                ('model_route', model['candidate'], vars(replace(BASE, revision=adapter)),
                 'same-pinned-target-greedy-no-thinking-768-v1'),
                ('model_meta', model['candidate'], vars(replace(BASE, revision=adapter)),
                 'same-pinned-target-greedy-no-thinking-768-v1')])
            self.assertEqual(len({row['request_sha256'] for row in report['policy_decisions']}), 3)
            # Each proposal request was authored with its parent's weights: the base for Data (from the seed) and
            # for Model (from the staged Data candidate), the admitted adapter for Harness (from the trained one).
            authored = report['authored_calls']
            self.assertEqual([(row['operator'], row['kind'], row['candidate'], row['model']['revision'])
                              for row in authored], [
                ('data', 'proposal', report['initial'], 'base'), ('model', 'proposal', model['parent'], 'base'),
                ('harness', 'proposal', model['candidate'], adapter)])
            self.assertEqual(self.authored(),
                             [('domain:data', None), ('domain:model', None), ('domain:harness', adapter)])
            self.assertEqual(len({row['binding'] for row in authored}), 3)
            self.assertTrue(all(row['stored'] and row['decode'] == 'same-pinned-target-greedy-no-thinking-768-v1'
                                for row in authored))
            # Those are exactly the calls the Host journaled for the Controller, with the fixed decode settings.
            journal = _journal(self.root, 'model_requests.jsonl')
            sent = {row['request_sha256'] for row in authored}
            calls = [[row for row in journal if (digest(row['request']['messages']) in sent) == side]
                     for side in (False, True)]
            self.assertEqual([(row['component'], row['request']['model']) for row in calls[0]],
                             [('controller', row['model']) for row in report['policy_decisions']])
            self.assertEqual([(row['component'], row['request']['model'], row['request']['seed']) for row in calls[1]],
                             [('controller', row['model'], row['round']) for row in authored])
            self.assertEqual({(row['request']['role'], row['request']['temperature'], row['request']['enable_thinking'],
                               row['request']['max_output_tokens']) for row in journal},
                             {('decision_maker', 0.0, False, 768)})
            self.assertEqual([row['request']['seed'] for row in calls[0]],
                             [row['round'] for row in report['policy_decisions']])
            # A decision the log already holds is never recorded a second time.
            recorded = self.policy.s['policy_log'][-1]
            self.policy.s['term']['meta_reviewed'] = False
            self.policy.s['phase'] = 'advance'
            with self.assertRaisesRegex(ValueError, 'already recorded a decision for this exact request'):
                self.policy.decide(None)
            self.assertEqual(self.policy.s['policy_log'][-1], recorded)
            self.assertEqual(len(_journal(self.root, 'model_requests.jsonl')), 6)

    def test_term_boundary_retires_the_adapter_no_later_call_can_use(self):
        stop = ('route', {'action': 'stop'})
        # Term 1 of 2 trains adapter A, which routes a second Data and Model step that trains a better adapter B.
        script = [('route', loop.DATA_MODEL), ('domain:data', {'tasks': []}), ('domain:model', loop.MODEL_PROPOSAL),
                  ('route', loop.DATA_MODEL), ('domain:data', {'tasks': []}), ('domain:model', loop.MODEL_PROPOSAL),
                  stop, KEEP, stop, KEEP]
        with self.start(script, terms=2, steps=5) as app:
            generate, first = self.actor.generate, []

            def weaker_first_adapter(engine, rows, count, **options):
                # A misses the products with an odd first factor, so B, trained on A's refreshed data, beats it.
                checkpoint = options['model']['checkpoint']
                if checkpoint is not None and not first:
                    first.append(checkpoint)
                out = generate(engine, rows, count, **options)
                return [['No final answer.'] * count if checkpoint in first and '*' in row['question']
                        and int(row['question'].split()[1]) % 2 else group for row, group in zip(rows, out)]

            self.actor.generate = weaker_first_adapter
            self.assertEqual(app.run(wait_for_jobs=True).status, 'finished')
            report, operations, host = app.controller_report(), loop._operations(app), app.assembly.controller_host
            _, trained_a, _, trained_b = report['attempts']
            a, b = (row['transition']['training']['checkpoint'] for row in (trained_a, trained_b))
            self.assertTrue(trained_a['selected'] and trained_b['selected'])
            self.assertEqual(self.decisions(), [('route', None), ('route', a), ('route', b), ('rewrite_scheduler', b),
                                                ('route', b), ('rewrite_scheduler', b)])
            # After term 1's release only the seed's weights and B can act: A is retired once, before the review.
            names = [name for name, _ in operations]
            self.assertEqual(names[names.index('math.select'):], ['math.select', 'host.retire_model', 'math.select'])
            self.assertEqual([args for name, args in operations if name.startswith('host.')], [
                {'lab': 'math', 'model': a, 'role': 'decision_maker'}, {'lab': 'math', 'model': b, 'role': 'decision_maker'},
                {'lab': 'math', 'model': a}])
            self.assertEqual([event['output']['model_id'] for event in _events(app, 'model_retired')], [a])
            self.assertEqual((report['admitted_models'], list(host.admitted_models)), ([b], [('math', b)]))
            # The Lab stops serving A, and its backend refuses A exactly as before A was admitted.
            self.assertEqual(self.lab._served._active, {b})
            with self.assertRaisesRegex(ModelTransportError, f"has not activated revision '{a}'"):
                self.policy.context.models.generate(_probe(replace(BASE, revision=a)))
            # Should A have to act again, the Controller admits it afresh: the Lab still exports A's checkpoint.
            _, admission = self.policy._acting_model(trained_a['candidate'])
            self.assertEqual([(call.name, call.arguments) for call in admission.operations],
                             [('host.admit_model', {'lab': 'math', 'model': a, 'role': 'decision_maker'})])
            self.assertEqual(host.request_admission(admission.operations[0].arguments).data['status'], 'pending')
            self.assertEqual(host.advance().reason, f'Model admitted: math:{a}')
            self.assertEqual(self.lab._served._active, {a, b})
        self.assertFalse(self.actor.script)

    def test_durable_resume_mid_term_keeps_the_admitted_adapter_callable(self):
        with self.start(TRAIN_THEN_HARNESS, durable=True) as app:
            # Two more decisions: host.admit_model, then the adapter routes the Harness step.
            result = app.run(wait_for_jobs=True, max_decision_steps=STEPS_UNTIL_ADAPTER_IS_CURRENT + 2)
            self.assertEqual(result.status, 'step_limit')
            before = app.controller_report()
            adapter = before['attempts'][1]['transition']['training']['checkpoint']
            self.assertEqual((before['status'], before['admitted_models']), ('advance', [adapter]))
            self.assertEqual(self.decisions(), [('route', None), ('route', adapter)])
            self.assertEqual(self.lab._served._active, {adapter})
        first_lab = self.lab

        with self.open(Application.resume(self.root, modules=Registry().build(self.selection))) as app:
            # A rebuilt Lab holds the adapter again from its own state, and the Host re-activated it on restore.
            self.assertIsNot(self.lab, first_lab)
            self.assertEqual(self.lab._served._active, {adapter})
            self.assertEqual(self.policy.s['admitted'], {adapter: vars(replace(BASE, revision=adapter))})
            self.assertEqual(app.run(wait_for_jobs=True).status, 'finished')
            after = app.controller_report()
            self.assertEqual(after['policy_decisions'][:2], before['policy_decisions'])
            self.assertEqual(self.decisions(), [('route', None), ('route', adapter), ('rewrite_scheduler', adapter)])
            self.assertEqual(after['policy_decisions'][2]['model']['revision'], adapter)
            # No second admission: the grant came back with the checkpoint.
            self.assertEqual(sum(name == 'host.admit_model' for name, _ in loop._operations(app)), 1)
            self.assertEqual(len(_events(app, 'model_admitted')), 1)
            self.assertEqual((after['status'], after['selected']), ('done', after['attempts'][1]['candidate']))
        self.assertFalse(self.actor.script)

    def test_decide_repeated_from_its_checkpoint_repeats_the_call_and_keeps_one_record(self):
        drifted = '{"action": "stop"}'  # a repeat that does not decode the same text, as a sampled model could
        # `prepare data` calls no model: the Data request is authored only once its brief comes back.
        with self.start([('route', loop.DATA_MODEL), ('route', drifted)]) as app:
            app.run(wait_for_jobs=True, max_decision_steps=3)  # seed, baseline, diagnosis
            checkpoint, windows = self.policy.state(), []
            decide = type(self.policy).decide

            def capture(policy, window):
                windows.append(window)
                return decide(policy, window)

            with patch.object(type(self.policy), 'decide', capture):
                app.run(wait_for_jobs=True, max_decision_steps=1)  # the route call, then `prepare data`
            recorded, = self.policy.state()['policy_log']
            self.assertEqual((recorded['phase'], recorded['outcome']['accepted']), ('model_route', True))
            # What continuing from the last checkpoint does when that step was never saved: restore, decide again.
            self.policy.restore(checkpoint)
            repeated = self.policy.decide(windows[0])
            # The same request was sent twice. The log holds one record for it, the one this decision acted on:
            # the earlier reply left no second record to contradict it.
            first, second = _journal(self.root, 'model_requests.jsonl')
            self.assertEqual(first['request'], second['request'])
            kept, = self.policy.s['policy_log']
            self.assertEqual(kept['request_sha256'], recorded['request_sha256'])
            self.assertEqual((kept['response_sha256'], kept['outcome']),
                             (digest(drifted), {'accepted': True, 'proposal': {'action': 'stop'}}))
            self.assertEqual([call.name for call in repeated.operations], ['math.select'])
        self.assertFalse(self.actor.script)

    def test_hosted_lora_engine_serves_base_and_admitted_adapter_through_its_worker(self):
        base = self.root.parent / 'base'
        base.mkdir()
        (base / 'config.json').write_text('{}', encoding='utf-8')
        test, calls = self, []

        class Worker:
            """Stand in for the worker subprocess only: leases, request files and the hosted engine are real."""
            def run(self, spec, lease):
                request = json.loads(Path(spec.command[-1]).read_text())
                options = request['options']
                if request['mode'] == 'train':
                    target = Path(options['output'])
                    (target / 'adapter').mkdir()
                    for name in ADAPTER_FILES:
                        (target / 'adapter' / name).write_text(name)
                    (target / 'training.json').write_text(json.dumps({'steps': options['steps'],
                                                                      'samples': len(request['rows'])}))
                    output = {'completed': True}
                else:
                    output = []
                    for row in request['rows']:
                        question = row['prompt'][-1]['content']
                        decision = question.startswith('{')
                        if decision:
                            calls.append((lease.role, request['config'], request['round_number'], options))
                        output += test.actor.complete(FixtureEngine(), [{
                            'question': '' if decision else question, 'prompt': row['prompt']}], options['count'],
                            model={'checkpoint': options['adapter']}, harness={'instruction': 'seed'},
                            round_number=request['round_number'], sample=options['sample'],
                            temperature=options['temperature'])
                Path(request['output']).write_text(json.dumps(output))
                return 0

        script = TRAIN_THEN_HARNESS[:3] + [('route', {'action': 'stop'}), KEEP]
        with self.start(script, base_model=base) as app:
            self.lab.engine.backend.executor = Worker()
            self.assertEqual(app.run(wait_for_jobs=True).status, 'finished')
            report = app.controller_report()
            self.assertFalse(report['simulated'])
            model = report['attempts'][1]
            self.assertTrue(model['training_performed'])
            adapter = model['transition']['training']['checkpoint']
            # A real adapter needs the serving backend to activate it; the Lab's transport did.
            admitted, = _events(app, 'model_admitted')
            self.assertEqual((admitted['output']['model_id'], admitted['output']['simulated']), (adapter, False))
            self.assertEqual(self.lab._served._active, {adapter})
            files = str(self.root / 'meta-rsi' / 'models' / adapter / 'adapter')
            self.assertEqual(self.decisions(), [('route', None), ('route', files), ('rewrite_scheduler', files)])
            # Every decision call ran in a leased rollout worker with the one fixed decode.
            served = [call for call, (kind, *_) in zip(calls, self.actor.requests, strict=True)
                      if not kind.startswith('domain:')]
            self.assertEqual([(role, config['enable_thinking'], config['max_new_tokens'], round_number, options)
                              for role, config, round_number, options in served], [
                ('math.rollout', False, 768, row['round'],
                 {'count': 1, 'sample': False, 'adapter': weights, 'temperature': 0.0})
                for row, weights in zip(report['policy_decisions'], (None, files, files), strict=True)])
            # A worker reply that hit the length cap is not text; the decision is then rejected, not guessed.
            with patch.object(self.actor, 'complete', return_value=[[{'status': 'truncated', 'completion': None,
                                                                    'finish_reason': 'length'}]]):
                reply = self.policy.context.models.generate(_probe(self.config.roles['decision_maker']))
            self.assertEqual((reply.text, reply.simulated), ('', False))


class RuleBasedModeTests(unittest.TestCase):
    def test_rule_based_scheduling_needs_no_lab_backend_and_makes_no_decision_calls(self):
        def customize(method):
            method['controller']['meta_targets'] = []
        with TemporaryDirectory() as temp:
            config, modules = test_meta_rsi.launch(Path(temp) / 'run', customize)
            self.assertEqual((config.backends, config.roles), ({}, {}))
            with Application(config, modules=modules) as app:
                lab = app.assembly.lab_execution._labs['math']
                self.assertIsNone(lab._served)
                self.assertEqual([spec.name for spec in app.assembly.lab_execution.describe()
                                  if spec.name.startswith('math.')],
                                 # Step 2c: `register` of the artifact-search profile the Lab now declares.
                                 ['math.seed', 'math.propose', 'math.register', 'math.evaluate', 'math.select',
                                  'math.snapshot'])
                self.assertNotIn('decision_model', lab.binding())
                with self.assertRaisesRegex(LabToolError, 'holds no adapter'):
                    lab.export_model('0' * 64)
                result = app.run(wait_for_jobs=True)
                report = app.controller_report()
                self.assertEqual((result.status, report['status']), ('finished', 'done'))
                self.assertEqual([row['operator'] for row in report['attempts']], ['data', 'harness', 'model', 'data'])
                self.assertEqual(report['scores'][report['selected']], 1.)
                receipts = [receipt for event in result.events if (receipt := event.get('operation_result'))
                            and receipt['summary'] in ('MetaRSI seed', 'MetaRSI propose')]
                self.assertEqual(len(receipts), 5)
                # The rule-based receipts are unchanged: no weights field, no admission, no model account.
                self.assertFalse(any('model' in receipt['data'] for receipt in receipts))
                self.assertNotIn('host.admit_model', [name for name, _ in loop._operations(app)])
                self.assertFalse((Path(temp) / 'run' / 'model_accounts').exists())


if __name__ == '__main__':
    unittest.main()
