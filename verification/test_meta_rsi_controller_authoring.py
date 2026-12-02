"""MetaRSI proposal authoring by the model-driven Controller: `prepare`, its own model calls, then `propose`."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsicomposer.api import Application, ExecutionStatus, OperationCall, Registry
from rsicomposer.algorithms.meta_rsi import authoring
from rsicomposer.algorithms.meta_rsi.engine import FixtureEngine, digest
from rsicomposer.algorithms.meta_rsi.lab import MetaRSILab, _ServedEngine
from verification import test_meta_rsi_model_loop as loop
from verification.test_meta_rsi_decision_model import KEEP, TRAIN_THEN_HARNESS
from verification.test_meta_rsi_model_config import model_config


GUIDANCE = {'instruction': 'compact', 'exemplars': [], 'guidance': 'Check the sign of each intermediate result.'}
EARLIER = {'instruction': 'compact', 'exemplars': [], 'guidance': 'Recheck every carried digit once.'}
STOP = ('route', {'action': 'stop'})
SOLVE = FixtureEngine.generate  # The real fixture solver, captured before any test patches the engine.


def _valid_diagnosis(request):
    return {'request_sha256': request['request_sha256'], 'hypotheses': [], 'protected_checks': request['protected_checks']}


def _journal(root):
    accounts = root / 'model_accounts'
    return [json.loads(line) for account in accounts.iterdir()
            for line in (account / 'model_requests.jsonl').read_text().splitlines()] if accounts.exists() else []


class ControllerAuthoringTests(unittest.TestCase):
    def setUp(self):
        # Each campaign replaces the scripted model; the engine reaches whichever is current.
        self.actor = None
        self.enterContext(patch.object(FixtureEngine, 'generate', autospec=True,
                                       side_effect=lambda *args, **options: self.actor.complete(*args, **options)))

    def start(self, script, *, durable=False, **options):
        """A model-driven campaign whose model replies are scripted at the engine; everything else is real."""
        self.root = Path(self.enterContext(TemporaryDirectory())) / 'run'
        self.config, self.selection = loop._configuration(self.root, terms=1, **options)
        self.actor = self.scripted(script)
        return self.open(Application(self.config, modules=Registry().build(self.selection), durable=durable))

    def scripted(self, script):
        actor = loop._ScriptedModel(self, script, reject_questions=())
        actor.generate = SOLVE
        return actor

    def open(self, app):
        self.app = app
        self.lab = app.assembly.lab_execution._labs['math']
        self.policy = app.assembly.controller_host.active.policy
        return app

    def stop_after_prepare(self, app, steps):
        """Run until the Lab executed `prepare`, before the Controller has read its brief."""
        self.assertEqual(app.run(wait_for_jobs=True, max_decision_steps=steps).status, 'step_limit')
        self.assertEqual(self.policy.s['pending']['name'], 'math.prepare')
        job = self.policy.s['authoring']
        self.assertIsNone(job['brief'])
        brief = self.lab.execute(OperationCall('prepare', self.policy.s['pending']['args'])).data
        return job['request'], brief

    def test_model_calls_run_only_through_the_host_in_every_authored_mode(self):
        """The Lab decodes nothing itself: every model call is a Host call that the Lab's transport serves."""
        served, direct = _ServedEngine.generate, []
        completion = MetaRSILab._policy_completion

        def watched(lab, candidate, messages, round_number):
            direct.append(messages)
            return completion(lab, candidate, messages, round_number)

        def through_host(engine, request):
            calls = len(direct)
            response = served(engine, request)
            del direct[calls:]  # served for a Host call
            return response

        scripts = {False: TRAIN_THEN_HARNESS, True: [
            ('route', loop._routed('harness')), ('diagnose:harness', _valid_diagnosis), ('domain:harness', {
                'candidates': [GUIDANCE]}), STOP, KEEP]}
        for paper_kernel, script in scripts.items():
            with (self.subTest(paper_kernel=paper_kernel), patch.object(MetaRSILab, '_policy_completion', watched),
                  patch.object(_ServedEngine, 'generate', through_host)):
                with self.start(script, paper_kernel=paper_kernel) as app:
                    self.assertEqual(app.run(wait_for_jobs=True).status, 'finished')
                    report = app.controller_report()
                self.assertFalse(self.actor.script)
                self.assertEqual(direct, [])
                self.assertEqual(len(_journal(self.root)), len(self.actor.requests))
                self.assertTrue(report['authored_calls'])

    def test_each_authored_proposal_costs_one_more_decision_step_and_its_calls_count_as_model_calls(self):
        with self.start(TRAIN_THEN_HARNESS) as app:
            result = app.run(wait_for_jobs=True)
            operations = [name for name, _ in loop._operations(app)]
            report = app.controller_report()
        # Measured: 14 decision steps and 3 Host model calls (the decisions) when `propose` decoded inside the Lab;
        # now one `prepare` per proposal (3) and the 3 authored proposal requests are Host model calls too.
        self.assertEqual(operations, [
            'math.seed', 'math.evaluate', 'math.diagnose', 'math.prepare', 'math.propose', 'math.prepare',
            'math.propose', 'math.evaluate', 'math.evaluate', 'math.diagnose', 'host.admit_model', 'math.prepare',
            'math.propose', 'math.evaluate', 'math.evaluate', 'math.select'])
        self.assertEqual(result.decision_steps, len(operations) + 1)  # and the final `finish`
        self.assertEqual(result.decision_steps, 17)
        self.assertEqual((len(report['policy_decisions']), len(report['authored_calls']), len(_journal(self.root))),
                         (3, 3, 6))
        # The authored calls' time enters the term's cost ledger as model calls of the `author` phase.
        costs = report['terms'][0]['task_operation_costs']
        self.assertEqual(sum(row.get('phase') == 'author' for row in costs), 3)

    def test_durable_resume_after_prepare_authors_once_and_keeps_the_candidates(self):
        with self.start(TRAIN_THEN_HARNESS) as app:
            self.assertEqual(app.run(wait_for_jobs=True).status, 'finished')
            uninterrupted = app.controller_report()
        with self.start(TRAIN_THEN_HARNESS, durable=True) as app:
            # seed, baseline, diagnose, prepare data, propose data, prepare model: the Model brief is not read yet.
            self.assertEqual(app.run(wait_for_jobs=True, max_decision_steps=6).status, 'step_limit')
            self.assertEqual((self.policy.s['pending']['name'], self.policy.s['authoring']['request']['operator']),
                             ('math.prepare', 'model'))
            self.assertEqual([row['operator'] for row in self.policy.s['authoring_log']], ['data'])
        with self.open(Application.resume(self.root, modules=Registry().build(self.selection))) as app:
            self.assertEqual(app.run(wait_for_jobs=True).status, 'finished')
            resumed = app.controller_report()
        self.assertFalse(self.actor.script)
        self.assertEqual([row['candidate'] for row in resumed['attempts']],
                         [row['candidate'] for row in uninterrupted['attempts']])
        self.assertEqual(resumed['selected'], uninterrupted['selected'])
        # One record per binding, the same bindings as without the interruption, and one Host call each.
        log = resumed['authored_calls']
        self.assertEqual([(row['operator'], row['binding'], row['response_sha256']) for row in log],
                         [(row['operator'], row['binding'], row['response_sha256'])
                          for row in uninterrupted['authored_calls']])
        self.assertEqual(len({row['binding'] for row in log}), 3)
        requests = {row['request_sha256'] for row in log}
        self.assertEqual(sum(digest(row['request']['messages']) in requests for row in _journal(self.root)), 3)

    def test_a_reply_the_lab_already_holds_wins_and_the_record_adopts_it(self):
        with self.start([('route', loop._routed('harness')), ('domain:harness', GUIDANCE), STOP, KEEP]) as app:
            request, brief = self.stop_after_prepare(app, 4)  # seed, baseline, diagnose, prepare harness
            # An earlier decide() for this same request, whose checkpoint was lost, had a different reply
            # published: the Lab stored it write-once and made the proposal from it.
            messages = authoring.domain_messages(brief, request)
            binding = authoring.domain_binding(request, brief['train_protocol_id'], messages)
            earlier = json.dumps(EARLIER)
            self.lab.execute(OperationCall('propose', {**request, 'prepare_id': brief['prepare_id'], 'authored': {
                binding: {'kind': 'proposal', 'response': earlier}}}))
            self.assertEqual(app.run(wait_for_jobs=True).status, 'finished')
            report = app.controller_report()
        self.assertFalse(self.actor.script)
        record, = report['authored_calls']
        self.assertEqual((record['binding'], record['stored']), (binding, True))
        self.assertEqual((record['response_sha256'], record['superseded_response_sha256']),
                         (digest(earlier), digest(json.dumps(GUIDANCE))))
        attempt, = report['attempts']
        saved = json.loads((self.root / 'meta-rsi' / f"{attempt['candidate']}.json").read_bytes())
        self.assertEqual(saved['harness']['guidance'], EARLIER['guidance'])

    def test_a_superseded_diagnosis_leaves_the_proposal_unused_and_the_run_continues(self):
        script = [('route', loop._routed('harness')), ('diagnose:harness', _valid_diagnosis),
                  ('domain:harness', {'candidates': [GUIDANCE]}), STOP, KEEP]
        with self.start(script, paper_kernel=True) as app:
            request, brief = self.stop_after_prepare(app, 4)  # seed, baseline, diagnose, prepare harness
            # The stored diagnosis of the earlier attempt did not parse, so the Lab asked for no proposal.
            replies = {}
            for shard in brief['shards']:
                messages = authoring.diagnosis_messages(brief, request, shard['view'])
                replies[authoring.diagnosis_binding(messages, request['round'])] = {
                    'kind': 'diagnosis', 'response': 'no diagnosis'}
            self.lab.execute(OperationCall('propose', {**request, 'prepare_id': brief['prepare_id'],
                                                       'authored': replies}))
            self.assertEqual(app.run(wait_for_jobs=True).status, 'finished')
            report = app.controller_report()
        self.assertFalse(self.actor.script)
        diagnosis, proposal = report['authored_calls']
        self.assertEqual((diagnosis['kind'], diagnosis['stored'], diagnosis['response_sha256']),
                         ('diagnosis', True, digest('no diagnosis')))
        self.assertIn('superseded_response_sha256', diagnosis)
        self.assertEqual((proposal['kind'], proposal['stored']), ('proposal', False))
        attempt, = report['attempts']
        self.assertEqual((attempt['candidate'], attempt['reason']), (None, 'no_harness_candidate_survived_replay'))

    def test_an_unused_reply_is_accepted_only_where_the_controller_expected_it(self):
        with self.start(TRAIN_THEN_HARNESS) as app:
            self.assertEqual(app.run(wait_for_jobs=True).status, 'finished')
        policy, binding, prepare_id = self.policy, '1' * 64, '2' * 64
        # The Lab's report for a proposal that never asked for the reply it was sent.
        receipt = SimpleNamespace(status=ExecutionStatus.COMPLETED, data={
            'prepare_id': prepare_id, 'authored_sha256': {}, 'authored_superseded': [], 'authored_unused': [binding]})
        for optional in (False, True):
            with self.subTest(optional=optional):
                policy.s['authoring'] = {'request': {}, 'brief': {'prepare_id': prepare_id},
                                         'replies': {binding: {'kind': 'proposal', 'response': '{}'}},
                                         'optional': [binding] if optional else []}
                policy.s['authoring_log'] = [{'prepare_id': prepare_id, 'binding': binding,
                                              'response_sha256': digest('{}')}]
                if optional:
                    # E.g. a Data proposal when verified recoveries could fill the remaining capacity first.
                    policy._settle_authoring(receipt)
                    self.assertEqual(policy.s['authoring_log'][0]['stored'], False)
                else:
                    with self.assertRaisesRegex(ValueError, 'did not use an authored reply it requires'):
                        policy._settle_authoring(receipt)
                self.assertIsNone(policy.s['authoring'])

    def test_a_second_record_for_one_binding_is_refused(self):
        with self.start([('route', loop._routed('harness')), STOP, KEEP]) as app:
            request, brief = self.stop_after_prepare(app, 4)
            messages = authoring.domain_messages(brief, request)
            binding = authoring.domain_binding(request, brief['train_protocol_id'], messages)
            # As if the Controller had read the brief, while its log already held a record for that binding.
            self.policy.s['authoring']['brief'] = brief
            self.policy.s['authoring_log'].append({'prepare_id': brief['prepare_id'], 'binding': binding})
            with self.assertRaisesRegex(ValueError, 'already recorded an authored reply for this binding'):
                self.policy._author()
        self.assertEqual([kind for kind, *_ in self.actor.requests], ['route'])  # No second call was made.

    def test_cli_runs_emitted_model_driven_and_paper_configs_through_authored_proposals(self):
        from rsicomposer import cli
        scripts = {False: [('route', loop._program(('data', 'Collect on fresh train failures.'),
                                                   ('harness', 'Propose solving guidance.'))),
                           ('domain:data', {'tasks': []}), ('domain:harness', GUIDANCE), STOP, KEEP],
                   True: [('route', loop._routed('harness')), ('diagnose:harness', _valid_diagnosis),
                          ('domain:harness', {'candidates': [GUIDANCE]}), STOP, KEEP]}
        for paper_kernel, script in scripts.items():
            with self.subTest(paper_kernel=paper_kernel), TemporaryDirectory() as directory:
                run, path = Path(directory) / 'run', Path(directory) / 'launch.json'
                path.write_text(json.dumps(model_config(run, paper_kernel=paper_kernel)))
                self.actor = actor = self.scripted(script)
                with (patch.object(sys, 'argv', ['rsicomposer', 'run', '--config', str(path), '--no-monitor']),
                      redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
                    cli.main()
                result = json.loads((run / 'result.json').read_text())
                report = result['controller_report']
                self.assertEqual((result['status'], report['status']), ('finished', 'done'))
                self.assertFalse(actor.script)
                self.assertTrue(report['authored_calls'] and all(row['stored'] for row in report['authored_calls']))
                self.assertEqual(len(_journal(run)), len(report['policy_decisions']) + len(report['authored_calls']))


class RuleBasedModeTests(unittest.TestCase):
    def test_rule_based_mode_still_sends_one_bare_propose_per_proposal(self):
        from verification import test_meta_rsi

        def customize(method):
            method['controller']['meta_targets'] = []
        with TemporaryDirectory() as temp:
            config, modules = test_meta_rsi.launch(Path(temp) / 'run', customize)
            with Application(config, modules=modules) as app:
                self.assertEqual(app.run(wait_for_jobs=True).status, 'finished')
                operations = loop._operations(app)
        proposals = [args for name, args in operations if name == 'math.propose']
        self.assertEqual(len(proposals), 4)
        self.assertTrue(all(set(args) == {'parent', 'operator', 'round', 'profile'} for args in proposals))
        self.assertNotIn('math.prepare', [name for name, _ in operations])


if __name__ == '__main__':
    unittest.main()
