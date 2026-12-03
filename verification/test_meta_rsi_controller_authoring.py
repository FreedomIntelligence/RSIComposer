"""MetaRSI proposal authoring by the model-driven Controller: `prepare`, its own model calls, then `propose`."""
from contextlib import redirect_stderr, redirect_stdout
import io
from itertools import count
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsicomposer.api import Application, ExecutionStatus, OperationCall, Registry
from rsicomposer.algorithms import meta_rsi
from rsicomposer.algorithms.meta_rsi import aime_synthesis, authoring, harness_search
from rsicomposer.algorithms.meta_rsi.aime_domain_policy import materialize_authored
from rsicomposer.algorithms.meta_rsi.engine import FixtureEngine, digest
from rsicomposer.algorithms.meta_rsi.lab import MetaRSILab, _ServedEngine
from rsicomposer.algorithms.meta_rsi.model_controller import MAX_GATES
from verification import test_meta_rsi_model_loop as loop
from verification.test_meta_rsi_decision_model import KEEP, TRAIN_THEN_HARNESS
from verification.test_meta_rsi_model_config import model_config
from verification.test_paper_data_contract import GEOMETRY


GUIDANCE = {'instruction': 'compact', 'exemplars': [], 'guidance': 'Check the sign of each intermediate result.'}
EARLIER = {'instruction': 'compact', 'exemplars': [], 'guidance': 'Recheck every carried digit once.'}
STOP = ('route', {'action': 'stop'})
SOLVE = FixtureEngine.generate  # The real fixture solver, captured before any test patches the engine.


def _valid_diagnosis(request):
    return {'request_sha256': request['request_sha256'], 'hypotheses': [], 'protected_checks': request['protected_checks']}


# Paper Data: an authored draft whose claimed answer the blind anchors contradict, repaired once by its author.
BAD = {**GEOMETRY, 'claimed_answer': 55}
REPAIR = {key: GEOMETRY[key] for key in ('claimed_answer', 'derivation')}
WITNESS = r'Double count the vertex incidences. \boxed{54}'
FAILED = 'Compute 3 * 7.'  # The one train original the blind solve misses.
TRAIN = {json.loads(line)['prompt'] for line in (loop.PRESET.parent / 'data/train.jsonl').read_text().splitlines()}
APPROVE = dict.fromkeys(('self_contained', 'unambiguous', 'gold_correct', 'derivation_consistent'), True)
PAPER_DATA = [('route', loop._routed('data')), ('diagnose:data', _valid_diagnosis), ('domain:data', {'tasks': [BAD]}),
              STOP, KEEP]
# Paper Data, then a Model portfolio of two recipes trained on it.
DATA_THEN_MODEL = [('route', loop.DATA_MODEL), ('diagnose:data', _valid_diagnosis), ('domain:data', {'tasks': []}),
                   ('diagnose:model', _valid_diagnosis), ('domain:model', {'candidates': [
                       loop.MODEL_PROPOSAL, {'learning_rate_scale': 'base'}]}), STOP, KEEP]


class _PaperDataModel(loop._ScriptedModel):
    """Scripted decisions, diagnosis and proposal; semantic reviews and revisions answered by request content.

    Every train original is solved with a worked line (so each recovery needs a semantic review) except FAILED.
    The authored statement's blind draws agree on WITNESS while the released greedy presolve misses it."""

    def __init__(self, test, script, *, reject=(), revision=REPAIR):
        super().__init__(test, script, reject_questions=())
        self.reject, self.revision = set(reject), revision
        self.statement = materialize_authored(BAD)[0].prompt

    def complete(self, engine, rows, count, **options):
        if rows[0]['question'] == '':
            request = json.JSONDecoder().raw_decode(rows[0]['prompt'][-1]['content'])[0]
            if 'draft' not in request and 'revise_train_draft' not in request:
                return super().complete(engine, rows, count, **options)
            kind = 'review' if 'draft' in request else 'revision'
            reply = json.dumps({**APPROVE, 'derivation_consistent': request['problem'] not in self.reject}
                               if kind == 'review' else self.revision)
            self.requests.append((kind, request, '', options['model']['checkpoint'], reply))
            return [[reply]]
        out = []
        for row in rows:
            if row['question'] == self.statement:
                out.append([WITNESS if options['sample'] else r'\boxed{998}'] * count)
            elif row['question'] == FAILED:
                out.append(['No verified answer.'] * count)
            elif row['question'] in TRAIN:
                a, op, b = row['question'].removeprefix('Compute ').rstrip('.').split()
                answer = {'+': int(a) + int(b), '-': int(a) - int(b), '*': int(a) * int(b)}[op]
                out.append([f'Work it out. \\boxed{{{answer}}}'] * count)
            else:
                out.extend(SOLVE(engine, [row], count, **options))
        return out


def _journal(root):
    accounts = root / 'model_accounts'
    return [json.loads(line) for account in accounts.iterdir()
            for line in (account / 'model_requests.jsonl').read_text().splitlines()] if accounts.exists() else []


class _Campaigns:
    def setUp(self):
        # Each campaign replaces the scripted model; the engine reaches whichever is current.
        self.actor = None
        self.enterContext(patch.object(FixtureEngine, 'generate', autospec=True,
                                       side_effect=lambda *args, **options: self.actor.complete(*args, **options)))

    def start(self, script, *, durable=False, actor=None, **options):
        """A model-driven campaign whose model replies are scripted at the engine; everything else is real."""
        self.root = Path(self.enterContext(TemporaryDirectory())) / 'run'
        self.config, self.selection = loop._configuration(self.root, terms=1, **options)
        self.actor = actor(self, script) if actor is not None else self.scripted(script)
        return self.open(Application(self.config, modules=Registry().build(self.selection), durable=durable))

    def paper_data(self, script=PAPER_DATA, *, durable=False, **options):
        """A paper-kernel campaign whose Data proposal reviews its recoveries and gates an authored draft."""
        self.enterContext(patch.object(aime_synthesis, 'check_arithmetic_target', return_value=None))
        return self.start(script, durable=durable, paper_kernel=True,
                          actor=lambda test, script: _PaperDataModel(test, script, **options))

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


DATA_THEN_MODEL = [('route', loop.DATA_MODEL), ('diagnose:data', _valid_diagnosis), ('domain:data', {'tasks': []}),
                   ('diagnose:model', _valid_diagnosis), ('domain:model', {'candidates': [
                       loop.MODEL_PROPOSAL, {'learning_rate_scale': 'base'}]}), STOP, KEEP]
HARNESS_SHARD = [('route', loop._routed('harness')), ('diagnose:harness', _valid_diagnosis), ('domain:harness', {
    'candidates': [GUIDANCE, {'instruction': 'detailed', 'exemplars': [], 'guidance': 'Recheck arithmetic signs.'}]}),
    STOP, KEEP]


class ControllerAuthoringTests(_Campaigns, unittest.TestCase):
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

        scripts = {'model': TRAIN_THEN_HARNESS, 'paper harness': [
            ('route', loop._routed('harness')), ('diagnose:harness', _valid_diagnosis), ('domain:harness', {
                'candidates': [GUIDANCE]}), STOP, KEEP], 'paper data and model': [
            ('route', loop.DATA_MODEL), ('diagnose:data', _valid_diagnosis), ('domain:data', {'tasks': []}),
            ('diagnose:model', _valid_diagnosis), ('domain:model', {'candidates': [loop.MODEL_PROPOSAL]}), STOP, KEEP],
            'paper data': PAPER_DATA}
        for mode, script in scripts.items():
            with (self.subTest(mode=mode), patch.object(MetaRSILab, '_policy_completion', watched),
                  patch.object(_ServedEngine, 'generate', through_host)):
                with (self.paper_data() if mode == 'paper data' else
                      self.start(script, paper_kernel=mode != 'model')) as app:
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
            # The stored diagnosis of the earlier attempt did not parse, so the Lab asked for no proposal. A paper
            # Harness proposal stores its replies at `gate_authored`, before its screen (step 2c): that gate ran
            # for the earlier attempt, whose checkpoint was lost.
            search = harness_search.plan(brief, request, scores={}, origins={})
            replies = {}
            for shard in search['shards']:
                messages = authoring.diagnosis_messages(brief, request, shard['view'])
                replies[authoring.diagnosis_binding(messages, request['round'])] = {
                    'kind': 'diagnosis', 'response': 'no diagnosis'}
            self.lab.execute(OperationCall('gate_authored', {
                **request, 'prepare_id': brief['prepare_id'], 'authored': replies,
                'shards': [{key: shard[key] for key in ('cause', 'indices', 'removable_entries')}
                           for shard in search['shards']]}))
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

    def interrupted(self, script, pending, check):
        """Run a paper campaign durably until the operation `pending` picks was sent, check the Controller's state
        there, resume, and compare with the uninterrupted run."""
        with self.start(script, paper_kernel=True) as app:
            self.assertEqual(app.run(wait_for_jobs=True).status, 'finished')
            uninterrupted = app.controller_report()
            operations = loop._operations(app)
        steps = pending(operations) + 1
        with self.start(script, paper_kernel=True, durable=True) as app:
            self.assertEqual(app.run(wait_for_jobs=True, max_decision_steps=steps).status, 'step_limit')
            check(self.policy.s)
        with self.open(Application.resume(self.root, modules=Registry().build(self.selection))) as app:
            self.assertEqual(app.run(wait_for_jobs=True).status, 'finished')
            resumed = app.controller_report()
        self.assertFalse(self.actor.script)
        self.assertEqual([(row['candidate'], row['transition']) for row in resumed['attempts']],
                         [(row['candidate'], row['transition']) for row in uninterrupted['attempts']])
        self.assertEqual(resumed['selected'], uninterrupted['selected'])
        # Nothing was authored twice: one Host call per decision and authored reply, before or after resuming.
        self.assertEqual(len(_journal(self.root)), len(resumed['policy_decisions']) + len(resumed['authored_calls']))
        self.assertEqual([(row['binding'], row['response_sha256']) for row in resumed['authored_calls']],
                         [(row['binding'], row['response_sha256']) for row in uninterrupted['authored_calls']])
        return resumed

    def test_durable_resume_after_shard_evaluations_keeps_the_harness_choice(self):
        def last_shard_evaluation(operations):
            return max(index for index, (name, args) in enumerate(operations)
                       if name == 'math.evaluate' and args['indices'] is not None)

        def check(s):
            # Both shard evaluations ran; the second receipt is not consumed yet. Shards and facts are durable.
            self.assertEqual((s['pending']['name'], s['pending']['phase']), ('math.evaluate', 'screen'))
            self.assertIsNotNone(s['pending']['args']['indices'])
            job = s['authoring']
            self.assertEqual(len(job['facts']['evaluations']), 1)
            self.assertEqual(len(job['facts']['registered']), 2)
            self.assertEqual(len(job['search']['shards']), 1)

        resumed = self.interrupted(HARNESS_SHARD, last_shard_evaluation, check)
        attempt, = resumed['attempts']
        self.assertEqual(attempt['transition']['candidate_screen']['selected_index'], 0)

    def test_durable_resume_during_a_recipe_screen_keeps_the_chosen_fit(self):
        def first_derive(operations):
            return [name for name, _ in operations].index('math.derive')

        def check(s):
            self.assertEqual((s['pending']['name'], s['authoring']['request']['operator']), ('math.derive', 'model'))
            self.assertEqual(s['authoring']['facts']['derived'], {})
            self.assertEqual(len(s['authoring']['gated']['portfolio']), 2)

        resumed = self.interrupted(DATA_THEN_MODEL, first_derive, check)
        self.assertEqual(resumed['attempts'][-1]['transition']['candidate_screen']['selected_index'], 0)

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
        scripts = [(False, [('route', loop._program(('data', 'Collect on fresh train failures.'),
                                                    ('harness', 'Propose solving guidance.'))),
                            ('domain:data', {'tasks': []}), ('domain:harness', GUIDANCE), STOP, KEEP]),
                   (True, [('route', loop._routed('harness')), ('diagnose:harness', _valid_diagnosis),
                           ('domain:harness', {'candidates': [GUIDANCE]}), STOP, KEEP]),
                   (True, [('route', loop._routed('data')), ('diagnose:data', _valid_diagnosis),
                           ('domain:data', {'tasks': []}), STOP, KEEP]),
                   # Step 2c: a paper Model portfolio derived, screened and chosen by the Controller.
                   (True, DATA_THEN_MODEL)]
        for paper_kernel, script in scripts:
            with self.subTest(paper_kernel=paper_kernel, first=script[0][1]), TemporaryDirectory() as directory:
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


class PaperDataAuthoringTests(_Campaigns, unittest.TestCase):
    """The paper kernel's Data proposal, authored by the Controller: reviews, diagnosis, proposal, gate loop."""

    def kinds(self, report):
        return [row['kind'] for row in report['authored_calls']]

    def data_operations(self, app):
        return [name for name, args in loop._operations(app)
                if name in ('math.prepare', 'math.gate_authored', 'math.propose')]

    def test_paper_data_is_authored_end_to_end_with_one_revision(self):
        with self.paper_data() as app:
            result = app.run(wait_for_jobs=True)
            report = app.controller_report()
            operations = loop._operations(app)
        self.assertEqual((result.status, report['status']), ('finished', 'done'))
        self.assertFalse(self.actor.script)
        # Two reviewed recoveries, the diagnosis and the proposal; then one gate report per step of the draft:
        # it needs a revision, the revised draft needs a review, and the approved draft is admitted.
        self.assertEqual(self.kinds(report), ['quality', 'quality', 'diagnosis', 'proposal', 'revision', 'quality'])
        lab = [name for name, _ in operations if name in ('math.prepare', 'math.gate_authored', 'math.propose')]
        self.assertEqual(lab, ['math.prepare', *['math.gate_authored'] * 3, 'math.propose'])
        propose, = [args for name, args in operations if name == 'math.propose']
        self.assertEqual(set(propose['authored']), {row['binding'] for row in report['authored_calls']})
        self.assertTrue(all(row['stored'] for row in report['authored_calls']))
        # Every scripted reply (decisions, reviews, diagnosis, proposal, revision) is one Host-journaled call.
        journal = _journal(self.root)
        self.assertEqual(len(journal), len(self.actor.requests))
        self.assertEqual(len(journal), len(report['policy_decisions']) + len(report['authored_calls']))
        self.assertLessEqual({row['request_sha256'] for row in report['authored_calls']},
                             {digest(row['request']['messages']) for row in journal})
        data, = report['attempts']
        synthesis = data['transition']['synthesis']
        admitted, = synthesis['admitted']
        self.assertEqual((admitted['revision_count'], admitted['first_draft_sha256']), (1, digest(BAD)))
        self.assertEqual(synthesis['verified_original_recoveries'], 2)
        self.assertEqual(data['stage_disposition'], 'not_consumed_before_release')
        # The revision request is exactly the draft; no review shows a reference label.
        revision, = [request for kind, request, *_ in self.actor.requests if kind == 'revision']
        self.assertEqual(revision, {'revise_train_draft': BAD})

    def test_paper_data_proposal_is_not_requested_when_recoveries_fill_capacity(self):
        # Two reviewed recoveries fill the remaining capacity: the Lab asks for no diagnosis or proposal, and the
        # Controller knows it from the brief's recovery admission facts and its own review verdicts.
        with self.paper_data([('route', loop._routed('data')), STOP, KEEP]) as app:
            self.lab._capacity = 2
            self.assertEqual(app.run(wait_for_jobs=True).status, 'finished')
            report = app.controller_report()
            operations = self.data_operations(app)
        self.assertFalse(self.actor.script)
        self.assertEqual(self.kinds(report), ['quality', 'quality'])
        self.assertEqual(operations, ['math.prepare', 'math.propose'])
        self.assertTrue(all(row['stored'] for row in report['authored_calls']))
        data, = report['attempts']
        self.assertEqual((data['data_count'], data['transition']['synthesis']['verified_original_recoveries']), (2, 2))
        self.assertNotIn('actor', data['transition']['synthesis'])
        # A review that rejects leaves one slot: now the Lab asks for both, and the Controller authors them.
        with self.paper_data([('route', loop._routed('data')), ('diagnose:data', _valid_diagnosis),
                              ('domain:data', {'tasks': []}), STOP, KEEP], reject=('Compute 2 + 4.',)) as app:
            self.lab._capacity = 2
            self.assertEqual(app.run(wait_for_jobs=True).status, 'finished')
            report = app.controller_report()
        self.assertFalse(self.actor.script)
        self.assertEqual(self.kinds(report), ['quality', 'quality', 'diagnosis', 'proposal'])
        self.assertTrue(all(row['stored'] for row in report['authored_calls']))
        self.assertEqual(report['attempts'][0]['transition']['synthesis']['verified_original_recoveries'], 1)

    def test_a_lab_that_never_settles_its_drafts_stops_at_the_gate_bound(self):
        fresh = count()

        def never_settles(lab, candidate, blind, released, spec, round_number, report=None):
            if report is not None:  # Every report asks for the review of a draft it never named before.
                report.update(stage='needs_review', review_item=lab._review_item({
                    'problem': f'Draft {next(fresh)}.', 'draft': r'Work. \boxed{1}', 'blind': r'\boxed{1}'}))

        with patch.object(MetaRSILab, '_gate_authored', never_settles), self.paper_data() as app:
            with self.assertRaisesRegex(ValueError, f'did not settle the authored drafts within {MAX_GATES} reports'):
                app.run(wait_for_jobs=True)
            gates = self.data_operations(app).count('math.gate_authored')
        self.assertEqual(gates, MAX_GATES)
        self.assertEqual(next(fresh), MAX_GATES)  # The last report was not answered.

    def test_decision_steps_and_host_model_calls_of_paper_kernel_runs(self):
        # Measured with the same scripted model on the previous revision (0ab2f2d), where the Lab decoded paper
        # Data inside `propose`: Data with two reviewed recoveries and one revised draft took 7 decision steps and
        # 3 Host model calls (the decisions); Data then a Model portfolio took 14 steps and 5 calls. Both gave the
        # same candidate ids as now. Now Data costs `prepare` and one step per gate report, and each review,
        # diagnosis, proposal and revision is a Host model call of the Controller.
        # The Model portfolio is screened by the Controller: its replies are stored by one gate report, each recipe
        # is derived and each fit evaluated on the whole search split, and the chosen fit needs no second search
        # evaluation. The release rule is the Controller's and costs no step: Data then Model takes 18 steps
        # (15 on db9fdd3, 19 with a Lab `compare` per validated candidate) with the same 9 model calls and the
        # same candidates and transitions; Data alone validates no candidate.
        for name, script, steps, calls, lab in (
                ('data', PAPER_DATA, 11, 9, ['math.prepare', *['math.gate_authored'] * 3, 'math.propose']),
                ('data then model', DATA_THEN_MODEL, 18, 9, ['math.prepare', 'math.propose', 'math.prepare',
                                                             'math.gate_authored', 'math.propose'])):
            with self.subTest(run=name), self.paper_data(script) as app:
                result = app.run(wait_for_jobs=True)
                report = app.controller_report()
                operations = self.data_operations(app)
                self.assertFalse(self.actor.script)
                self.assertEqual((result.status, result.decision_steps, len(_journal(self.root))), ('finished', steps, calls))
                self.assertEqual(len(report['policy_decisions']) + len(report['authored_calls']), calls)
                self.assertEqual(operations, lab)

    def resumed(self, pending, nth, script=PAPER_DATA):
        """Run a paper Data campaign durably until the nth `pending` operation was sent, then resume it."""
        with self.paper_data(script) as app:
            self.assertEqual(app.run(wait_for_jobs=True).status, 'finished')
            uninterrupted = app.controller_report()
            names = [name for name, _ in loop._operations(app)]
        steps = [index for index, name in enumerate(names) if name == pending][nth] + 1
        with self.paper_data(script, durable=True) as app:
            self.assertEqual(app.run(wait_for_jobs=True, max_decision_steps=steps).status, 'step_limit')
            self.assertEqual(self.policy.s['pending']['name'], pending)
            before = len(self.policy.s['authoring_log'])
            self.interrupted = self.policy.state()
        with self.open(Application.resume(self.root, modules=Registry().build(self.selection))) as app:
            self.assertEqual(app.run(wait_for_jobs=True).status, 'finished')
            resumed = app.controller_report()
        self.assertFalse(self.actor.script)
        self.assertEqual([row['candidate'] for row in resumed['attempts']],
                         [row['candidate'] for row in uninterrupted['attempts']])
        self.assertEqual([term['term_release'] for term in resumed['terms']],
                         [term['term_release'] for term in uninterrupted['terms']])
        self.assertEqual([(row['binding'], row['response_sha256'], row['stored']) for row in resumed['authored_calls']],
                         [(row['binding'], row['response_sha256'], row['stored'])
                          for row in uninterrupted['authored_calls']])
        # Each authored request was one Host call, before or after the interruption.
        requests = {row['request_sha256'] for row in resumed['authored_calls']}
        self.assertEqual(sum(digest(row['request']['messages']) in requests for row in _journal(self.root)),
                         len(resumed['authored_calls']))
        return before

    def test_durable_resume_after_prepare_keeps_the_data_candidate(self):
        self.assertEqual(self.resumed('math.prepare', 0), 0)

    def test_durable_resume_after_a_gate_report_keeps_the_data_candidate(self):
        # Interrupted while the second report is pending: reviews, diagnosis, proposal and revision are authored.
        self.assertEqual(self.resumed('math.gate_authored', 1), 5)

    def test_durable_resume_with_the_term_verdict_pending_keeps_the_release(self):
        # Interrupted while the term release is pending: the frozen outcome vectors of the seed and the trained
        # candidate are checkpointed Controller state, and the pending `select` carries the Controller's verdict.
        self.resumed('math.select', 0, DATA_THEN_MODEL)
        state = self.interrupted
        verdict = state['pending']['args']['verdict']
        self.assertEqual(set(state['paired']), {verdict['start'], verdict['working_end']})
        self.assertEqual((verdict['decision'], state['pending']['args']['candidate']),
                         ('released', verdict['working_end']))


class RuleBasedModeTests(unittest.TestCase):
    def test_rule_based_mode_still_sends_one_bare_propose_per_proposal(self):
        from verification import test_meta_rsi

        def customize(method):
            method['controller']['meta_targets'] = []
        with TemporaryDirectory() as temp:
            config, modules = test_meta_rsi.launch(Path(temp) / 'run', customize)
            # The rule-based Lab never calls a model to author anything.
            with (patch.object(MetaRSILab, '_policy_completion', side_effect=AssertionError('decoded')),
                  Application(config, modules=modules) as app):
                self.assertEqual(app.run(wait_for_jobs=True).status, 'finished')
                operations = loop._operations(app)
                names = {spec.name for spec in app.assembly.lab_execution._labs['math'].describe()}
        self.assertFalse(names & {'prepare', 'gate_authored'})
        proposals = [args for name, args in operations if name == 'math.propose']
        self.assertEqual(len(proposals), 4)
        self.assertTrue(all(set(args) == {'parent', 'operator', 'round', 'profile'} for args in proposals))
        self.assertNotIn('math.prepare', [name for name, _ in operations])


class VersionTests(unittest.TestCase):
    def test_metarsi_definitions_are_version_6(self):
        # Version 6: the Controller applies the paired release rule to the outcome vectors of validation receipts,
        # and a paper `select` carries its term verdict, which the Lab checks against its frozen measurements.
        # Version 5: the Lab declares artifact-search/v1 (`register`, `evaluate(candidate_id, split, indices)`), a
        # paper Harness or Model proposal is screened by the Controller (`derive`, a `gate_authored` report, and a
        # `propose` naming its choice), and a rule-mode exemplar replay travels in `propose`. Version 4: paper Data
        # is authored by the Controller (`gate_authored`) and a model-driven `propose` carries its replies.
        self.assertEqual(meta_rsi.VERSION, '6')
        catalog = Registry().describe()
        self.assertEqual({catalog[kind][name]['version'] for kind, name in (
            ('labs', 'meta_rsi'), ('methods', 'meta_rsi'), ('controllers', 'meta_rsi'),
            ('controllers', 'meta_rsi_model'))}, {'6'})


if __name__ == '__main__':
    unittest.main()
