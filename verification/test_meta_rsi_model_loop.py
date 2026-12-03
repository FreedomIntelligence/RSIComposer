"""CPU Host integration for the model-authored MetaRSI campaign."""
from collections import deque
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsicomposer.api import Application, ApplicationConfig, Registry
from rsicomposer.algorithms.meta_rsi.aime_run_config import decision_model_config
from rsicomposer.algorithms.meta_rsi.engine import FixtureEngine, digest, read_checkpoint
from rsicomposer.algorithms.meta_rsi.controller import NAME
from rsicomposer.algorithms.meta_rsi.model_policy import PolicyRequest
from rsicomposer.runtime.storage.codec import decode


PRESET = (Path(__file__).resolve().parents[1]
          / 'src/rsicomposer/algorithms/meta_rsi/configs/cpu/aime_campaign.json')
ADVICE = 'Favor the lower learning rate when training on sparse verified examples.'
MODEL_PROPOSAL = {'learning_rate_scale': 'half'}
SCHEDULE_PATCH = {'operator_budget': 2, 'order': ['harness', 'model', 'data']}


def _configuration(root, *, terms, sealed=False, paper_kernel=False, base_model=None):
    raw = json.loads(PRESET.read_text())
    selection = raw.pop('framework')
    method = selection['method']
    method['name'] = NAME
    opts = method['config']
    opts['controller'] = {'steps': 3, 'warmup': 0, 'campaign': {
        **opts['controller']['campaign'], 'terms': terms}}
    lab = opts['labs']['math']
    lab.update(manifest=str(PRESET.parent / 'data/manifest.json'), model_driven=True)
    if base_model is not None:
        lab.update(engine='transformers', base_model=str(base_model))
    if paper_kernel:
        lab['paper_kernel'] = {}
        opts['controller']['paper_kernel'] = True
    if not sealed:
        del lab['split_roles']['test']
    return ApplicationConfig.from_dict({**raw, **decision_model_config(lab), 'data_dir': str(root)},
                                       base_dir=PRESET.parent), selection


def _rewrite(**changes):
    def reply(request):
        operator = request.get('operator')
        prefix = f'operators.{operator}' if operator else 'scheduler'
        return {'action': request['role'], 'patch': changes, **({'operator': operator} if operator else {}),
                'diff': [{'path': f'{prefix}.{key}', 'before': request['current'][key], 'after': value}
                         for key, value in sorted(changes.items())]}
    return reply


def _routed(operator):
    return {'action': 'route', 'operator': operator}


def _program(*operators):
    return {'action': 'program', 'steps': [{'operator': operator, 'purpose': purpose}
            for operator, purpose in operators]}


DATA_MODEL = _program(('data', 'Refresh the verified training set.'), ('model', 'Fit on that exact refresh.'))


class _ScriptedModel:
    """Substitute only policy text; ordinary fixture solving and fitting remain real Lab paths."""
    def __init__(self, assertions, script, *, reject_questions, synthetic=None, held=False):
        self.test = assertions
        self.script = deque(script)
        self.reject_questions = reject_questions
        self.requests = []
        self.synthetic = synthetic
        self.held = held
        self.blind_rounds = []
        self.generate = FixtureEngine.generate

    def complete(self, engine, rows, count, **options):
        if rows[0]['question'] != '':
            if self.synthetic is not None and all(row['question'] == self.synthetic.prompt for row in rows):
                if options['sample']:
                    self.blind_rounds.append(options['round_number'])
                    answer = int(self.synthetic.answer)
                    if self.held:
                        from rsicomposer.algorithms.meta_rsi.aime_curriculum import (
                            derive_subset_residue_certificate, render_subset_residue_completion, subset_residue_spec_from_id)
                        spec = subset_residue_spec_from_id(self.synthetic.id)
                        completion = render_subset_residue_completion(spec, derive_subset_residue_certificate(spec))
                        return [[completion] * count for _ in rows]
                    return [[f'Independent blind draw {options["round_number"]}. \\boxed{{{answer}}}'] * count
                            for _ in rows]
                held_result = f'\\boxed{{{int(self.synthetic.answer)}}}' if self.held else 'No held solution.'
                return [[held_result] * count for _ in rows]
            if all(row['question'] in self.reject_questions for row in rows):
                return [['No verified answer.'] * count for _ in rows]
            return self.generate(engine, rows, count, **options)
        self.test.assertEqual((len(rows), count, options['sample'], options['temperature']), (1, 1, False, 0.))
        messages = rows[0]['prompt']
        self.test.assertEqual([message['role'] for message in messages], ['system', 'user'])
        content = messages[1]['content']
        request, end = json.JSONDecoder().raw_decode(content)
        if 'role' in request:
            normal = PolicyRequest.from_wire(request).messages()
            self.test.assertTrue(messages[-1]['content'].startswith(normal[-1]['content']))
            self.test.assertTrue(messages[0]['content'].startswith(normal[0]['content']))
        if request.get('protocol') == 'meta-rsi/aime-diagnosis/v1':
            kind = f"diagnose:{request['operator']}"
        else:
            kind = request.get('role', f"domain:{request.get('operator')}")
        self.test.assertTrue(self.script, f'Unexpected model request: {kind}')
        expected_kind, result = self.script.popleft()
        self.test.assertEqual(kind, expected_kind)
        result = result(request) if callable(result) else result
        if request.get('protocol') == 'meta-rsi/original/v2' and isinstance(result, dict):
            if kind == 'route' and result['action'] in ('route', 'program'):
                steps = result.get('steps') or [{'operator': result['operator'], 'purpose': 'Run this operator.'}]
                result = {'action': 'program', 'stop_intent': result.get('stop_intent', 'replan'), 'steps': [
                    {'evidence_expectation': 'Fixed oracle outcome.', 'step_budget': 1, **step} for step in steps]}
            elif kind == 'route' and result['action'] == 'update_operator':
                result = {'attribution': 'Operator evidence supports a rewrite.', 'objective': 'Update proposal policy.',
                          'requested_surfaces': ['instruction', 'profile'], **result}
            elif kind in ('rewrite_operator', 'rewrite_scheduler'):
                result = {**result, 'contract_id': request['contract']['contract_id']}
                if result['action'] != 'keep':
                    result['modified_surfaces'] = sorted(result['patch'])
        raw = result if isinstance(result, str) else json.dumps(result)
        self.requests.append((kind, request, content[end:], options['model']['checkpoint'], raw))
        return [[raw]]


def _operations(app):
    requests = (decode(row.details['event'])['request']
                for row in app.experience.retrieve(kinds=('runtime_feedback',)))
    return [(request['name'], request['arguments']) for request in requests]


class ModelMetaRSILoopTests(unittest.TestCase):
    def _run(self, script, *, terms=1, reject_questions=(), synthetic=None, paper_kernel=False, held=False):
        root = Path(self.enterContext(TemporaryDirectory())) / 'run'
        config, selection = _configuration(root, terms=terms, paper_kernel=paper_kernel)
        actor = _ScriptedModel(self, script, reject_questions=reject_questions, synthetic=synthetic, held=held)
        with (patch.object(FixtureEngine, 'generate', autospec=True, side_effect=actor.complete),
              Application(config, modules=Registry().build(selection)) as app):
            result = app.run(wait_for_jobs=True)
            report = app.controller_report()
            operations = _operations(app)
            adoptions = [event for row in app.experience.retrieve(kinds=('controller_event',))
                         if (event := row.details['event'])['kind'] == 'controller_adopted']
        self.assertEqual((result.status, result.stop_reason, report['status']),
                         ('finished', 'researcher_finished', 'done'), report)
        self.assertFalse(actor.script, 'Campaign did not consume every expected model reply')
        self.assertTrue(report['simulated'])
        if synthetic is not None:
            self.assertEqual(len(set(actor.blind_rounds)), 1 if held else 2)
        self.assertFalse(any(event.get('phase') == 'host_finish' for event in result.events))
        ModelMetaRSILoopTests._check_authoring(self, root, operations, report, actor.requests,
                                               paper_kernel=paper_kernel)
        return root / 'meta-rsi', operations, report, actor.requests, adoptions

    def _check_authoring(self, root, operations, report, requests, *, paper_kernel):
        """Every proposal the Controller authors is `prepare`, then (paper kernel) its `gate_authored` reports
        and the screen of a Harness or Model proposal (`register`, `derive`, `evaluate`), then `propose` with the
        replies (and the screen's choice); every scripted reply is a Host-journaled call of the Controller (the
        Lab decodes no authored request)."""
        lab = [(name, args) for name, args in operations if name.startswith('math.')]
        authored = 0
        screening = ('math.register', 'math.derive', 'math.evaluate')
        for index, (name, args) in enumerate(lab):
            if name != 'math.propose':
                continue
            extras = {'prepare_id', 'authored', 'shards', 'chosen', 'screen'}
            request = {key: value for key, value in args.items() if key not in extras}
            authored += 1
            back = index - 1
            while lab[back][0] in screening:
                # A paper screen runs between the gate report and `propose`: on search, and never on a split
                # beyond the proposal's own screen.
                self.assertTrue(paper_kernel and args['operator'] in ('harness', 'model'))
                self.assertIn(lab[back][1].get('split', 'search'), ('search',))
                back -= 1
            while lab[back][0] == 'math.gate_authored':
                # A gate report carries the replies authored so far, each of them also sent to `propose`.
                gated = lab[back][1]
                self.assertTrue(paper_kernel)
                self.assertEqual({key: value for key, value in gated.items() if key not in ('authored', 'shards')},
                                 {**request, 'prepare_id': args['prepare_id']})
                self.assertEqual(gated.get('shards'), args.get('shards'))
                self.assertLessEqual(gated['authored'].items(), args['authored'].items())
                back -= 1
            prepared, brief = lab[back]
            self.assertEqual(prepared, 'math.prepare')
            self.assertEqual({key: value for key, value in brief.items() if key != 'split'}, request)
            self.assertEqual(brief.get('split'), 'train' if args['operator'] == 'data' else
                             'search' if paper_kernel and args['operator'] == 'harness' else None)
            screened = paper_kernel and (args['operator'] == 'harness' or 'chosen' in args)
            self.assertEqual(set(args) - set(request), {'prepare_id', 'authored'} | (
                {'chosen', 'screen', *(('shards',) if args['operator'] == 'harness' else ())} if screened else set()))
        self.assertEqual(sum(name == 'math.prepare' for name, _ in lab), authored)
        journal = root / 'model_accounts'
        calls = ([json.loads(line) for account in journal.iterdir()
                  for line in (account / 'model_requests.jsonl').read_text().splitlines()] if journal.exists() else [])
        self.assertEqual(len(calls), len(requests))
        self.assertEqual({row['component'] for row in calls}, {'controller'} if calls else set())
        # One authoring record per binding, each for a reply the Lab stored, each one of those journaled calls.
        log = report['authored_calls']
        self.assertEqual(len(log), len(requests) - len(report['policy_decisions']))
        self.assertEqual(len({row['binding'] for row in log}), len(log))
        self.assertTrue(all(row['stored'] for row in log))
        self.assertLessEqual({row['request_sha256'] for row in log},
                             {digest(row['request']['messages']) for row in calls})

    def test_model_authored_synthesis_enters_stage_after_two_blind_draws(self):
        from rsicomposer.algorithms.meta_rsi.aime_domain_policy import FAMILY, materialize_task
        spec = {'family': FAMILY, 'values': [18, 1, 4, 7, 10, 11, 15, 3, 20],
                'size': 3, 'modulus': 23, 'residue': 9}
        problem, provenance = materialize_task(spec)
        guidance = 'Track intermediate arithmetic signs and check the final integer.'
        files, ops, report, _, _ = self._run([
            ('route', _program(('data', 'Collect on fresh train failures.'), ('harness', 'Propose solving guidance.'))),
            ('domain:data', {'tasks': [spec]}),
            ('domain:harness', {'instruction': 'compact', 'exemplars': [], 'guidance': guidance}),
            ('route', {'action': 'stop'}),
            ('rewrite_scheduler', {'action': 'keep'}),
        ], synthetic=problem)
        data, harness = report['attempts']
        admitted, = data['transition']['synthesis']['admitted']
        self.assertEqual(admitted['spec_sha256'], provenance['spec_sha256'])
        self.assertEqual(len(set(admitted['blind_completion_sha256'])), 2)
        self.assertNotIn(data['candidate'], report['scores'])
        saved = json.loads((files / f"{harness['candidate']}.json").read_bytes())
        self.assertEqual(saved['harness']['guidance'], guidance)
        self.assertIn(problem.id, {row['id'] for row in saved['data']})

    def test_paper_kernel_uses_native_paired_selection_and_exports_all_stages(self):
        from rsicomposer.algorithms.meta_rsi.kernel_evidence import KERNEL_STAGES, validate_kernel_evidence

        def diagnosis(request):
            if request['operator'] == 'model':
                self.assertIsNotNone(request['evidence']['validation'])
            return {'request_sha256': request['request_sha256'], 'hypotheses': [],
                    'protected_checks': request['protected_checks']}

        files, ops, report, _, _ = self._run([
            ('route', DATA_MODEL),
            ('diagnose:data', diagnosis),
            ('domain:data', {'tasks': []}),
            ('diagnose:model', diagnosis),
            ('domain:model', {'candidates': [MODEL_PROPOSAL, {'learning_rate_scale': 'base'}]}),
            ('route', {'action': 'stop'}),
            ('rewrite_scheduler', {'action': 'keep'}),
        ], paper_kernel=True)
        data, model = report['attempts']
        self.assertNotIn(data['candidate'], report['scores'])
        self.assertEqual(model['transition']['actor']['diagnosis']['accepted'], True)
        screen = model['transition']['candidate_screen']
        self.assertEqual(len(screen['candidates']), 2)
        self.assertEqual(screen['selected_index'], 0)
        self.assertEqual(len({c['checkpoint'] for c in screen['candidates']}), 2)
        # The Controller applies the paired release rule to the outcome vectors of the validation receipts.
        self.assertNotIn('math.compare', [operation for operation, _ in ops])
        self.assertEqual((model['paired_selection']['incumbent'], model['paired_selection']['candidate']),
                         (report['initial'], model['candidate']))
        self.assertEqual((model['paired_selection']['gained'], model['paired_selection']['regressed']), (2, 0))
        self.assertEqual(report['last_released'], model['candidate'])
        self.assertEqual(report['terms'][0]['term_release']['decision'], 'released')
        self.assertEqual((report['terms'][0]['term_release']['start'], report['terms'][0]['term_release']['working_end']),
                         (report['initial'], model['candidate']))
        handoff = model['transition']['handoff']
        self.assertEqual((handoff['source'], handoff['target'], handoff['adapter']),
                         ('data', 'model', 'dataset_materialization'))
        self.assertEqual(handoff['output']['derived_from'], handoff['artifact']['artifact_sha256'])
        for row in (data, model):
            proof = row['kernel_evidence']
            validate_kernel_evidence(proof)
            self.assertEqual(tuple(stage['stage'] for stage in proof['stages']), KERNEL_STAGES)
        self.assertEqual(len(list(files.glob('curriculum-*.json'))), data['data_count'] + 1)

    def test_original_vertical_then_budgeted_program_then_native_meta_adoption(self):
        changed = 'Use freshly compiled validation signatures.'
        seen = []
        def update_scheduler(request):
            self.assertEqual(request['evidence']['vertical_rewrites'], 1)
            self.assertEqual(request['evidence']['resource_spent'], 2)
            self.assertEqual(request['evidence']['term_release'], 'retained')
            new = {**request['current']['transition_guidance'], 'data->model': changed}
            return _rewrite(transition_guidance=new)(request)
        def next_term(request):
            seen.append(request['scheduler']['transition_guidance']['data->model'])
            return {'action': 'stop'}
        def diagnosis(request):
            return {'request_sha256': request['request_sha256'], 'hypotheses': [],
                    'protected_checks': request['protected_checks']}
        _, ops, report, requests, adoptions = self._run([
            ('route', {'action': 'update_operator', 'operator': 'data'}),
            ('rewrite_operator', _rewrite(instruction='Collect verified trajectories from observed omissions.')),
            ('route', {'action': 'program', 'steps': [{'operator': 'data', 'purpose': 'Compile verified experience.',
                         'step_budget': 2}], 'stop_intent': 'stop'}),
            ('diagnose:data', diagnosis),
            ('domain:data', {'tasks': []}),
            ('rewrite_scheduler', update_scheduler),
            ('route', next_term),
            ('rewrite_scheduler', {'action': 'keep'}),
        ], paper_kernel=True, terms=2)
        self.assertEqual(seen, [changed])
        self.assertEqual(len(adoptions), 1)
        self.assertEqual([term['resource_spent'] for term in report['terms']], [2, 0])
        self.assertEqual(sum(name == 'math.select' for name, _ in ops), 2)
        self.assertEqual(sum(kind == 'route' for kind, *_ in requests), 3)  # No implicit route after block stop.

    def test_paper_data_keeps_certified_held_item_out_of_frontier_credit(self):
        from rsicomposer.algorithms.meta_rsi.aime_domain_policy import FAMILY, materialize_task
        spec = {'family': FAMILY, 'values': [18, 1, 4, 7, 10, 11, 15, 3, 20],
                'size': 3, 'modulus': 23, 'residue': 9}
        problem, _ = materialize_task(spec)
        files, _, report, _, _ = self._run([
            ('route', _routed('data')),
            ('diagnose:data', lambda r: {'request_sha256': r['request_sha256'], 'hypotheses': [],
                                       'protected_checks': r['protected_checks']}),
            ('domain:data', {'tasks': [spec]}),
            ('route', {'action': 'stop'}),
            ('rewrite_scheduler', {'action': 'keep'}),
        ], paper_kernel=True, synthetic=problem, held=True)
        row, = report['attempts']
        synthesis = row['transition']['synthesis']
        self.assertEqual((synthesis['already_held'], len(synthesis['consolidation']), synthesis['admitted']),
                         (1, 1, []))
        self.assertEqual(report['last_released'], report['initial'])

    def test_paper_harness_screens_competing_patches_on_one_fixed_replay_shard(self):
        _, ops, report, _, _ = self._run([
            ('route', _routed('harness')),
            ('diagnose:harness', lambda r: {'request_sha256': r['request_sha256'], 'hypotheses': [],
                                          'protected_checks': r['protected_checks']}),
            ('domain:harness', {'candidates': [
                {'instruction': 'compact', 'exemplars': [], 'guidance': 'Check the integer case bounds.'},
                {'instruction': 'detailed', 'exemplars': [], 'guidance': 'Recheck arithmetic signs.'}]}),
            ('route', {'action': 'stop'}),
            ('rewrite_scheduler', {'action': 'keep'}),
        ], paper_kernel=True)
        row, = report['attempts']
        replay = row['transition']['candidate_screen']
        a, b = replay['candidates']
        self.assertEqual((a['before'], a['measurement_sha256']), (b['before'], b['measurement_sha256']))
        self.assertTrue(all(c['accepted'] for c in (a, b)))
        self.assertEqual(replay['selected_index'], 0)
        self.assertEqual(row['paired_selection']['candidate'], row['candidate'])
        # The Controller screens the shard's two patches itself, one Lab operation per decision, and the chosen
        # candidate, measured on the whole search split, gets no second search evaluation: one gate report, two
        # registrations, two shard and two whole-split evaluations; its release rule costs no Lab operation.
        names = [name for name, _ in ops]
        screen = names[names.index('math.prepare') + 1:names.index('math.propose')]
        self.assertEqual(screen, ['math.gate_authored', 'math.register', 'math.evaluate', 'math.register',
                                  'math.evaluate', 'math.evaluate', 'math.evaluate'])
        self.assertEqual([args['indices'] is None for name, args in ops if name == 'math.evaluate'],
                         [True, False, False, True, True, True])  # baseline, 2 shard, 2 full, validation
        self.assertEqual(len(ops) + 1, 17)

    def test_staged_data_feeds_joint_model_and_scheduler_adoption_continues(self):
        files, ops, report, requests, adoptions = self._run([
            ('route', {'action': 'update_operator', 'operator': 'model'}),
            ('rewrite_operator', _rewrite(instruction=ADVICE, profile='detailed')),
            ('route', {'action': 'stop'}),
            ('rewrite_scheduler', _rewrite(**SCHEDULE_PATCH)),
            ('route', DATA_MODEL),
            ('domain:data', {'tasks': []}),
            ('domain:model', MODEL_PROPOSAL),
            ('rewrite_scheduler', {'action': 'keep'}),
        ], terms=2)

        initial = report['initial']
        data, model = report['attempts']
        staged, joint = data['candidate'], model['candidate']
        self.assertEqual(len({initial, staged, joint}), 3)
        self.assertEqual((data['operator'], data['parent'], data['selected'], data['stage_disposition']),
                         ('data', initial, False, 'consumed_by_model'))
        self.assertTrue(data['data_fresh'])
        self.assertGreater(data['data_count'], 0)
        self.assertEqual((model['operator'], model['parent'], model['data_count']),
                         ('model', staged, data['data_count']))
        self.assertEqual(model['transition']['refresh_proof'], data['transition']['refresh_proof'])
        self.assertNotIn(staged, report['scores'])
        self.assertNotIn('search_score', data)
        self.assertNotIn('validation_score', data)

        evals = [args for name, args in ops if name == 'math.evaluate']
        self.assertEqual(evals, [{'candidate_id': initial, 'split': 'validation', 'indices': None},
                                 {'candidate_id': joint, 'split': 'search', 'indices': None},
                                 {'candidate_id': joint, 'split': 'validation', 'indices': None}])
        # The baseline is a real release before the Data/Model pair is proposed.
        self.assertEqual([(name, args.get('candidate', args.get('parent'))) for name, args in ops
                          if name in {'math.select', 'math.prepare', 'math.propose'}], [
            ('math.select', initial), ('math.prepare', initial), ('math.propose', initial),
            ('math.prepare', staged), ('math.propose', staged), ('math.select', joint)])
        self.assertEqual((report['scores'][initial], model['search_score'], model['validation_score']), (1/3, 1., 1.))
        self.assertTrue(model['selected'])
        self.assertAlmostEqual(model['gain'], 1. - report['scores'][initial])
        self.assertEqual(report['last_released'], joint)

        # The Controller makes each decision call itself; the Lab has no `policy` operation.
        self.assertNotIn('math.policy', [name for name, _ in ops])
        policy_replies = [row for row in requests if not row[0].startswith('domain:')]
        for (_, wire, _, weights, reply), decision in zip(policy_replies, report['policy_decisions'], strict=True):
            args = {'candidate': decision['candidate'], 'round': decision['round'], 'request': wire}
            self.assertEqual(decision['request_sha256'], digest(args))
            self.assertEqual(decision['response_sha256'], digest(reply))
            self.assertEqual(decision['decode'], 'same-pinned-target-greedy-no-thinking-768-v1')
            self.assertEqual(decision['actor_candidate_id'], decision['candidate'])
            self.assertEqual(decision['model']['revision'], weights or 'base')
        legal_before_data = requests[0][1]['legal_operators']
        self.assertNotIn('model', legal_before_data)
        self.assertIn('model', requests[0][1]['rewrite_operators'])
        self.assertEqual(requests[1][1]['operator'], 'model')
        self.assertEqual(report['policy_decisions'][-2]['candidate'], initial)
        self.assertEqual(report['policy_decisions'][-2]['outcome'], {'accepted': True, 'proposal': DATA_MODEL})
        self.assertFalse(report['program_invalidations'])
        self.assertEqual(report['operator_policies']['model'], {'profile': 'detailed', 'instruction': ADVICE})
        model_call, = [args for name, args in ops if name == 'math.propose' and args['operator'] == 'model']
        self.assertEqual((model_call['profile'], model_call['strategy']), ('detailed', ADVICE))
        _, domain_request, advisory, _, _ = requests[-2]
        self.assertEqual(domain_request['profile'], 'detailed')
        self.assertTrue(domain_request['context']['data_fresh'])
        self.assertIn(ADVICE, advisory)
        checkpoint = model['transition']['training']['checkpoint']
        published = read_checkpoint(files / 'models', checkpoint, simulated=True)
        self.assertFalse(model['training_performed'])
        self.assertEqual(published['samples'], data['data_count'])
        self.assertEqual(published['recipe']['operator_proposal_sha256'], digest(MODEL_PROPOSAL))
        self.assertEqual(published['recipe']['refresh_sha256'], digest(data['transition']['refresh_proof']))

        # Observe the native adoption boundary, not just a controller's optimistic report.
        self.assertEqual(len(adoptions), 1)
        self.assertEqual(adoptions[0]['output']['controller_version'], report['active_version'])
        [(build, reflection), (adopt, _), (admit, admitted)] = [
            row for row in ops if row[0].startswith(('reflect.', 'host.'))]
        self.assertEqual((build, adopt), ('reflect.build_candidate', 'host.adopt_controller'))
        version = reflection['version']
        self.assertEqual(version['version_id'], report['active_version'])
        self.assertEqual(version['policy_state']['operator_policies']['model']['instruction'], ADVICE)
        first, second = report['terms']
        self.assertEqual(first['released_id'], initial)
        self.assertEqual(second['start_id'], first['released_id'])
        self.assertEqual(second['released_id'], joint)
        self.assertEqual(second['start_score'], report['scores'][initial])
        self.assertEqual(second['released_score'], model['validation_score'])
        self.assertEqual(second['controller_version'], report['active_version'])
        self.assertNotEqual(first['policy_sha256'], second['policy_sha256'])
        self.assertEqual(second['order'], SCHEDULE_PATCH['order'])
        _, second_route, _, _, _ = requests[4]
        self.assertEqual(requests[-1][3], checkpoint)  # The released adapter acts on the post-term request.
        # The Host admitted that adapter once, when it first had to act, after the Controller swap.
        self.assertEqual((admit, admitted), ('host.admit_model', {'lab': 'math', 'model': checkpoint,
                                                                  'role': 'decision_maker'}))
        self.assertEqual(report['admitted_models'], [checkpoint])
        self.assertEqual(second_route['evidence']['term'], 2)
        self.assertNotIn('model', second_route['legal_operators'])
        self.assertIn('model', second_route['program_operators'])
        self.assertEqual(second_route['max_program_steps'], 2)
        self.assertEqual({k: second_route['scheduler'][k] for k in SCHEDULE_PATCH}, SCHEDULE_PATCH)
        self.assertEqual(second_route['operator_policies']['model']['instruction'], ADVICE)

    def test_invalid_route_after_data_does_not_fall_back_or_release_staging(self):
        invalid = '{"action":"route","operator":"model","operator":"harness"}'
        _, ops, report, _, adoptions = self._run([
            ('route', _routed('data')),
            ('domain:data', {'tasks': []}),
            ('route', invalid),
            ('rewrite_scheduler', {'action': 'keep'}),
        ])
        data, = report['attempts']
        self.assertEqual(data['stage_disposition'], 'not_consumed_before_release')
        self.assertEqual(report['selected'], report['initial'])
        self.assertNotIn(data['candidate'], report['scores'])
        self.assertEqual([args['operator'] for name, args in ops if name == 'math.propose'], ['data'])
        self.assertEqual([args for name, args in ops if name == 'math.evaluate'],
                         [{'candidate_id': report['initial'], 'split': 'validation', 'indices': None}])
        self.assertEqual([args['candidate'] for name, args in ops if name == 'math.select'], [report['initial']])
        accepted, rejected, kept = report['policy_decisions']
        self.assertTrue(accepted['outcome']['accepted'] and kept['outcome']['accepted'])
        self.assertEqual(rejected['outcome'], {'accepted': False, 'reason': 'duplicate_json_key'})
        self.assertEqual(rejected['response_sha256'], digest(invalid))
        self.assertFalse(adoptions)

    def test_invalid_model_recipe_does_not_fit_or_score_a_challenger(self):
        invalid = {'learning_rate_scale': 'half', 'learning_rate': 9.0}
        files, ops, report, _, adoptions = self._run([
            ('route', _routed('data')),
            ('domain:data', {'tasks': []}),
            ('route', _routed('model')),
            ('domain:model', invalid),
            ('route', {'action': 'stop'}),
            ('rewrite_scheduler', {'action': 'keep'}),
        ])
        data, model = report['attempts']
        self.assertEqual(data['stage_disposition'], 'consumer_produced_no_candidate')
        self.assertEqual((model['parent'], model['candidate'], model['reason']),
                         (data['candidate'], None, 'domain_proposal_declined'))
        self.assertFalse(model['transition']['actor']['accepted'])
        self.assertFalse((files / 'models').exists())
        self.assertEqual([args for name, args in ops if name == 'math.evaluate'],
                         [{'candidate_id': report['initial'], 'split': 'validation', 'indices': None}])
        self.assertEqual([args['candidate'] for name, args in ops if name == 'math.select'], [report['initial']])
        self.assertFalse(adoptions)

    def test_program_drops_queued_model_and_harness_when_data_cannot_refresh(self):
        program = _program(('data', 'Look for verified training rows.'), ('model', 'Fit the refreshed rows.'),
                           ('harness', 'Review the instruction after fitting.'))
        train_questions = {json.loads(line)['prompt'] for line in
                           (PRESET.parent / 'data/train.jsonl').read_text().splitlines()}
        files, ops, report, requests, adoptions = self._run([
            ('route', program),
            ('domain:data', {'tasks': []}),
            ('route', {'action': 'stop'}),
            ('rewrite_scheduler', {'action': 'keep'}),
        ], reject_questions=train_questions)
        data, = report['attempts']
        self.assertIsNone(data['candidate'])
        self.assertEqual(data['data_count'], 0)
        self.assertEqual(report['policy_decisions'][0]['outcome'], {'accepted': True, 'proposal': program})
        self.assertEqual(report['program_invalidations'], [{'term': 1, 'round': 1, 'operator': 'model',
            'reason': 'operator_not_currently_legal', 'cleared_steps': 2}])
        reconsideration = requests[2][1]
        self.assertNotIn('model', reconsideration['legal_operators'])
        self.assertIn('harness', reconsideration['legal_operators'])  # No implicit fallback to the legal tail step.
        self.assertEqual([args['operator'] for name, args in ops if name == 'math.propose'], ['data'])
        self.assertEqual([args['candidate'] for name, args in ops if name == 'math.select'], [report['initial']])
        self.assertFalse((files / 'models').exists())
        self.assertFalse(adoptions)

    def test_model_driven_lab_rejects_sealed_split_at_admission(self):
        with TemporaryDirectory() as temp:
            config, selection = _configuration(Path(temp) / 'run', terms=1, sealed=True)
            with self.assertRaisesRegex(ValueError, 'only train and development roles'):
                with Application(config, modules=Registry().build(selection)):
                    self.fail('Host admitted a sealed split into the model-driven Lab')


if __name__ == '__main__':
    unittest.main()
