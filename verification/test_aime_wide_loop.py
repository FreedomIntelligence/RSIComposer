"""Development-only loop configuration and Data-RSI behavior without GPU."""
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import RLock
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from rsicomposer.algorithms.meta_rsi import aime_synthesis, aime_wide_loop
from rsicomposer.algorithms.meta_rsi.aime_wide_loop_audit import _synthesis_evidence, host_adoptions, host_releases
from rsicomposer.algorithms.meta_rsi.lab import PROFILE, MetaRSILab, validate_config
from rsicomposer.api import LabToolError
from rsicomposer.algorithms.meta_rsi.engine import digest, fit_checkpoint
from rsicomposer.loops.contracts.lifecycle import ExecutionStatus
from rsicomposer.snapshot.codec import encode


class WideLoopTests(unittest.TestCase):
    def config(self):
        return {'manifest': 'local.json', 'engine': 'transformers', 'base_model': '/model',
                'split_roles': dict(train='train', search='search', validation='validation'),
                'model_options': {**aime_wide_loop.TRAIN_OPTIONS, 'device': 'cuda', 'seed': 23,
                                  'rollout_backend': 'vllm_graph', 'model_kind': 'qwen3_5_moe'},
                'aime': {'data_policy': 'affine', 'max_verified_rows': 256},
                'wide_loop': {'bootstrap': '/bootstrap', 'bootstrap_sha256': 'a' * 64,
                              'checkpoint_run': '/source', 'checkpoint_sha256': 'b' * 64,
                              'aggregate_sha256': 'c' * 64}}

    def test_contingency_is_staged_separately_and_cannot_promote(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'
            source.mkdir()
            result = source / 'result.json'
            result.write_text('{}')  # Terminal/content eligibility is checked by the production stage loader.
            initial = self.config()
            config = {'data_dir': str(root / 'continuation'), 'framework': {'method': {
                'name': 'meta_rsi', 'config': {'labs': {'math': initial}, 'controller': {'trial_lab': initial}}}}}
            staged = aime_wide_loop.model_stage_config(config, source)
            spec = staged['framework']['method']['config']
            controller = spec['controller']
            self.assertEqual((controller['order'], controller['steps'], controller['min_delta']), (['model'], 1, 1.))
            self.assertNotIn('trial_lab', controller)
            self.assertNotIn('model_stage', initial['wide_loop'])
            lab = object.__new__(MetaRSILab)
            lab.model_driven = False
            lab.paper_kernel = None
            lab._model_stage = spec['labs']['math']['wide_loop']['model_stage']
            lab._seed_id = 'staged'
            lab.aime = {}
            lab._lock = RLock()
            lab._candidate = Mock(return_value={})
            for op, args, reason in (('propose', {'parent': 'staged', 'operator': 'data', 'round': 1,
                  'profile': 'compact'}, 'fixed Model proposal'), ('select', {'candidate': 'challenger'}, 'not promote')):
                with self.assertRaisesRegex(LabToolError, reason):
                    lab.execute(SimpleNamespace(name=op, arguments=args))

    def test_checkpoint_can_bind_worker_seed_round_separately_from_proposal(self):
        observed = []
        def fit(rows, *, output, round_number, steps):
            observed.append(round_number)
            return {'steps': 0, 'samples': len(rows)}
        with TemporaryDirectory() as directory:
            model = SimpleNamespace(fit=fit, simulated=True)
            recipe = {'round': 1, 'worker_round': 0, 'steps': 15}
            ref = fit_checkpoint(Path(directory) / 'models', model, recipe, [{'prompt': 'fixture'}])
            self.assertEqual(ref['checkpoint'], digest(recipe))
            self.assertEqual(observed, [0])

    def test_host_adoption_requires_matching_persisted_activation(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'experience.sqlite3'
            with sqlite3.connect(source) as db:
                db.execute('CREATE TABLE experience(seq INT, kind TEXT, payload TEXT)')
                event = {'details': {'event': {'kind': 'controller_adopted', 'output':
                         {'adoption_id': 'adoption-1', 'controller_version': 'controller-1'}}}}
                db.execute('INSERT INTO experience VALUES (?, ?, ?)', (1, 'controller_event', json.dumps(event)))
            kept = {'decision': 'kept', 'target': 'schedule'}
            adopted = {'decision': 'adopted', 'version_id': 'controller-1'}
            controller = {'meta': [kept, adopted], 'active_version': 'controller-1'}
            self.assertEqual(host_adoptions(directory, controller),
                             [{'adoption_id': 'adoption-1', 'version_id': 'controller-1'}])
            with self.assertRaisesRegex(ValueError, 'actual Host activations'):
                host_adoptions(directory, {**controller, 'meta': [kept]})
            with self.assertRaisesRegex(ValueError, 'actual Host activations'):
                host_adoptions(directory, {**controller, 'active_version': 'other'})

    def test_host_release_requires_journal_match_and_never_allows_sealed_evaluation(self):
        with TemporaryDirectory() as directory:
            run = Path(directory)
            source = run / 'experience.sqlite3'
            lab = run / 'meta-rsi'
            lab.mkdir()
            candidate = 'metarsi-' + 'a' * 64
            selection = dict(candidate_id=candidate, simulated=False)
            (lab / f'selection-{candidate}.json').write_text(json.dumps(selection))
            with sqlite3.connect(source) as db:
                db.execute('CREATE TABLE experience(seq INT, kind TEXT, payload TEXT)')
                request = {'name': 'math.select', 'arguments': {'candidate': candidate}, 'call_id': 'select-1'}
                output = {'data': {'protocol': PROFILE, **selection}, 'call_id': 'select-1',
                          'simulated': False, 'status': ExecutionStatus.COMPLETED}
                event = {'request': request, 'output': output, 'status': 'completed',
                         'identity': {'issuing_controller_version': 'real-1'}}
                payload = {'details': {'operation': request['name'], 'event': encode(event)}}
                db.execute('INSERT INTO experience VALUES (?, ?, ?)', (1, 'runtime_feedback', json.dumps(payload)))
            controller = {'terms': [{'released_id': candidate}]}
            self.assertEqual(host_releases(run, controller),
                             [{'candidate_id': candidate, 'controller_version': 'real-1'}])
            with self.assertRaisesRegex(ValueError, 'different from durable'):
                host_releases(run, {'terms': []})
            with sqlite3.connect(source) as db:
                event['request'] = {'name': 'math.evaluate', 'arguments': {'split': 'test'}}
                payload = {'details': {'operation': 'math.evaluate', 'event': encode(event)}}
                db.execute('INSERT INTO experience VALUES (?, ?, ?)', (2, 'runtime_feedback', json.dumps(payload)))
            with self.assertRaisesRegex(ValueError, 'non-development'):
                host_releases(run, controller)

    def test_synthesis_audit_checks_admitted_row_identity_and_grade(self):
        from dataclasses import make_dataclass
        Problem = make_dataclass('Problem', ['id', 'prompt', 'answer', 'expected', 'verifier'])
        verifier = SimpleNamespace(parse_reference=int, check=lambda text, answer:
                                   SimpleNamespace(correct=text == answer))
        problems = {str(i): Problem(str(i), f'fixture {i}', '012', '012', verifier) for i in range(28)}
        problem, provenance = aime_synthesis.propose(problems['7'], 23, 1)
        base = 'f' * 64
        before = {'harness': {}, 'model': {}, 'data': []}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            def persist(candidate):
                ident = 'metarsi-' + digest(dict(profile=PROFILE, base=base, schema_version=2, components=candidate))
                (root / f'{ident}.json').write_text(json.dumps(candidate))
                return ident

            parent = persist(before)
            def receipt(completion):
                item = dict(id=problem.id, prompt=problem.prompt, completion=completion)
                candidate = persist({**before, 'data': [item]})
                transition = {'verified_added': 1, 'refresh_proof': dict(added_sha256=digest([item]),
                    cumulative_sha256=digest([item]), source_candidate_id=parent, candidate_id=candidate),
                    'synthesis': dict(rule='observed-train-gap-affine-v1', fresh_blind_originals=8,
                        fresh_original_failures=1, verified_original_recoveries=0, nominated=1, already_held=0,
                        rejected_by_anchor_or_verifier=0, admitted=[dict(source_sha256=digest(provenance['source_id']),
                        rule=provenance['rule'], item_sha256=digest(problem.id), row_sha256=digest(item))])}
                return dict(candidate=candidate, parent=parent, profile='compact', round=1), transition

            evidence = _synthesis_evidence(root, *receipt(problem.answer), problems, list(problems), base)
            self.assertEqual(evidence['independently_regraded_admitted_rows'], 1)
            self.assertEqual(evidence['verified_synthetic_admissions'], 1)
            with self.assertRaisesRegex(ValueError, 'independent integer regrading'):
                _synthesis_evidence(root, *receipt('wrong'), problems, list(problems), base)

    def test_config_requires_dev_only_reference_and_exact_training_placement_count(self):
        config = self.config()
        ref = dict(schema_version=3, candidate_id='metarsi-' + 'd' * 64, base_sha256='e' * 64)
        config['initial_snapshot'] = ref
        validate_config(config)
        with self.assertRaisesRegex(ValueError, 'reference-only'):
            validate_config({**config, 'initial_snapshot': {**ref, 'path': '/unowned'}})
        with self.assertRaisesRegex(ValueError, 'development-only'):
            validate_config({**config, 'split_roles': {**config['split_roles'], 'test': 'test'}})
        bad = {**config, 'model_options': {**config['model_options'], 'training_global_batch_size': 4}}
        with self.assertRaisesRegex(ValueError, 'four-card'):
            validate_config(bad)

    def test_synthesis_requires_current_original_gap_and_both_blind_answers(self):
        verifier = SimpleNamespace(parse_reference=lambda _: 12)
        problems = [SimpleNamespace(id=f'train-{i}', prompt=f'Only public train problem {i}', verifier=verifier,
                                    answer='12', expected='12') for i in range(4)]
        # Dataclasses are required for the bounded synthesis constructor.
        from dataclasses import make_dataclass
        Problem = make_dataclass('Problem', ['id', 'prompt', 'verifier', 'answer', 'expected'])
        problems = [Problem(**vars(p)) for p in problems]
        lab = object.__new__(MetaRSILab)
        lab._capacity = 256
        lab.aime = {}
        lab.options = {'seed': 23}
        lab._train_rows = {p.id: p for p in problems}
        lab._wide_bootstrap = {'failed_problem_ids': [p.id for p in problems]}
        held, miss = SimpleNamespace(correct=True), SimpleNamespace(correct=False)
        make_attempt = lambda: SimpleNamespace(completion='Verified fake fixture answer')
        lab._generate = Mock(side_effect=[[[make_attempt()] for _ in range(4)],
            [[make_attempt()] for _ in range(3)], [[make_attempt(), make_attempt()] for _ in range(2)]])
        lab.verify = Mock(side_effect=[[held, miss, miss, miss], [held, miss, miss], [held, held], [miss, held]])
        candidate = {'data': [], 'model': {'checkpoint': None},
                     'harness': {'instruction': 'detailed', 'few_shot': True, 'exemplars': ['ignored']}}
        rows, audit = lab._collect_wide_synthesis(candidate, 'compact', 0)
        self.assertEqual([audit[k] for k in ('fresh_blind_originals', 'fresh_original_failures',
            'verified_original_recoveries', 'nominated', 'already_held', 'rejected_by_anchor_or_verifier')],
            [4, 3, 1, 3, 1, 1])
        self.assertEqual(rows[0]['id'], problems[0].id)
        self.assertEqual(rows[1]['id'], aime_synthesis.propose(problems[3], 23, 0)[0].id)
        self.assertEqual(audit['admitted'][0]['item_sha256'], digest(rows[1]['id']))
        self.assertEqual(candidate['data'], [])
        self.assertTrue(all(not c.args[0]['harness']['exemplars'] for c in lab._generate.call_args_list))
        self.assertEqual(lab._generate.call_args.kwargs['count'], 2)


if __name__ == '__main__':
    unittest.main()
