"""Paper-kernel release, frozen measurements and actual cross-term activation on the public Host."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsicomposer.api import Application, ApplicationConfig, OperationCall, Registry
from rsicomposer.algorithms.meta_rsi.aime_release import compare, deployed_candidate, make_measurement
from rsicomposer.algorithms.meta_rsi.engine import digest
from rsicomposer.algorithms.meta_rsi.lab import MetaRSILab
from rsicomposer.loops.contracts.execution import LabToolError


PRESET = Path(__file__).resolve().parents[1] / 'src/rsicomposer/algorithms/meta_rsi/configs/cpu/aime_campaign.json'


class PaperReleaseTests(unittest.TestCase):
    def run_terms(self, *, threshold, rewrites=()):
        raw = json.loads(PRESET.read_text())
        framework = raw.pop('framework')
        method = framework['method']
        method['name'] = 'meta_rsi_model'
        config = method['config']
        config['controller'] = {'warmup': 0, 'steps': 2, 'campaign': config['controller']['campaign'],
                                'paper_kernel': True}
        config['labs']['math'].update(model_driven=True, paper_kernel={'min_gain': threshold},
                                      manifest=str(PRESET.parent / 'data/manifest.json'))
        del config['labs']['math']['split_roles']['test']
        root = Path(self.enterContext(TemporaryDirectory()))
        app_config = ApplicationConfig.from_dict({**raw, 'data_dir': str(root)}, base_dir=PRESET.parent)
        actors, labs, routes = [], [], []
        rewrite_calls = []

        def actor(lab, candidate, messages, round_number):
            req, _ = json.JSONDecoder().raw_decode(messages[1]['content'])
            labs.append(lab)
            role = req.get('role')
            if role == 'route':
                routes.append((lab._id(candidate), req['scheduler']['operator_budget']))
                if req['evidence']['term'] == 1 and rewrites and req['rewrite_operators']:
                    self.assertEqual(req['evidence']['vertical_remaining'], 2 - len(rewrite_calls))
                    out = {'action': 'update_operator', 'operator': 'data', 'attribution': 'Checked term experience',
                           'objective': 'Collect better train examples', 'requested_surfaces': ['instruction']}
                elif req['evidence']['term'] == 1:
                    if rewrites:
                        self.assertEqual((req['evidence']['vertical_remaining'], req['resource_budget']), (0, 2))
                    out = {'action': 'program', 'stop_intent': 'stop', 'steps': [
                        {'operator': op, 'purpose': 'Run ' + op, 'evidence_expectation': 'Checked artifacts',
                         'step_budget': 1} for op in ('data', 'model')]}
                else:
                    out = {'action': 'stop'}
            elif role == 'rewrite_operator':
                decision = rewrites[len(rewrite_calls)]
                rewrite_calls.append(decision)
                if decision == 'rejected':
                    return 'not a policy response'
                out = {'action': 'keep', 'contract_id': req['contract']['contract_id']}
                if decision == 'installed':
                    advice = 'Prefer verified training evidence.'
                    out.update(action='rewrite_operator', operator='data', patch={'instruction': advice},
                        modified_surfaces=['instruction'], diff=[{'path': 'operators.data.instruction',
                        'before': req['current']['instruction'], 'after': advice}])
            elif role == 'rewrite_scheduler':
                actors.append((lab._id(candidate), req['contract']['incumbent_id'], req['evidence']))
                out = {'action': 'keep', 'contract_id': req['contract']['contract_id']}
                if len(actors) == 1:
                    out.update(action='rewrite_scheduler', patch={'operator_budget': 1},
                        modified_surfaces=['operator_budget'], diff=[{'path': 'scheduler.operator_budget',
                                                                     'before': 2, 'after': 1}])
            elif req.get('protocol') == 'meta-rsi/aime-diagnosis/v1':
                out = {'request_sha256': req['request_sha256'], 'hypotheses': [],
                       'protected_checks': req['protected_checks']}
            elif req['operator'] == 'data':
                out = {'tasks': []}
            else:
                self.assertEqual(req['operator'], 'model')
                out = {'candidates': [{'learning_rate_scale': 'half'}]}
            return json.dumps(out)

        app = self.enterContext(Application(app_config, modules=Registry().build(framework)))
        with patch.object(MetaRSILab, '_policy_completion', actor):
            result = app.run(wait_for_jobs=True)
        self.assertEqual((result.status, result.stop_reason), ('finished', 'researcher_finished'))
        report = app.controller_report()
        deployed = [row for row in app.experience.retrieve(kinds=('controller_event',))
                    if row.details['event']['kind'] == 'controller_adopted']
        self.assertEqual(len(deployed), 1)
        self.assertIsNotNone(report['terms'][1]['controller_version'])
        return report, actors, routes, labs[-1]

    def test_passed_release_deploys_next_term_with_new_scheduler_and_fixed_meta_model(self):
        report, actors, routes, lab = self.run_terms(threshold=0.)
        start = report['initial']
        trained = report['attempts'][1]['candidate']
        self.assertNotEqual(trained, start)
        first, second = report['terms']
        self.assertEqual((first['term_release']['decision'], first['released_id'], second['start_id']),
                         ('released', trained, trained))
        self.assertEqual(routes, [(start, 2), (trained, 1)])
        self.assertEqual([(actor, subject) for actor, subject, _ in actors], [(start, trained)] * 2)
        self.assertEqual(actors[0][2]['term_release'], 'released')
        self.assertEqual(actors[0][2]['dev_items_scored'], 6)
        costs = [row['operation'] for row in first['task_operation_costs']]
        self.assertIn('math.compare', costs)
        self.assertIn('math.policy', costs)
        for term in (1, 4):
            with self.assertRaisesRegex(LabToolError, 'advance in order'):
                lab.execute(OperationCall('select', {'candidate': trained, 'term_start': start, 'term': term}))
        self.assertEqual(lab._selected, trained)

    def test_failed_gate_retains_incumbent_but_can_still_revise_next_scheduler(self):
        report, actors, routes, lab = self.run_terms(threshold=1.)
        start = report['initial']
        model = report['attempts'][1]
        self.assertIsNotNone(model['candidate'])
        self.assertFalse(model['paired_selection']['eligible'])
        self.assertFalse(model['selected'])
        self.assertEqual(report['terms'][0]['term_release']['decision'], 'retained')
        self.assertEqual([(actor, subject) for actor, subject, _ in actors], [(start, start)] * 2)
        self.assertEqual((routes, lab._selected), ([(start, 2), (start, 1)], start))

    def test_vertical_limit_charges_declines_and_last_attempt_without_spending_horizontal_budget(self):
        for outcomes in [('kept', 'rejected'), ('rejected', 'installed')]:
            with self.subTest(outcomes=outcomes):
                report, actors, _, _ = self.run_terms(threshold=0., rewrites=outcomes)
                first, second = [term['phase_ledger'] for term in report['terms']]
                self.assertEqual((first['horizontal']['limit'], first['horizontal']['spent']), (2, 2))
                self.assertEqual((first['vertical']['limit'], first['vertical']['spent']), (2, 2))
                self.assertEqual(first['vertical']['outcomes'], dict.fromkeys(outcomes, 1))
                self.assertEqual((first['meta']['spent'], first['meta']['outcomes']), (1, {'adoption_requested': 1}))
                self.assertEqual((second['vertical']['spent'], second['vertical']['limit']), (0, 1))
                self.assertEqual((second['meta']['spent'], second['meta']['outcomes']), (1, {'kept': 1}))
                evidence = actors[0][2]
                self.assertEqual((evidence['vertical_remaining'], evidence['vertical_calls']), (0, 2))
                self.assertEqual(len(evidence['vertical_changes']), outcomes.count('installed'))
                if outcomes[-1] == 'installed':
                    self.assertEqual(evidence['vertical_changes'][0]['diff'][0]['after'],
                                     report['operator_policies']['data']['instruction'])

    def test_frozen_vector_cannot_be_replaced_even_by_an_equal_score(self):
        report, _, _, lab = self.run_terms(threshold=0.)
        ident = report['initial']
        before = lab._read_owned(lab.root, f'paired-validation-{ident}.json')
        problems = lab.datasets[lab.cohorts['validation']]
        same = [{'id': p.id, 'correct': before['items'][digest(p.id)], 'finish_reason': 'eos'}
                for p in problems]
        # A subsequent decode that gains one item and loses another has the same accuracy, not the same record.
        won = next(r for r in same if r['correct'])
        lost = next(r for r in same if not r['correct'])
        won['correct'], lost['correct'] = False, True
        with self.assertRaisesRegex(ValueError, 'replay'):
            lab.result_data(same, None, {'candidate_id': ident, 'baseline': True, '_role': 'validation'})
        self.assertEqual(lab._read_owned(lab.root, f'paired-validation-{ident}.json'), before)

    def test_equal_aggregate_but_different_outcomes_is_not_an_equivalent_reconciliation(self):
        p, a, b = '9' * 64, 'metarsi-' + '1' * 64, 'metarsi-' + '2' * 64
        old = make_measurement(a, p, [{'id': 'x', 'correct': True}, {'id': 'y', 'correct': False}])
        new = make_measurement(b, p, [{'id': 'x', 'correct': False}, {'id': 'y', 'correct': True}])
        paired = compare(old, new, {}, equivalent_reconciliation=True)
        self.assertFalse(paired['eligible'])
        verdict = {'term': 1, 'start': a, 'working_end': b, 'comparison': paired, 'decision': 'retained'}
        self.assertEqual(deployed_candidate(verdict), a)
        with self.assertRaisesRegex(ValueError, 'contradicts'):
            deployed_candidate({**verdict, 'decision': 'released'})

    def test_two_eligible_steps_can_still_fail_the_independent_term_gate(self):
        # 1 new regression is allowed per comparison; the end state loses 2 original successes.
        lab = MetaRSILab.__new__(MetaRSILab)
        lab.root = Path(self.enterContext(TemporaryDirectory()))
        lab.aime = lab.wide = lab._selected = lab._mounted_inputs_sha256 = None
        lab.engine = SimpleNamespace(simulated=True)
        lab.artifacts = SimpleNamespace(put=lambda *a, **k: 'artifact')
        lab.paper_kernel = {'max_regression_fraction': 1 / 6}
        lab._protocols = {'validation': 'a' * 64}
        lab.cohorts = {'validation': 'dev'}
        lab.datasets = {'dev': [SimpleNamespace(id=i) for i in range(6)]}
        a, b, c = ['metarsi-' + str(i) * 64 for i in (1, 2, 3)]
        lab._seed_id = a
        lab._measured = {k: ['validation'] for k in (a, b, c)}
        lab._candidates = {k: {'data': [], 'model': {'checkpoint': None}, 'harness': {'instruction': k}}
                           for k in (a, b, c)}
        for k, correct in ((a, {0, 1}), (b, {1, 2, 3}), (c, {2, 3, 4, 5})):
            measurement = make_measurement(k, lab._protocols['validation'],
                                           [{'id': i, 'correct': i in correct} for i in range(6)])
            lab._write_named(f'paired-validation-{k}.json', measurement)
        for old, new in [(a, b), (b, c)]:
            self.assertTrue(lab._compare_candidates(old, new, publish=True)['eligible'])
        op = OperationCall('select', {'candidate': c, 'term_start': a, 'term': 1})
        receipt = lab._release_term(op).data
        self.assertEqual((receipt['candidate_id'], lab._selected), (a, a))
        self.assertEqual(receipt['term_release']['comparison']['reason'], 'regression_limit')
        self.assertEqual(lab._release_term(op).data, receipt)
        second = {**op.arguments, 'term': 2, 'term_start': c}
        with self.assertRaisesRegex(LabToolError, 'previous deployed'):
            lab._release_term(OperationCall('select', second))
