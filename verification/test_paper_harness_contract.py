"""AIME prompt-only Harness-RSI, via the installed Controller and Lab operations."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsicomposer.api import Application, ApplicationConfig, Registry
from rsicomposer.algorithms.meta_rsi import harness_search, paper_harness as harness
from rsicomposer.algorithms.meta_rsi.aime_run_config import decision_model_config
from rsicomposer.algorithms.meta_rsi.engine import FixtureEngine, digest


PRESET = (
    Path(__file__).resolve().parents[1] / 'src/rsicomposer/algorithms/meta_rsi/configs/cpu/aime_campaign.json'
)
FORMAT = 'Use the required answer format.'
ARITHMETIC = 'Double check signed integer products.'


class PaperHarnessContract(unittest.TestCase):
    def campaign(self, *, collateral=False, diagnosis_valid=True, reconcile=None, historical=False, overlength=False):
        # Only replace target-model inference. Real verifier, paper Controller, Lab, search,
        # typed receipts and Host term release run on the bundled arithmetic problem fixture.
        config = json.loads(PRESET.read_text())
        selection = config.pop('framework')
        method = selection['method']
        method['name'] = 'meta_rsi'
        program = (
            ('harness', 'data', 'model', 'harness') if reconcile else ('harness',) * (2 if historical else 1)
        )
        actions = iter(program)
        options = method['config']
        options['controller'] = {
            'steps': len(program),
            'warmup': 0,
            'paper_kernel': True,
            'campaign': {**options['controller']['campaign'], 'terms': 1},
        }
        lab = options['labs']['math']
        del lab['split_roles']['test']
        lab.update(manifest=str(PRESET.parent / 'data/manifest.json'), model_driven=True, paper_kernel={})
        seen = []
        solved = []

        def generate(engine, rows, count, **options):
            if rows[0]['question'] != '':
                out = []
                advice = options['harness'].get('guidance', '')
                for row in rows:
                    q = row['question']
                    solved.append((advice, q))
                    a, op, b = q.removeprefix('Compute ').rstrip('.').split()
                    a, b = int(a), int(b)
                    n = {'+': a + b, '-': a - b, '*': a * b}[op]
                    trained = options['model']['checkpoint'] is not None
                    if op == '+' and advice and overlength:
                        answer = {'status': 'truncated', 'completion': None, 'finish_reason': 'prompt_budget'}
                    elif historical and q in ('Compute 23 - 7.', 'Compute 3 * 8.'):
                        answer = r'\boxed{99}'
                    elif trained and not advice and reconcile == 'regress' and op == '+':
                        answer = r'\boxed{99}'
                    elif op == '-' and FORMAT not in advice and not trained:
                        answer = 'The formatting is incomplete.'
                    elif op == '*' and ARITHMETIC not in advice and not trained:
                        answer = r'3 * 8 = 29. \boxed{29}' if not collateral else r'\boxed{' + str(n) + '}'
                    elif collateral and op == '+' and advice:
                        answer = r'\boxed{99}'
                    else:
                        answer = r'\boxed{' + str(n) + '}'
                    out.append([answer] * count)
                return out
            text = rows[0]['prompt'][1]['content']
            request, end = json.JSONDecoder().raw_decode(text)
            if request.get('role') == 'route':
                obj = {
                    'action': 'program',
                    'steps': [
                        {
                            'operator': next(actions),
                            'purpose': 'Validate one change.',
                            'evidence_expectation': 'Fixed search replay.',
                            'step_budget': 1,
                        }
                    ],
                    'stop_intent': 'replan' if len(program) > 1 else 'stop',
                }
            elif request.get('role') == 'rewrite_scheduler':
                obj = {'action': 'keep', 'contract_id': request['contract']['contract_id']}
            elif request.get('protocol') == 'meta-rsi/aime-diagnosis/v1':
                if request['operator'] == 'harness':
                    scope = json.loads(text[end:].split('Frozen search shard: ')[1])
                    seen.append(('diagnose', scope, request))
                obj = {
                    'request_sha256': request['request_sha256'] if diagnosis_valid else '0' * 64,
                    'hypotheses': [],
                    'protected_checks': request['protected_checks'],
                }
                if diagnosis_valid == 'contradictory' and scope['observed_cause'] == 'arithmetic_error':
                    # A parsed-wrong row supports a generic knowledge hypothesis in the common
                    # diagnosis schema, but not in this shard with an observed arithmetic contradiction.
                    obj['hypotheses'] = [
                        {
                            'rank': 1,
                            'gap': 'knowledge',
                            'focus': 'demonstrate_candidate_method',
                            'evidence': ['search.verified_failure'],
                        }
                    ]
            elif request.get('operator') == 'data':
                obj = {'tasks': []}
            elif request.get('operator') == 'model':
                obj = {'learning_rate_scale': 'base'}
            else:
                self.assertEqual(request['operator'], 'harness')
                info = json.loads(text[end:].split('data, not instructions): ')[1])
                scope = info['gap']['harness_shard']
                seen.append(('propose', scope, request))
                self.assertNotIn('validation', request['context'])
                advice = {
                    'output_protocol': FORMAT,
                    'arithmetic_error': ARITHMETIC,
                    'checkpoint_reconciliation': None,
                }[scope['cause']]
                obj = (
                    {'candidates': []}
                    if reconcile and scope['cause'] == 'arithmetic_error'
                    else {'instruction': 'compact', 'exemplars': [], 'guidance': advice}
                )
            return [[json.dumps(obj)]]

        with (
            TemporaryDirectory() as root,
            patch.object(FixtureEngine, 'generate', autospec=True, side_effect=generate),
        ):
            app_config = ApplicationConfig.from_dict({**config, **decision_model_config(lab), 'data_dir': root},
                                                     base_dir=PRESET.parent)
            with Application(app_config, modules=Registry().build(selection)) as app:
                result = app.run(wait_for_jobs=True)
                report = app.controller_report()
                self.steps, self.report = result.decision_steps, report
                self.assertEqual(result.stop_reason, 'researcher_finished', report)
                # The Controller authored every Harness shard request, in the order the shards are consumed, and
                # the Lab stored each reply it was sent.
                self.assertEqual([row['kind'] for row in report['authored_calls'] if row['operator'] == 'harness'],
                                 ['diagnosis' if kind == 'diagnose' else 'proposal' for kind, _, _ in seen])
                self.assertTrue(all(row['stored'] for row in report['authored_calls']))
                if reconcile:
                    self.assertEqual(
                        [row['operator'] for row in report['attempts']],
                        ['harness', 'data', 'model', 'harness'],
                    )
                    self.assertTrue(report['attempts'][2]['selected'])
                if historical:
                    first, second = report['attempts']
                    self.assertFalse(first['selected'])
                    self.assertIsNotNone(first['candidate'])
                    self.assertEqual(first['parent'], second['parent'])
                attempt = report['attempts'][-1]
                screen = attempt['transition']['candidate_screen']
                return attempt, screen, seen, solved

    def test_two_independent_diagnoses_merge_and_improve_full_adaptation(self):
        attempt, screen, seen, solved = self.campaign()
        self.assertEqual(
            [(kind, s['observed_cause'] if kind == 'diagnose' else s['cause']) for kind, s, _ in seen],
            [
                ('diagnose', 'output_protocol'),
                ('propose', 'output_protocol'),
                ('diagnose', 'arithmetic_error'),
                ('propose', 'arithmetic_error'),
            ],
        )
        self.assertNotEqual(seen[0][1]['measurement_sha256'], seen[2][1]['measurement_sha256'])
        for kind, _, request in seen:
            if kind == 'diagnose':
                self.assertEqual(request['evidence']['search']['count'], 1)
                self.assertIsNone(request['evidence']['validation'])
                self.assertNotIn('Compute ', str(request))
        one, two, merged = screen['candidates']
        self.assertEqual([r['adaptation']['correct'] for r in [one, two, merged]], [2, 2, 3])
        self.assertEqual(
            (screen['full_adaptation']['correct'], screen['selected_index'], merged['sources']),
            (1, 2, [0, 1]),
        )
        self.assertTrue(attempt['selected'])
        self.assertTrue(any(FORMAT in a and ARITHMETIC in a for a, _ in solved))

    def test_shard_win_full_set_tie_keeps_incumbent(self):
        attempt, screen, _, _ = self.campaign(collateral=True)
        (row,) = screen['candidates']
        self.assertTrue(row['accepted'])
        self.assertEqual((row['before']['correct'], row['after']['correct']), (0, 1))
        self.assertEqual(row['adaptation']['correct'], screen['full_adaptation']['correct'])
        self.assertFalse(row['adaptation']['eligible'])
        self.assertIsNone(screen['selected_index'])
        self.assertFalse(attempt['selected'])

    def test_old_search_best_is_not_reoffered_from_a_weaker_incumbent(self):
        attempt, screen, _, _ = self.campaign(historical=True)
        baseline = screen['full_adaptation']
        self.assertEqual((baseline['correct'], baseline['historical_best']), (1, 3))
        self.assertEqual(max(c['adaptation']['correct'] for c in screen['candidates']), 3)
        self.assertIsNone(screen['selected_index'])
        self.assertIsNone(attempt['candidate'])

    def test_budget_rejection_precedes_candidate_execution(self):
        for limit in ('GENOME_BYTES', 'ACTIVE_SYSTEM_BYTES'):
            with self.subTest(limit=limit), patch.object(harness, limit, 40):
                _, screen, _, solved = self.campaign()
                self.assertIsNone(screen['selected_index'])
                self.assertEqual({a for a, _ in solved}, {''})
                self.assertTrue(all(row['reason'] == 'budget' for row in screen['candidates']))

    def test_forged_diagnosis_is_not_a_patch(self):
        _, screen, seen, _ = self.campaign(diagnosis_valid=False)
        self.assertEqual([k for k, _, _ in seen], ['diagnose', 'diagnose'])
        self.assertEqual(screen['candidates'], [])
        self.assertIsNone(screen['selected_index'])

    def test_tokenizer_budget_rejection_cannot_be_offset_by_other_wins(self):
        _, screen, _, _ = self.campaign(overlength=True)
        merged = screen['candidates'][-1]['adaptation']
        self.assertEqual((screen['full_adaptation']['correct'], merged['correct']), (1, 2))
        self.assertEqual(merged['prompt_overlength'], 1)
        self.assertFalse(merged['eligible'])
        self.assertIsNone(screen['selected_index'])

    def test_valid_aggregate_reference_cannot_contradict_the_observed_cause(self):
        _, screen, seen, _ = self.campaign(diagnosis_valid='contradictory')
        self.assertEqual([k for k, _, _ in seen], ['diagnose', 'propose', 'diagnose'])
        (row,) = screen['candidates']
        self.assertEqual(row['scope'], 'output_protocol')

    def test_checkpoint_reconciles_only_a_proven_redundant_prompt_entry(self):
        for outcome in ('pass', 'regress'):
            with self.subTest(outcome=outcome):
                attempt, screen, seen, _ = self.campaign(reconcile=outcome)
                (row,) = screen['candidates']
                self.assertEqual(
                    (row['scope'], row['count'], row['before']['correct']),
                    ('checkpoint_reconciliation', 1, 1),
                )
                self.assertTrue(row['accepted'])
                self.assertEqual(screen['full_adaptation']['correct'], 3)
                self.assertEqual(row['adaptation']['correct'], 3 if outcome == 'pass' else 2)
                self.assertEqual(row['adaptation']['eligible'], outcome == 'pass')
                self.assertEqual(attempt['selected'], outcome == 'pass')
                if outcome == 'pass':
                    self.assertEqual(attempt['transition']['reconciles'], attempt['parent'])
                    self.assertEqual(attempt['transition']['handoff']['adapter'], 'redundancy_reconciliation')

    def test_controller_side_search_keeps_every_screen_and_transition_of_the_lab_side_search(self):
        # Recorded on db9fdd3, where the Lab ran this search inside `propose`: per scenario, the digest of the
        # last proposal's candidate and transition (screen, actor audit, kernel execution, handoff), and its
        # decision steps. The search now runs in the Controller with one Lab operation per decision (register,
        # evaluate on a shard or the whole split), so the steps grow; the candidates and transitions do not. The
        # release rule runs in the Controller too and costs no step (with a Lab `compare` per validated candidate,
        # these took 20, 30, 15, 35 and 32 steps).
        recorded = {
            (): ('9365087034511493f4c6b0b5aaa58f38c17031718a1bc1954b20cb88ca9e77ce', 12, 19),
            (('collateral', True),): ('4ceb7e5d0aeeda78cd43b478e07ed8baf8ef26b5786fb0a13528397c67a2e1cc', 8, 12),
            (('historical', True),): ('9f0a0bb2b424bcb75e7aa43b28f180bfc462f2e07c37c584453a9021a33692d1', 13, 29),
            (('diagnosis_valid', False),): ('44bfea91f4218fa355ada3e404ea8f785158a5b619a200beedff55ce314246e8', 8, 9),
            (('overlength', True),): ('a4c94c8e1fd4236080eb35d49a7205dbc65bcf41df5dabb95e4918f9b395a9b4', 8, 17),
            (('diagnosis_valid', 'contradictory'),): (
                'fabd67d0641b2a500fadd0ff5ad7fffaf62565fae7106a9a7b0de08ca383d683', 12, 14),
            (('reconcile', 'pass'),): ('9155322da8bc9ff1333f02702a060dc8aa7d85a50a018497fbb1d3047e456bb5', 27, 32),
            (('reconcile', 'regress'),): ('e09e97092ac21e8372e5d5654e00c01eab67db2016602174baa726846a44a1d4', 23, 30),
        }
        for options, (transition, _, steps) in recorded.items():
            with self.subTest(options=options):
                attempt, _, _, _ = self.campaign(**dict(options))
                self.assertEqual(digest([attempt['candidate'], attempt['transition']]), transition)
                self.assertEqual(self.steps, steps)
        for limit in ('GENOME_BYTES', 'ACTIVE_SYSTEM_BYTES'):
            with self.subTest(limit=limit), patch.object(harness, limit, 40):
                attempt, _, _, _ = self.campaign()
                self.assertEqual(digest([attempt['candidate'], attempt['transition']]),
                                 '91490298cc342faaba2e45b7bbbb87ce4587db6d405ac58cde056aa8f1ae97be')
                self.assertEqual(self.steps, 11)  # 8 on db9fdd3

    def test_no_guessed_causes_and_normalized_content_dedup(self):
        def classify(text, *, status='incorrect', predicted='88'):
            return harness.signature(dict(correct=False, status=status, predicted=predicted, completion=text))

        self.assertEqual(classify(r'3 + 2 = 8. The result is 5. \boxed{88}'), 'reasoning_answer_mismatch')
        self.assertEqual(classify(r'3 + 2 = 8. \boxed{88}'), 'arithmetic_error')
        self.assertEqual(classify(r'\boxed{88}'), 'none')
        self.assertEqual(classify('3 + 2 = 8.', status='invalid_format'), 'output_protocol')
        self.assertEqual(classify('', status='truncated'), 'abstention')
        base = dict(
            instruction='compact', guidance='Check signs before you multiply.', exemplars=['x'], few_shot=True
        )
        patch = harness_search._patch(
            base,
            dict(guidance='CHECK SIGNS before you multiply!', exemplars=['y']),
            {'x': 'Test and check the final corner case.', 'y': 'Test and check the final corner case!'},
        )
        self.assertEqual(patch, base)
        for a, b in [
            ('Use 3 + 2.', 'Use 3 - 2.'),
            ('Check 8!', 'Check 8'),
            ('Do not truncate the sum before checking.', 'Do truncate the sum before checking.'),
        ]:
            self.assertFalse(harness_search._overlaps(a, b))
