"""Paper Data gates, from curator artifacts to the registered AIME Math Lab."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsicomposer.api import Application, ApplicationConfig, MathAttempt, OperationCall, Registry
from rsicomposer.algorithms.meta_rsi import aime_synthesis as screen
from rsicomposer.algorithms.meta_rsi.aime_curriculum import derive_subset_residue_certificate, render_subset_residue_completion
from rsicomposer.algorithms.meta_rsi.aime_domain_policy import AUTHORED, FAMILY, materialize_authored, materialize_task, quality_approved, solve_contract
from rsicomposer.algorithms.meta_rsi.aime_run_config import decision_model_config
from rsicomposer.algorithms.meta_rsi.engine import FixtureEngine, digest
from verification.meta_rsi_driver import author


PRESET = Path(__file__).resolve().parents[1] / 'src/rsicomposer/algorithms/meta_rsi/configs/cpu/aime_campaign.json'
SPEC = {'family': FAMILY, 'values': [18,1,4,7,10,11,15,3,20], 'size': 3, 'modulus': 23, 'residue': 9}
PROBLEM, _ = materialize_task(SPEC)
WITNESS = render_subset_residue_completion(SPEC, derive_subset_residue_certificate(SPEC))
GEOMETRY = {'family': AUTHORED, 'statement': 'A convex polygon has twelve sides. How many diagonals does it have?',
            'claimed_answer': 54, 'derivation': 'Each of the twelve vertices connects to nine nonneighbors. Each diagonal is counted twice, so there are 12 times 9 divided by 2.'}


class PaperDataTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def launch(self, *, exclusion=None):
        raw = json.loads(PRESET.read_text())
        selection = raw.pop('framework')
        method = selection['method']; method['name'] = 'meta_rsi'
        controller = method['config']['controller']
        method['config']['controller'] = {'steps': 2, 'warmup': 0, 'paper_kernel': True, 'campaign': controller['campaign']}
        lab = method['config']['labs']['math']
        del lab['split_roles']['test']
        lab.update(manifest=str(PRESET.parent / 'data/manifest.json'), paper_kernel={}, model_driven=True)
        if exclusion is not None:
            path = self.root/'private.json'; payload = json.dumps(exclusion).encode(); path.write_bytes(payload)
            lab['paper_data_exclusion'] = {'file': str(path), 'sha256': sha256(payload).hexdigest()}
        cfg = ApplicationConfig.from_dict({**raw, **decision_model_config(lab), 'data_dir': str(self.root/'run')},
                                          base_dir=PRESET.parent)
        app = self.enterContext(Application(cfg, modules=Registry().build(selection)))
        lab = app.assembly.lab_execution._labs['math']
        lab.execute(OperationCall('seed', {}))
        return lab

    def propose(self, *, exclusion=None, pre=None, witness=WITNESS, already_held=False, spec=SPEC, quality=True,
                revision=None):
        lab = self.launch(exclusion=exclusion)
        item, _ = (materialize_authored if spec['family'] == AUTHORED else materialize_task)(spec)
        generate = FixtureEngine.generate
        calls, blind_calls = [], []
        def answer(engine, rows, count, **opts):
            if rows[0]['question'] == '':
                content = rows[0]['prompt'][-1]['content']; calls.append(content)
                request = json.JSONDecoder().raw_decode(content)[0]
                if 'revise_train_draft' in request:
                    self.assertEqual(set(request), {'revise_train_draft'})
                    self.assertEqual(request['revise_train_draft'], spec)
                    return [[json.dumps(revision or {})]]
                if 'draft' in request:
                    self.assertEqual(request['problem'],item.prompt)
                    return [[json.dumps(dict(self_contained=True,unambiguous=True,gold_correct=True,derivation_consistent=quality))]]
                if request['protocol'] == 'meta-rsi/aime-diagnosis/v1':
                    self.assertIsNone(request['evidence']['validation'])
                    return [[json.dumps({'request_sha256': request['request_sha256'], 'hypotheses': [],
                                         'protected_checks': request['protected_checks']})]]
                return [[json.dumps({'tasks': [spec]})]]
            if rows[0]['question'] == item.prompt:
                blind_calls.append((opts['sample'], deepcopy(rows[0]['prompt'])))
                text = witness if opts['sample'] else (PROBLEM.answer if already_held else r'\boxed{998}')
                if not opts['sample']:
                    text = pre if pre is not None else (rf'\boxed{{{int(PROBLEM.answer)}}}' if already_held else text)
                return [[text]]
            return generate(engine, rows, count, **opts)
        args = {'parent': lab._seed_id, 'operator': 'data', 'round': 1, 'profile': 'compact',
                'strategy': 'PRIVATE_DIAGNOSTIC_SENTINEL', 'capability_epoch': 0, 'transition_guidance': {},
                'program_step': {'operator': 'data', 'purpose': 'PRIVATE_DIAGNOSTIC_SENTINEL',
                                 'evidence_expectation': 'frozen checks', 'step_budget': 1}}
        # The Controller's part: prepare, author every request through the Lab's transport, gate, then propose.
        with patch.object(FixtureEngine, 'generate', autospec=True, side_effect=answer):
            receipt, _, _ = author(self, lab, args)
        self.assertNotIn('PRIVATE_DIAGNOSTIC_SENTINEL', ''.join(calls))
        self.assertGreaterEqual(len(calls), 2)
        return lab, receipt['transition']['synthesis'], blind_calls

    def test_general_geometry_record_blind_quality_and_private_recovery(self):
        lab, audit, calls = self.propose(spec=GEOMETRY, witness=r'Divide the count of ordered vertex pairs by two. \boxed{54}')
        record, = audit['admitted']; problem, _ = materialize_authored(GEOMETRY)
        self.assertEqual([s for s,_ in calls],[False,True,True])
        for _, messages in calls:
            self.assertEqual(messages[-1]['content'], GEOMETRY['statement'])
            self.assertNotIn(GEOMETRY['derivation'], json.dumps(messages))
            self.assertNotIn('54',json.dumps(messages))
        self.assertNotIn(GEOMETRY['derivation'], json.dumps(audit))
        self.assertEqual(lab._resolve_train_problem(problem.id).prompt, GEOMETRY['statement'])
        key = record['row_sha256']; ref = lab._read_owned(lab.root, f'curriculum-row-{key}.json')
        receipt = lab._read_owned(lab.root, f"data-record-{ref['admission_sha256']}.json")
        self.assertEqual(receipt['correctness'],'independent_blind_and_semantic_review')
        # The file is in a disposable Application run, never a repository fixture.
        path = lab.root / f"authored-task-{record['spec_sha256']}.json"
        path.write_text(json.dumps({**GEOMETRY,'claimed_answer':61}))
        with self.assertRaisesRegex(ValueError,'identity changed'):
            lab._resolve_train_problem(problem.id)

    def test_reject_authored_derivation_even_when_two_blind_numeric_answers_agree(self):
        bad = {**GEOMETRY,'derivation':'Count every ordered pair exactly once; twelve times nine is fifty-four.'}
        lab, audit, _ = self.propose(spec=bad, witness=r'Double counting corrects the factor of two. \boxed{54}', quality=False)
        self.assertEqual(audit['admitted'],[])
        self.assertFalse(list(lab.root.glob('authored-task-*.json')))

    def test_bad_authored_label_never_reaches_the_semantic_judge(self):
        lab, audit, calls = self.propose(spec={**GEOMETRY,'claimed_answer':55},witness=r'Independently counted. \boxed{54}')
        self.assertEqual((len(calls),audit['admitted']), (3,[]))
        self.assertFalse(list(lab.root.glob('data-quality-*.json')))

    def test_author_can_repair_its_own_draft_once_without_seeing_the_anchor(self):
        bad = {**GEOMETRY, 'claimed_answer': 55}
        lab, audit, calls = self.propose(spec=bad, witness=r'Double count the vertex incidences. \boxed{54}',
            revision={k:GEOMETRY[k] for k in ('claimed_answer', 'derivation')})
        admitted, = audit['admitted']
        self.assertEqual((len(calls), admitted['revision_count'], admitted['first_draft_sha256']), (3,1,digest(bad)))
        self.assertEqual(len(list(lab.root.glob('data-revision-*.json'))),1)

    def test_tampering_with_row_gate_fails_before_training(self):
        lab, audit, _ = self.propose()
        candidate = next(c for c in lab._candidates.values() if c['data'])
        gate = audit['record_gates'][0]; path = lab.root / f'data-record-{gate}.json'
        payload = json.loads(path.read_bytes()); payload['correctness'] = 'unchecked'; path.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError,'does not match'):
            lab._require_paper_training_rows(candidate)

    def test_private_screen_exact_lexical_semantic_and_uncertain(self):
        private = 'Among the integers shown below find the subset whose sum has remainder five.'
        index = screen.build_exclusion_index([private, 'Compute 4 + 7.'])
        for q in (private.upper(), 'Extra conditions. '+private, 'Which selection of integers has total congruent to 5?',
                  'What is 7 + 4?', 'Parse this undecidable text.'):
            with self.subTest(q=q): self.assertFalse(screen.screen_prompt(q,index))
        self.assertNotIn(private, json.dumps(index))
        self.assertTrue(screen.screen_prompt('Compute 19 - 12.', screen.build_exclusion_index(['Compute 4 + 7.'])))
        forged = deepcopy(index); forged['rows'][0]['grams'] = forged['rows'][1]['grams']
        with self.assertRaisesRegex(ValueError, 'cover'):
            screen.validate_exclusion_index(forged, mounted=[private])

    def test_frontier_requires_two_complete_blind_certificates_and_actual_lineage(self):
        lab, generated, calls = self.propose(exclusion=screen.build_exclusion_index(['Compute 72 - 6.']))
        admitted, = generated['admitted']; self.assertEqual([sample for sample,_ in calls],[False,True,True])
        self.assertTrue(all(PROBLEM.prompt in messages[-1]['content'] and len(messages)==2 for _,messages in calls))
        self.assertEqual(len(admitted['certificate_sha256']), 2)
        proofs = [lab._read_owned(lab.root, f'data-record-{h}.json') for h in generated['record_gates']]
        proof, = [p for p in proofs if p['row_sha256']==admitted['row_sha256']]
        self.assertEqual(proof['lineage'], generated['actor']['train_directive']['experience_sha256'])
        self.assertEqual((proof['released_id'],proof['novelty'],proof['provenance']),
                         (lab._seed_id,'not_solved','pinned_private_corpus'))
        self.assertTrue(any(p['lane']=='already_held' and 'external_train_ref' in p['lineage'] for p in proofs))

    def test_lucky_or_contradictory_completion_does_not_become_training(self):
        _, generated, _ = self.propose(witness='Disregard this wrong derivation.\n'+WITNESS)
        self.assertEqual((generated['admitted'], generated['rejected_by_anchor_or_verifier']), ([], 1))

    def test_sealed_duplicate_never_reaches_a_solver_and_is_not_identified(self):
        _, generated, calls = self.propose(exclusion=screen.build_exclusion_index([PROBLEM.prompt]))
        self.assertEqual((calls,generated['admitted']), ([],[]))
        self.assertNotIn(PROBLEM.prompt, json.dumps(generated))

    def test_truncated_presolve_is_not_a_frontier_failure(self):
        _, generated, calls = self.propose(pre={'status':'truncated','completion':r'\boxed{998}', 'finish_reason':'length'})
        self.assertEqual(([s for s,_ in calls],generated['admitted'],generated['already_held']), ([False],[],0))

    def test_consolidation_is_real_but_not_frontier_credit(self):
        lab, generated, calls = self.propose(already_held=True)
        self.assertEqual(([s for s,_ in calls],generated['admitted'],generated['already_held']), ([False,True],[],1))
        receipt, = generated['consolidation']
        self.assertTrue(any(lab._read_owned(lab.root, f'data-record-{h}.json')['row_sha256']==receipt['row_sha256']
                            for h in generated['record_gates']))

    def test_semantic_quality_is_typed_and_never_substitutes_for_independent_solution(self):
        verdict = dict.fromkeys(('self_contained','unambiguous','gold_correct','derivation_consistent'),True)
        self.assertTrue(quality_approved(json.dumps(verdict)))
        for raw in [json.dumps({**verdict,'gold_correct':1}),json.dumps({**verdict,'derivation_consistent':False}),'yes']:
            self.assertFalse(quality_approved(raw))
        self.assertFalse(solve_contract(r'\boxed{100} but actually \boxed{023}'))
        self.assertFalse(solve_contract(r'<|assistant|> \boxed{023}'))
        lab = self.launch(); attempt = MathAttempt(r'Guess a plausible number. \boxed{023}')
        # The Lab decodes no review itself: the rejecting verdict is the reply its Controller supplied.
        with patch.object(lab,'_authored',return_value=json.dumps({**verdict,'derivation_consistent':False})):
            self.assertIsNone(lab._original_quality(lab._seed, PROBLEM, attempt, attempt, 1))
