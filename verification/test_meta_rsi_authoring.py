"""MetaRSI authoring: the Lab's brief, and replies authored outside it, keep every id and write-once file."""
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsicomposer.api import Application, ArtifactRef, LabToolError, OperationCall, Registry
from rsicomposer.algorithms.meta_rsi import aime_synthesis, authoring
from rsicomposer.algorithms.meta_rsi.aime_domain_policy import FAMILY, materialize_authored, materialize_task
from rsicomposer.algorithms.meta_rsi.engine import FixtureEngine, digest
from rsicomposer.runtime.storage.files import json_bytes
from verification import test_meta_rsi_model_loop as loop
from verification import test_paper_data_contract as paper_data
from verification import test_paper_harness_contract as paper_harness
from verification import meta_rsi_driver as driver


# Recorded by running these scenarios on commit 6ecffcc, before authoring.py existed (see the module docstring
# of each scenario below). Each file under the Lab's `meta-rsi` directory maps to the SHA-256 of its bytes.
GOLDEN = Path(__file__).resolve().with_name('meta_rsi_authoring_golden.json')
SPEC = {'family': FAMILY, 'values': [18, 1, 4, 7, 10, 11, 15, 3, 20], 'size': 3, 'modulus': 23, 'residue': 9}
GUIDANCE = 'Track intermediate arithmetic signs and check the final integer.'


def _diagnosis(request):
    return {'request_sha256': request['request_sha256'], 'hypotheses': [],
            'protected_checks': request['protected_checks']}


def manifest(root):
    """Every file the Lab wrote, by relative path, with the SHA-256 of its exact bytes."""
    return {path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob('*')) if path.is_file()}


def released(root, report):
    """The release decisions of a run, as the files the Lab wrote when it applied the paired release rule.

    The Controller applies that rule now. Each eligible step comparison is an attempt's `paired_selection`, which
    the Lab stored as `approval-{candidate}-{incumbent}.json`. `term-release-{term}.json` records the `select`
    request, which carries the Controller's term verdict; the Lab stored the same verdict with the request it was
    sent then, `{candidate: working end, term_start, term}`."""
    files = {f"approval-{row['candidate']}-{row['paired_selection']['incumbent']}.json":
             sha256(json_bytes(row['paired_selection'])).hexdigest()
             for row in report['attempts'] if row.get('paired_selection', {}).get('eligible')}
    for path in root.glob('term-release-*.json'):
        request = json.loads(path.read_bytes())
        verdict = request['verdict']
        recorded = {'candidate': verdict['working_end'], 'term_start': request['term_start'], 'term': request['term']}
        files[path.name] = sha256(json_bytes({'verdict': verdict, 'request': recorded})).hexdigest()
    return files


class _Scenarios:
    """The scripted model-driven and paper-kernel runs of the existing contract tests, observed end to end."""

    def _loop(self, script, **options):
        files, _, report, _, _ = loop.ModelMetaRSILoopTests._run(self, script, **options)
        return {'candidates': [report['initial'], *(row['candidate'] for row in report['attempts'])],
                'files': {**manifest(files), **released(files, report)}}

    def _paper_data(self, **options):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        lab, _, _ = paper_data.PaperDataTests.propose(self, **options)
        return {'candidates': sorted(key for key in lab._candidates), 'files': manifest(lab.root)}

    def _paper_harness(self, **options):
        kept = Path(self.enterContext(TemporaryDirectory()))

        @contextmanager
        def keep():
            yield str(kept)

        with patch.object(paper_harness, 'TemporaryDirectory', keep):
            attempt, _, _, _ = paper_harness.PaperHarnessContract.campaign(self, **options)
        root = kept / 'meta-rsi'
        return {'candidates': [attempt['parent'], attempt['candidate']],
                'files': {**manifest(root), **released(root, self.report)}}

    # The paper Data contract helpers launch through these names.
    launch = paper_data.PaperDataTests.launch
    propose = paper_data.PaperDataTests.propose

    def observe(self):
        problem, _ = materialize_task(SPEC)
        stop = [('route', {'action': 'stop'}), ('rewrite_scheduler', {'action': 'keep'})]
        bad = {**paper_data.GEOMETRY, 'claimed_answer': 55}
        return {
            # Model mode: Data with a model-authored task, then Harness guidance.
            'model_data_harness': self._loop([
                ('route', loop._program(('data', 'Collect on fresh train failures.'),
                                        ('harness', 'Propose solving guidance.'))),
                ('domain:data', {'tasks': [SPEC]}),
                ('domain:harness', {'instruction': 'compact', 'exemplars': [], 'guidance': GUIDANCE}),
                *stop], synthetic=problem),
            # Model mode: a vertical rewrite, then staged Data feeding a Model fit, over two terms.
            'model_data_model': self._loop([
                ('route', {'action': 'update_operator', 'operator': 'model'}),
                ('rewrite_operator', loop._rewrite(instruction=loop.ADVICE, profile='detailed')),
                *stop[:1], ('rewrite_scheduler', loop._rewrite(**loop.SCHEDULE_PATCH)),
                ('route', loop.DATA_MODEL), ('domain:data', {'tasks': []}), ('domain:model', loop.MODEL_PROPOSAL),
                stop[1]], terms=2),
            # Paper kernel: Data then a two-recipe Model portfolio.
            'paper_data_model': self._loop([
                ('route', loop.DATA_MODEL), ('diagnose:data', _diagnosis), ('domain:data', {'tasks': []}),
                ('diagnose:model', _diagnosis),
                ('domain:model', {'candidates': [loop.MODEL_PROPOSAL, {'learning_rate_scale': 'base'}]}),
                *stop], paper_kernel=True),
            # Paper kernel: Data whose proposed task the released system already solves.
            'paper_data_held': self._loop([
                ('route', loop._routed('data')), ('diagnose:data', _diagnosis), ('domain:data', {'tasks': [SPEC]}),
                *stop], paper_kernel=True, synthetic=problem, held=True),
            # Paper kernel: one Harness shard with two competing patches.
            'paper_harness_shard': self._loop([
                ('route', loop._routed('harness')), ('diagnose:harness', _diagnosis),
                ('domain:harness', {'candidates': [
                    {'instruction': 'compact', 'exemplars': [], 'guidance': 'Check the integer case bounds.'},
                    {'instruction': 'detailed', 'exemplars': [], 'guidance': 'Recheck arithmetic signs.'}]}),
                *stop], paper_kernel=True),
            # Paper Data: an authored record passes the semantic review.
            'authored_review': self._paper_data(
                spec=paper_data.GEOMETRY, witness=r'Divide the count of ordered vertex pairs by two. \boxed{54}'),
            # Paper Data: an authored record is revised once, then reviewed.
            'authored_revision': self._paper_data(
                spec=bad, witness=r'Double count the vertex incidences. \boxed{54}',
                revision={key: paper_data.GEOMETRY[key] for key in ('claimed_answer', 'derivation')}),
            # Paper Data: a certified frontier record under a pinned private exclusion index.
            'frontier': self._paper_data(exclusion=aime_synthesis.build_exclusion_index(['Compute 72 - 6.'])),
            # Paper Harness: two shards merge.
            'harness_merge': self._paper_harness(),
            # Paper Harness, Data, Model, then a reconciliation shard on the trained adapter.
            'harness_reconcile': self._paper_harness(reconcile='pass'),
        }


def _portable(files):
    """File manifest that does not depend on where the checkout lives.

    A `proposal-*` name digests the Lab binding, which holds the absolute manifest path of this checkout.
    Compare those files by their contents; every other file by name and contents. The files only `prepare`
    and `gate_authored` write (the persisted rollouts a Controller-authored proposal replays) did not exist
    when the goldens were recorded; every recorded file must still be written with the same bytes.
    """
    named = {name: sha for name, sha in files.items() if not name.startswith(('proposal-', *PREPARED))}
    return {**named, 'proposal-*': sorted(sha for name, sha in files.items() if name.startswith('proposal-'))}


# Step 2c (the paper Harness search and the Model recipe choice run in the Controller) changed exactly two file
# families of these runs, and nothing else:
# - MOVED: the search's memory (each winner's full-split score, `harness-score-*`, and its prompt entries'
#   origins, `harness-origins-*`) is the Controller's durable state now; the Lab writes neither file.
# - SCREENED: every candidate a screen evaluates is published by `register` or `derive` (`metarsi-*.json`), and
#   one measured on the whole search split has its frozen search diagnostic (`diagnose-*`), losers included.
# Step 2d (the paired release rule runs in the Controller) wrote its decisions to Controller state instead of the
# `approval-*` files, and the term verdict into the recorded `select` request: `released` maps both back, so each
# recorded release file still has its exact bytes.
MOVED = ('harness-score-', 'harness-origins-')
SEED = 'metarsi-f402f6b543edc48541784a728760543d40b1bf17c41b3da113a231662beb99f9'  # The fixture seed of every run.
SCREENED = re.compile(r'metarsi-[0-9a-f]{64}\.json|diagnose-(metarsi-[0-9a-f]{64})-([0-9a-f]{64})\.json')


class AuthoringGoldenTests(_Scenarios, unittest.TestCase):
    def test_candidate_ids_and_write_once_files_match_the_pre_refactor_runs(self):
        golden = json.loads(GOLDEN.read_text())['scenarios']
        observed = self.observe()
        self.assertEqual(observed.keys(), golden.keys())
        for name, expected in golden.items():
            with self.subTest(scenario=name):
                self.assertEqual(observed[name]['candidates'], expected['candidates'])
                files = observed[name]['files']
                recorded = {path: sha for path, sha in expected['files'].items() if not path.startswith(MOVED)}
                screened = {path for path in files.keys() - recorded.keys()
                            if not path.startswith(('proposal-', *PREPARED)) and SCREENED.fullmatch(path)}
                # Every other recorded file has the same name and bytes, and no other file appeared.
                self.assertEqual(_portable({path: sha for path, sha in files.items() if path not in screened}),
                                 _portable(recorded))
                self.assertFalse([path for path in files if path.startswith(MOVED)])
                # A new diagnostic belongs to a screened candidate, on the search protocol: a recorded diagnostic's
                # protocol other than the validation protocol of the seed's baseline (the seed is measured only there).
                published = {path[:-5] for path in screened if path.startswith('metarsi-')}
                protocols = [(match[1], match[2]) for path in recorded
                             if (match := SCREENED.fullmatch(path)) and match[2]]
                search = {protocol for key, protocol in protocols} - {
                    protocol for key, protocol in protocols if key == SEED}
                for path in screened - {key + '.json' for key in published}:
                    match = SCREENED.fullmatch(path)
                    self.assertIn(match[1], published | set(expected['candidates']))
                    self.assertIn(match[2], search)


if __name__ == '__main__':
    unittest.main()


SOLVE = FixtureEngine.generate
FORMAT = paper_harness.FORMAT
ARITHMETIC = paper_harness.ARITHMETIC
# Files only `prepare` and `gate_authored` write: the persisted rollouts and authored-draft draws.
PREPARED = ('prepare-', 'authored-anchors-')
COMMON = {'protocol', 'simulated', 'prepare_id', 'candidate_id', 'actor_model', 'train_protocol_id', 'context',
          'bounds'}
PAPER = COMMON | {'kernel_state_sha256', 'adapter_context'}
DATA = {'rollout_id', 'public_gap', 'fresh_blind_originals', 'fresh_original_failures', 'capacity_reached'}
BRIEF_KEYS = {
    ('model', 'data'): COMMON | DATA, ('model', 'harness'): COMMON, ('model', 'model'): COMMON,
    ('paper', 'data'): PAPER | DATA | {'observed_behavior_source', 'evidence', 'experience_sha256', 'review_items',
                                       'recovery_admission'},
    # Step 2c: no shards (the Controller forms them); the parent's per-item search observation, its harness and
    # the texts of its verified train rows, which the Controller's search reads.
    ('paper', 'harness'): PAPER | {'rollout_id', 'search_protocol_id', 'scores', 'feedback', 'parent_harness',
                                   'exemplar_texts', 'from_model'},
    ('paper', 'model'): PAPER | {'observed_behavior_source', 'evidence'},
}


def _leaks(value, path='brief'):
    """Paths of fields that would carry a label, a prediction or a completion.

    The one exception is `exemplar_texts`: the parent's verified train trajectories (train role), which a paper
    Harness search compares to merge and deduplicate exemplars."""
    if path == 'brief.exemplar_texts':
        return []
    if isinstance(value, dict):
        return [found for key, item in value.items() for found in (
            [f'{path}.{key}'] if key in ('expected', 'predicted', 'answer', 'label', 'labels', 'completion')
            else _leaks(item, f'{path}.{key}'))]
    if isinstance(value, list):
        return [found for index, item in enumerate(value) for found in _leaks(item, f'{path}[{index}]')]
    return [path] if isinstance(value, str) and '\\boxed' in value else []


class _Model:
    """The model's replies, chosen by request content so that every run of a scenario sees the same ones."""

    def __init__(self, *, tasks=(), harness=None, model=None, quality=True, revision=None, solver=None):
        self.tasks, self.harness, self.model = list(tasks), harness, model
        self.quality, self.revision, self.solver = quality, revision, solver
        self.policy_calls = 0

    def __call__(self, engine, rows, count, **options):
        if rows[0]['question'] != '':
            answer = self.solver(rows, count, options) if self.solver else None
            return answer if answer is not None else SOLVE(engine, rows, count, **options)
        self.policy_calls += 1
        content = rows[0]['prompt'][-1]['content']
        request, end = json.JSONDecoder().raw_decode(content)
        if 'revise_train_draft' in request:
            reply = self.revision or {}
        elif 'draft' in request:
            reply = dict.fromkeys(('self_contained', 'unambiguous', 'gold_correct'), True)
            reply['derivation_consistent'] = self.quality
        elif request.get('protocol') == 'meta-rsi/aime-diagnosis/v1':
            reply = {'request_sha256': request['request_sha256'], 'hypotheses': [],
                     'protected_checks': request['protected_checks']}
        elif request['operator'] == 'data':
            reply = {'tasks': self.tasks}
        elif request['operator'] == 'harness':
            info = json.loads(content[end:].split('data, not instructions): ')[1])
            reply = self.harness(info['gap']) if callable(self.harness) else self.harness
        else:
            reply = self.model
        return [[reply if isinstance(reply, str) else json.dumps(reply)]]


def _arithmetic_solver(rows, count, options):
    """The paper Harness contract's solver: format and arithmetic failures that guidance repairs."""
    out = []
    for row in rows:
        advice = options['harness'].get('guidance', '')
        a, op, b = row['question'].removeprefix('Compute ').rstrip('.').split()
        n = {'+': int(a) + int(b), '-': int(a) - int(b), '*': int(a) * int(b)}[op]
        trained = options['model']['checkpoint'] is not None
        if op == '-' and FORMAT not in advice and not trained:
            answer = 'The formatting is incomplete.'
        elif op == '*' and ARITHMETIC not in advice and not trained:
            answer = r'3 * 8 = 29. \boxed{29}'
        else:
            answer = r'\boxed{' + str(n) + '}'
        out.append([answer] * count)
    return out


def _worked_solver(engine):
    """Fixture solves with a worked line, so a recovered original needs the semantic review."""
    def solve(rows, count, options):
        return [[f'Work it out. {text}' if text.startswith('\\boxed') else text for text in group]
                for group in SOLVE(engine, rows, count, **options)]
    return solve


def _authored_solver(problem, witness):
    def solve(rows, count, options):
        if rows[0]['question'] == problem.prompt:
            return [[witness if options['sample'] else r'\boxed{998}'] * count for _ in rows]
        return None
    return solve


def _synthetic_solver(problem):
    """Two blind draws solve a model-authored task that the current system does not already hold."""
    def solve(rows, count, options):
        if all(row['question'] == problem.prompt for row in rows):
            text = (f'Independent blind draw {options["round_number"]}. \\boxed{{{int(problem.answer)}}}'
                    if options['sample'] else 'No held solution.')
            return [[text] * count for _ in rows]
        return None
    return solve


class PrepareAndAuthoredTests(unittest.TestCase):
    """`prepare`, `gate_authored` and authored replies on the same scripted model, with no decode in the Lab."""

    def setUp(self):
        # Each launch replaces the model; Labs of earlier runs are not called again.
        self.actor = None
        self.enterContext(patch.object(FixtureEngine, 'generate', autospec=True,
                                       side_effect=lambda *args, **options: self.actor(*args, **options)))

    def launch(self, mode, actor):
        root = Path(self.enterContext(TemporaryDirectory())) / 'run'
        config, selection = loop._configuration(root, terms=1, paper_kernel=mode == 'paper')
        self.actor = actor
        self.app = app = self.enterContext(Application(config, modules=Registry().build(selection)))
        lab = app.assembly.lab_execution._labs['math']
        lab.execute(OperationCall('seed', {}))
        return lab

    @staticmethod
    def request(lab, mode, operator, parent=None, **changes):
        args = {'parent': parent or lab._seed_id, 'operator': operator, 'round': 1, 'profile': 'compact',
                'strategy': 'Prefer small verified steps.', **changes}
        if mode == 'paper':
            args.update(capability_epoch=0, transition_guidance={}, program_step={
                'operator': operator, 'purpose': 'Run one operator.', 'evidence_expectation': 'Fixed checks.',
                'step_budget': 1})
        return args

    split = staticmethod(driver.split)

    def prepare(self, lab, args):
        return driver.prepare(lab, args)

    def author(self, lab, args):
        return driver.author(self, lab, args)

    def compare(self, mode, steps, actor, **options):
        """The same steps authored outside the Lab (the Controller's part) on a fresh Lab.

        Before E7 this compared against the Lab decoding the same requests inside `propose`; that path is gone
        (a bare model-driven `propose` is refused), and the goldens recorded from it remain the evidence that
        authored runs keep every candidate id and write-once file."""
        model = deepcopy(actor)
        lab = self.launch(mode, model)
        receipts, parent, stages = [], None, []
        with (patch.object(aime_synthesis, 'check_arithmetic_target', return_value=None)
              if options.get('semantic') else nullcontext()):
            for operator in steps:
                args = self.request(lab, mode, operator, parent)
                # The Lab decodes nothing itself: a bare `propose` is refused, and so is a prepared one that
                # lacks a reply it needs, naming the reply's kind and binding.
                with self.assertRaisesRegex(LabToolError, 'decodes no authored request'):
                    lab.execute(OperationCall('propose', args))
                prepared = {**args, 'prepare_id': self.prepare(lab, args)['prepare_id'], 'authored': {}}
                # Step 2c: a paper Harness proposal learns which replies it needs from the Controller's shards, so
                # without them (and its screen) it is refused for that first.
                with self.assertRaisesRegex(LabToolError, 'supply the authored (quality|diagnosis|proposal) reply '
                                                          'for binding [0-9a-f]{64}|names its screen'):
                    lab.execute(OperationCall('propose', prepared))
                receipt, brief, gated = self.author(lab, args)
                self.assertEqual(receipt['prepare_id'], brief['prepare_id'])
                stages.append(gated)
                receipts.append(receipt)
                parent = receipt['candidate_id'] or parent
        # One decode per authored reply, all of them outside the Lab, and none repeated.
        self.assertEqual(model.policy_calls, sum(len(receipt['authored_sha256']) for receipt in receipts))
        files = {name: value for name, value in manifest(lab.root).items() if not name.startswith(PREPARED)}
        return ([(r['candidate_id'], r.get('reason'), r['transition']) for r in receipts], files,
                model.policy_calls), stages

    def test_model_mode_data_harness_and_model_match_today(self):
        problem, _ = materialize_task(SPEC)
        actor = _Model(tasks=[SPEC], harness={'instruction': 'compact', 'exemplars': [], 'guidance': GUIDANCE},
                       model=loop.MODEL_PROPOSAL, solver=_synthetic_solver(problem))
        (receipts, files, _), _ = self.compare('model', ('data', 'model'), actor)
        self.assertTrue(all(candidate for candidate, _, _ in receipts))
        self.assertEqual(sum(name.startswith('domain-policy-') for name in files), 2)
        (receipts, _, _), _ = self.compare('model', ('harness',), actor)
        self.assertIsNotNone(receipts[0][0])

    def test_paper_data_with_reviewed_recoveries_then_model_portfolio_match_today(self):
        actor = _Model(model={'candidates': [loop.MODEL_PROPOSAL, {'learning_rate_scale': 'base'}]})
        actor.solver = _worked_solver(FixtureEngine())
        (receipts, files, _), _ = self.compare('paper', ('data', 'model'), actor, semantic=True)
        self.assertTrue(all(candidate for candidate, _, _ in receipts))
        self.assertTrue(any(name.startswith('data-quality-') for name in files))
        self.assertTrue(any(name.startswith('curriculum-') for name in files))

    def test_paper_data_authored_draft_is_revised_and_reviewed_through_gate_authored(self):
        bad = {**paper_data.GEOMETRY, 'claimed_answer': 55}
        problem, _ = materialize_authored(bad)
        actor = _Model(tasks=[bad], revision={key: paper_data.GEOMETRY[key] for key in ('claimed_answer', 'derivation')},
                       solver=_authored_solver(problem, r'Double count the vertex incidences. \boxed{54}'))
        (receipts, files, _), stages = self.compare('paper', ('data',), actor)
        self.assertEqual(len(receipts[0][2]['synthesis']['admitted']), 1)
        self.assertEqual(stages, [[['needs_revision'], ['needs_review'], ['approved']]])
        self.assertEqual({name.split('-')[0] + '-' + name.split('-')[1] for name in files if name.startswith('data-')},
                         {'data-quality', 'data-revision', 'data-record'})

    def test_paper_harness_shards_match_today(self):
        actor = _Model(harness=lambda gap: {'instruction': 'compact', 'exemplars': [], 'guidance': {
            'output_protocol': FORMAT, 'arithmetic_error': ARITHMETIC}[gap['harness_shard']['cause']]},
            solver=_arithmetic_solver)
        (receipts, files, _), _ = self.compare('paper', ('harness',), actor)
        self.assertIsNotNone(receipts[0][0])
        self.assertEqual(sum(name.startswith('diagnosis-model-') for name in files), 2)

    def test_prepare_receipt_is_an_allowlisted_brief_and_repeats_exactly(self):
        actor = _Model(tasks=[], model=loop.MODEL_PROPOSAL)
        actor.solver = _worked_solver(FixtureEngine())
        for mode in ('model', 'paper'):
            lab = self.launch(mode, actor)
            with patch.object(aime_synthesis, 'check_arithmetic_target', return_value=None):
                data = self.request(lab, mode, 'data')
                parent = self.author(lab, data)[0]['candidate_id']
                for operator in ('data', 'harness', 'model'):
                    with self.subTest(mode=mode, operator=operator):
                        args = self.request(lab, mode, operator, parent if operator == 'model' else None)
                        brief = self.prepare(lab, args)
                        self.assertEqual(set(brief), BRIEF_KEYS[mode, operator])
                        self.assertEqual(_leaks(brief), [])
                        self.assertEqual(self.prepare(lab, args), brief)
                        if (mode, operator) == ('paper', 'data'):
                            self.assertTrue(brief['review_items'])
                            # Counts and flags only: one admissibility flag per review item.
                            admission = brief['recovery_admission']
                            self.assertEqual(set(admission), {'without_review', 'admissible_if_approved'})
                            self.assertEqual(len(admission['admissible_if_approved']), len(brief['review_items']))
                            self.assertTrue(all(type(flag) is bool for flag in admission['admissible_if_approved']))
                        if 'rollout_id' in brief:
                            self.assertEqual(len(list(lab.root.glob('prepare-*.json'))),
                                             1 + (mode == 'paper' and operator == 'harness'))
            names = {spec.name for spec in lab.describe()}
            self.assertIn('prepare', names)
            self.assertEqual('gate_authored' in names, mode == 'paper')

    def test_host_routes_prepare_with_its_declared_split(self):
        actor = _Model(solver=_worked_solver(FixtureEngine()))
        lab = self.launch('paper', actor)
        with patch.object(aime_synthesis, 'check_arithmetic_target', return_value=None):
            for operator, split in (('data', 'train'), ('harness', 'search'), ('model', None)):
                args = {**self.request(lab, 'paper', operator), **({'split': split} if split else {})}
                with self.subTest(operator=operator):
                    result = self.app.assembly.lab_execution.execute(OperationCall('math.prepare', args))
                    self.assertEqual(result.status.value, 'completed', result.error)
                    self.assertEqual(result.data, self.prepare(lab, args))
        self.assertEqual(actor.policy_calls, 0)

    def test_prepare_is_refused_beyond_the_decode_seed_and_for_a_wrong_split(self):
        lab = self.launch('model', _Model())
        args = self.request(lab, 'model', 'data', round=4097)
        with self.assertRaisesRegex(LabToolError, 'at most 4096'):
            lab.execute(OperationCall('prepare', {**args, 'split': 'train'}))
        with self.assertRaisesRegex(LabToolError, 'at most 4096'):
            lab.execute(OperationCall('propose', {**args, 'authored': {}}))
        with self.assertRaisesRegex(LabToolError, "declares split 'train'"):
            lab.execute(OperationCall('prepare', {**args, 'round': 1, 'split': 'search'}))
        args = self.request(lab, 'model', 'data')
        unprepared = digest({'binding': lab.binding(), 'request': {**args, 'split': 'train'}})
        with self.assertRaisesRegex(LabToolError, 'Run prepare'):
            lab.execute(OperationCall('propose', {**args, 'prepare_id': unprepared}))
        with self.assertRaisesRegex(LabToolError, 'does not name a prepare'):
            lab.execute(OperationCall('propose', {**args, 'prepare_id': '0' * 64}))

    def test_the_lab_decodes_no_authored_request_and_names_each_missing_reply(self):
        actor = _Model(solver=_worked_solver(FixtureEngine()))
        lab = self.launch('paper', actor)
        args = self.request(lab, 'paper', 'data')
        with (patch.object(aime_synthesis, 'check_arithmetic_target', return_value=None),
              patch.object(lab, '_policy_completion', side_effect=AssertionError('the Lab decoded a reply'))):
            with self.assertRaisesRegex(LabToolError, 'decodes no authored request'):
                lab.execute(OperationCall('propose', args))
            brief = lab.execute(OperationCall('prepare', {**args, 'split': 'train'})).data
            item = json.loads(lab.artifacts.read(ArtifactRef(**brief['review_items'][0]['ref'])))
            pin = authoring.quality_pin(brief['candidate_id'], args['round'], authoring.quality_messages(item))
            prepared = {**args, 'prepare_id': brief['prepare_id'], 'authored': {}}
            with self.assertRaisesRegex(LabToolError, f'gate_authored first needs the authored quality reply for '
                                                      f'binding {pin}'):
                lab.execute(OperationCall('gate_authored', prepared))
            with self.assertRaisesRegex(LabToolError, f'supply the authored quality reply for binding {pin}'):
                lab.execute(OperationCall('propose', prepared))
            # A reply of another kind under that binding is not taken for the review.
            wrong = {**prepared, 'authored': {pin: {'kind': 'revision', 'response': '{}'}}}
            with self.assertRaisesRegex(LabToolError, f'binding {pin} is not a quality reply'):
                lab.execute(OperationCall('propose', wrong))
        self.assertEqual(actor.policy_calls, 0)
        self.assertFalse(list(lab.root.glob('data-quality-*.json')))
        # The operation schema says so too: a model-driven `propose` carries the authored replies; with the paper
        # kernel it may also name its screen (step 2c: shards, chosen and screen of a Harness or Model proposal).
        propose, = [spec for spec in lab.describe() if spec.name == 'propose']
        self.assertEqual(set(propose.input_schema['properties']) - set(propose.input_schema['required']),
                         {'prepare_id', 'shards', 'chosen', 'screen'})

    def test_supplied_reply_that_differs_from_a_stored_one_is_superseded(self):
        problem, _ = materialize_task(SPEC)
        actor = _Model(tasks=[SPEC], solver=_synthetic_solver(problem))
        lab = self.launch('model', actor)
        args = self.request(lab, 'model', 'data')
        first, brief, _ = self.author(lab, args)
        (binding, reply), = [(b, r) for b, r in first['authored_sha256'].items()]
        # A crash after the reply was stored but before the proposal was published: the stored reply decides.
        proposal, = lab.root.glob('proposal-*.json')
        proposal.unlink()
        other = {binding: {'kind': 'proposal', 'response': json.dumps({'tasks': []})}}
        with patch.object(lab, '_policy_completion', side_effect=AssertionError('propose decoded a reply')):
            again = lab.execute(OperationCall('propose', {**args, 'prepare_id': brief['prepare_id'],
                                                          'authored': other})).data
        self.assertEqual((again['authored_superseded'], again['authored_sha256']), ([binding], {binding: reply}))
        self.assertEqual((again['candidate_id'], again['transition']), (first['candidate_id'], first['transition']))
        # A binding the Lab never requested is reported, not stored.
        stray = {'0' * 64: {'kind': 'quality', 'response': '{}'}}
        replay = lab.execute(OperationCall('propose', {**args, 'authored': stray})).data
        self.assertEqual((replay['authored_unused'], replay['authored_sha256']), (['0' * 64], {}))

    def test_supplied_replies_are_parsed_under_lab_bounds_exactly_like_its_own(self):
        forged = {'instruction': 'compact', 'exemplars': ['f' * 64], 'guidance': GUIDANCE}
        oversized = {'instruction': 'compact', 'exemplars': [], 'guidance': GUIDANCE, 'note': 'x' * 9000}
        invalid_recipe = {'learning_rate_scale': 'half', 'learning_rate': 9.0}
        for harness in (forged, oversized):
            with self.subTest(harness=sorted(harness)):
                (receipts, _, _), _ = self.compare('model', ('harness',), _Model(harness=harness))
                (candidate, reason, transition), = receipts
                self.assertEqual((candidate, reason, transition['actor']['accepted']),
                                 (None, 'domain_proposal_declined', False))
        (receipts, _, _), _ = self.compare('model', ('data', 'model'), _Model(tasks=[], model=invalid_recipe))
        self.assertEqual(receipts[-1][:2], (None, 'domain_proposal_declined'))
