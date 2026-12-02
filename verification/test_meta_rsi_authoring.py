"""MetaRSI authoring: the Lab's brief, and replies authored outside it, keep every id and write-once file."""
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsicomposer.api import Application, ArtifactRef, LabToolError, OperationCall, Registry
from rsicomposer.algorithms.meta_rsi import aime_synthesis, authoring
from rsicomposer.algorithms.meta_rsi.aime_domain_policy import AUTHORED, FAMILY, materialize_authored, materialize_task
from rsicomposer.algorithms.meta_rsi.engine import FixtureEngine, digest
from verification import test_meta_rsi_model_loop as loop
from verification import test_paper_data_contract as paper_data
from verification import test_paper_harness_contract as paper_harness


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


class _Scenarios:
    """The scripted model-driven and paper-kernel runs of the existing contract tests, observed end to end."""

    def _loop(self, script, **options):
        files, _, report, _, _ = loop.ModelMetaRSILoopTests._run(self, script, **options)
        return {'candidates': [report['initial'], *(row['candidate'] for row in report['attempts'])],
                'files': manifest(files)}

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
        return {'candidates': [attempt['parent'], attempt['candidate']], 'files': manifest(kept / 'meta-rsi')}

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


class AuthoringGoldenTests(_Scenarios, unittest.TestCase):
    def test_candidate_ids_and_write_once_files_match_the_pre_refactor_runs(self):
        golden = json.loads(GOLDEN.read_text())['scenarios']
        observed = self.observe()
        self.assertEqual(observed.keys(), golden.keys())
        for name, expected in golden.items():
            with self.subTest(scenario=name):
                self.assertEqual(observed[name]['candidates'], expected['candidates'])
                self.assertEqual(_portable(observed[name]['files']), _portable(expected['files']))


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
    ('paper', 'data'): PAPER | DATA | {'observed_behavior_source', 'evidence', 'experience_sha256', 'review_items'},
    ('paper', 'harness'): PAPER | {'rollout_id', 'shards'},
    ('paper', 'model'): PAPER | {'observed_behavior_source', 'evidence'},
}


def _leaks(value, path='brief'):
    """Paths of fields that would carry a label, a prediction or a completion."""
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
    """`prepare`, `gate_authored` and authored replies, against today's `propose` on the same scripted model."""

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

    @staticmethod
    def split(lab, operator):
        return ({'split': 'train'} if operator == 'data' else
                {'split': 'search'} if operator == 'harness' and lab.paper_kernel is not None else {})

    def prepare(self, lab, args):
        with patch.object(lab, '_policy_completion', side_effect=AssertionError('prepare decoded a reply')):
            return lab.execute(OperationCall('prepare', {**args, **self.split(lab, args['operator'])})).data

    def author(self, lab, args):
        """A Controller's part: build every request from the brief alone, decode it outside the Lab, then gate
        authored drafts and propose with the replies. The Lab itself must never decode inside these operations."""
        brief = self.prepare(lab, args)
        view = lab._candidate(args['parent'])
        authored, specs = {}, {}

        def ask(kind, binding, messages):
            if binding not in authored:
                authored[binding] = {'kind': kind, 'response': lab._policy_completion(view, messages, args['round'])}
            return authored[binding]['response']

        def review(entry):
            item = json.loads(lab.artifacts.read(ArtifactRef(**entry['ref'])))
            self.assertEqual(digest(item), entry['item_sha256'])
            messages = authoring.quality_messages(item)
            ask('quality', authoring.quality_pin(brief['candidate_id'], args['round'], messages), messages)

        op, paper = args['operator'], lab.paper_kernel is not None
        for entry in brief.get('review_items', ()):
            review(entry)
        wanted = (brief['fresh_original_failures'] and not brief['capacity_reached'] if op == 'data' else
                  brief['context']['data_fresh'] if op == 'model' else True)
        for shard in (brief['shards'] if 'shards' in brief else [None]) if wanted else ():
            view_ = shard['view'] if shard else None
            diagnosis = directive = None
            if paper:
                messages = authoring.diagnosis_messages(brief, args, view_)
                raw = ask('diagnosis', authoring.diagnosis_binding(messages, args['round']), messages)
                diagnosis = authoring.diagnosis_record(brief, args, raw, view_)
                if shard and not diagnosis['accepted']:
                    continue
            gap = ({'harness_shard': view_, 'removable_entries': shard['removable_entries']} if shard else
                   brief['public_gap'] if op == 'data' else None)
            if paper and op == 'data':
                directive = authoring.compose_directive(brief['evidence']['train'], brief['experience_sha256'],
                                                        brief['train_protocol_id'], diagnosis)
                if directive is None:
                    continue
            messages = authoring.domain_messages(brief, args, gap=gap, diagnosis=diagnosis, directive=directive)
            raw = ask('proposal', authoring.domain_binding(args, brief['train_protocol_id'], messages), messages)
            if op == 'data':
                for spec in json.loads(raw).get('tasks', ()):
                    if spec.get('family') == AUTHORED:
                        specs[materialize_authored(spec)[1]['spec_sha256']] = spec
        extra = {'prepare_id': brief['prepare_id'], 'authored': authored}
        stages = []
        while paper and op == 'data' and specs:
            with patch.object(lab, '_policy_completion', side_effect=AssertionError('gate_authored decoded')):
                gated = lab.execute(OperationCall('gate_authored', {**args, **extra})).data
            stages.append([entry['stage'] for entry in gated['authored_specs']])
            before = len(authored)
            for entry in gated['authored_specs']:
                if entry['stage'] == 'needs_review':
                    review(entry['review_item'])
                elif entry['stage'] == 'needs_revision':
                    messages = authoring.revision_messages(specs[entry['spec_sha256']])
                    ask('revision', authoring.revision_binding(brief['candidate_id'], messages, args['round']),
                        messages)
            if len(authored) == before:
                break
        with patch.object(lab, '_policy_completion', side_effect=AssertionError('propose decoded a reply')):
            receipt = lab.execute(OperationCall('propose', {**args, **extra})).data
        self.assertEqual((receipt['authored_superseded'], receipt['authored_unused']), ([], []))
        self.assertEqual(set(receipt['authored_sha256']), set(authored))
        return receipt, brief, stages

    def compare(self, mode, steps, actor, **options):
        """The same steps through today's `propose`, through `prepare` then `propose`, and authored outside."""
        runs = {}
        for path in ('legacy', 'prepared', 'authored'):
            model = deepcopy(actor)
            lab = self.launch(mode, model)
            receipts, parent = [], None
            with (patch.object(aime_synthesis, 'check_arithmetic_target', return_value=None)
                  if options.get('semantic') else nullcontext()):
                for operator in steps:
                    args = self.request(lab, mode, operator, parent)
                    if path == 'legacy':
                        receipt = lab.execute(OperationCall('propose', args)).data
                    elif path == 'prepared':
                        brief = lab.execute(OperationCall('prepare', {**args, **self.split(lab, operator)})).data
                        prepared = {**args, 'prepare_id': brief['prepare_id']}
                        if lab._controller_authors(operator):
                            # The Controller authors this operator: a prepared `propose` never decodes, so
                            # without the replies it is refused, naming what is missing.
                            with self.assertRaisesRegex(LabToolError, 'supply the authored (proposal|diagnosis) '
                                                                      'reply for binding [0-9a-f]{64}'):
                                lab.execute(OperationCall('propose', prepared))
                            receipt, _, _ = self.author(lab, args)
                        else:
                            receipt = lab.execute(OperationCall('propose', prepared)).data
                        self.assertEqual(receipt['prepare_id'], brief['prepare_id'])
                    else:
                        receipt, _, stages = self.author(lab, args)
                        runs.setdefault('stages', []).append(stages)
                    receipts.append(receipt)
                    parent = receipt['candidate_id'] or parent
            files = {name: value for name, value in manifest(lab.root).items() if not name.startswith(PREPARED)}
            runs[path] = ([(r['candidate_id'], r.get('reason'), r['transition']) for r in receipts], files,
                          model.policy_calls)
        legacy = runs['legacy']
        for path in ('prepared', 'authored'):
            with self.subTest(path=path):
                self.assertEqual(runs[path][0], legacy[0])
                self.assertEqual(runs[path][1], legacy[1])
                self.assertEqual(runs[path][2], legacy[2])  # The same number of decodes, wherever they ran.
        return legacy, runs.get('stages')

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
                parent = lab.execute(OperationCall('propose', data)).data['candidate_id']
                for operator in ('data', 'harness', 'model'):
                    with self.subTest(mode=mode, operator=operator):
                        args = self.request(lab, mode, operator, parent if operator == 'model' else None)
                        brief = self.prepare(lab, args)
                        self.assertEqual(set(brief), BRIEF_KEYS[mode, operator])
                        self.assertEqual(_leaks(brief), [])
                        self.assertEqual(self.prepare(lab, args), brief)
                        if (mode, operator) == ('paper', 'data'):
                            self.assertTrue(brief['review_items'])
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
