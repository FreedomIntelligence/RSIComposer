"""MetaRSI as an artifact-search Lab: the profile, its Host invariants, `register`/`derive`, and the checks the
Lab applies to a screen its Controller ran (step 2c)."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsicomposer.api import Application, LabToolError, OperationCall, Registry
from rsicomposer.algorithms.meta_rsi import aime_synthesis, authoring, harness_search, paper_harness
from rsicomposer.algorithms.meta_rsi.campaign import campaign_config
from rsicomposer.algorithms.meta_rsi.engine import FixtureEngine
from rsicomposer.algorithms.meta_rsi.lab import MetaRSILab
from rsicomposer.loops.contracts.profiles import get_profile
from rsicomposer.runtime.orchestration.profiles import ProfileBinding
from rsicomposer.runtime.storage.artifacts import InMemoryArtifactStore
from rsicomposer.runtime.storage.files import json_bytes
from verification import meta_rsi_driver as driver
from verification import test_meta_rsi as rule
from verification import test_meta_rsi_model_loop as loop
from verification import test_meta_rsi_authoring as authored
from verification.test_meta_rsi_authoring import ARITHMETIC, FORMAT, _Model, _arithmetic_solver
from verification.test_meta_rsi_model_config import model_config


# Recorded on the previous revision (db9fdd3), where the Lab ran the paper Harness search inside `propose`: the
# merge of the two shard winners of the paper Harness contract (`harness_merge` in the authoring goldens).
MERGED = 'metarsi-e682f2f094673174b3aa25596d65f08df70f74b1b200bed268f4ca105686e314'
MERGED_HARNESS = {'instruction': 'compact', 'few_shot': False, 'exemplars': [], 'guidance': FORMAT + ' ' + ARITHMETIC}
# And the Model fit chosen from the two-recipe portfolio (`paper_data_model`), with the screen it reported.
FIT = 'metarsi-e2b4da1726ce5aa0de3934f9a8ee3a2121ca2db3759a097fd40e03582ca986ca'
FIT_SCREEN = {'candidates': [
    {'checkpoint': '9e4b66f6003e4c99451245d727daa4e219b7ab7770c6cc3ebf2669815b62ab16',
     'recipe_sha256': '58a3be13e179832b0648f709fc717a6beaf1436998bfb61cafd3410626d4994c',
     'search_correct': 3, 'search_count': 3},
    {'checkpoint': '82a4c1ebefc99c56041b0593df1a677e04097eee5ca64b926452f7cb70193bd7',
     'recipe_sha256': 'd268618dadcb105a80e6d32c52eaa3ed2c5540c77e9c3160df0584a57204768c',
     'search_correct': 3, 'search_count': 3}], 'selected_index': 0}


def _diagnosis(request):
    return {'request_sha256': request['request_sha256'], 'hypotheses': [],
            'protected_checks': request['protected_checks']}


class _Labs:
    """A model-driven Lab of a fresh run, launched directly; the scripted model replies at the engine."""

    def setUp(self):
        self.actor = None
        self.enterContext(patch.object(FixtureEngine, 'generate', autospec=True,
                                       side_effect=lambda *args, **options: self.actor(*args, **options)))

    launch = authored.PrepareAndAuthoredTests.launch
    request = staticmethod(authored.PrepareAndAuthoredTests.request)


class ProfileTests(unittest.TestCase):
    def binding(self, config):
        directory = self.enterContext(TemporaryDirectory())
        lab = MetaRSILab(SimpleNamespace(data_dir=directory, models=None, artifacts=InMemoryArtifactStore(),
                                         roles={}), config)
        return lab, ProfileBinding('math', lab, lab.describe())

    def test_every_mode_declares_artifact_search_and_its_catalog_validates(self):
        data = Path(rule.PRESET).parent / 'data'
        roles = {'train': 'train', 'search': 'search', 'validation': 'validation'}
        # A paper Lab mounts a sealed split only with a pinned index of its sealed questions.
        index = Path(self.enterContext(TemporaryDirectory())) / 'exclusion.json'
        index.write_bytes(json_bytes(aime_synthesis.build_exclusion_index(
            [json.loads(line)['prompt'] for line in (data / 'test.jsonl').read_text().splitlines()])))
        exclusion = {'file': str(index), 'sha256': sha256(index.read_bytes()).hexdigest()}
        for name, config, selection in (
                ('rule, sealed split', {'manifest': str(data / 'manifest.json'), 'aime': {},
                                         'split_roles': {**roles, 'test': 'test'}}, True),
                ('rule, development only', {'manifest': str(data / 'manifest.json'), 'aime': {},
                                            'split_roles': roles}, False),
                ('model-driven', {'manifest': str(data / 'manifest.json'), 'aime': {}, 'split_roles': roles,
                                  'model_driven': True}, False),
                ('paper kernel', {'manifest': str(data / 'manifest.json'), 'aime': {}, 'split_roles': roles,
                                  'model_driven': True, 'paper_kernel': {}}, False),
                ('paper kernel, sealed split', {'manifest': str(data / 'manifest.json'), 'aime': {},
                                                'split_roles': {**roles, 'test': 'test'}, 'model_driven': True,
                                                'paper_kernel': {}, 'paper_data_exclusion': exclusion}, True)):
            with self.subTest(mode=name):
                lab, binding = self.binding(config)
                self.assertEqual(lab.profiles(), ('artifact-search/v1',))
                get_profile('artifact-search/v1').validate_catalog(lab.describe())
                self.assertEqual(binding.candidate_fields['evaluate'], ('candidate_id',))
                kinds = [rule.kind for rule in binding.rules]
                # baseline_before('select') always; measured_selection where the Host seals a split: in every mode
                # the `select` request names the candidate it deploys.
                self.assertEqual(kinds, ['sealed_after_finish', 'baseline_before', *(
                    ['measured_selection'] if selection else [])])
                self.assertEqual(binding.candidate_fields.get('select'), ('candidate',) if selection else None)
                names = {spec.name for spec in lab.describe()}
                self.assertTrue({'register', 'evaluate'} <= names)
                self.assertEqual('derive' in names, 'paper_kernel' in config)

    def test_the_host_refuses_selecting_a_candidate_measured_only_on_a_subset(self):
        def customize(method):
            method['controller']['meta_targets'] = []
        with TemporaryDirectory() as directory:
            config, modules = rule.launch(Path(directory) / 'run', customize)
            with Application(config, modules=modules) as app:
                group = app.assembly.lab_execution
                lab = group._labs['math']

                def run(name, **arguments):
                    return group.execute(OperationCall('math.' + name, arguments))

                seed = run('seed').data['candidate_id']
                refused = run('select', candidate=seed)
                self.assertEqual(refused.status.value, 'failed')
                self.assertIn('requires a successful baseline evaluation', refused.error)
                self.assertEqual(run('evaluate', candidate_id=seed, split='validation', indices=None).status.value,
                                 'completed')
                child = run('register', candidate={'parent': seed, 'harness': {
                    'instruction': 'compact', 'few_shot': False}}).data
                self.assertTrue(child['published'] and child['valid'])
                screened = run('evaluate', candidate_id=child['candidate_id'], split='validation', indices=[0])
                self.assertEqual((screened.status.value, screened.data['indices']), ('completed', [0]))
                self.assertEqual(len(screened.data['feedback']), 1)
                # A subset evaluation measures nothing, for the Host or the Lab: no selection, no diagnostic.
                refused = run('select', candidate=child['candidate_id'])
                self.assertEqual(refused.status.value, 'failed')
                self.assertIn('Selection requires a successfully measured candidate', refused.error)
                self.assertNotIn(child['candidate_id'], lab._measured)
                measured = run('evaluate', candidate_id=child['candidate_id'], split='validation', indices=None)
                self.assertEqual(measured.status.value, 'completed')
                self.assertEqual(run('select', candidate=child['candidate_id']).status.value, 'completed')


class RegisterAndDeriveTests(_Labs, unittest.TestCase):
    def test_register_reproduces_the_merged_candidate_and_is_idempotent(self):
        lab = self.launch('paper', _Model(solver=_arithmetic_solver))
        request = {'parent': lab._seed_id, 'harness': MERGED_HARNESS}
        first = lab.execute(OperationCall('register', {'candidate': request})).data
        files = sorted(path.name for path in lab.root.iterdir())
        again = lab.execute(OperationCall('register', {'candidate': deepcopy(request)})).data
        self.assertEqual(first['candidate_id'], MERGED)  # Today's search winner, by content.
        self.assertEqual({k: v for k, v in again.items() if k != 'trial_inputs_sha256'},
                         {k: v for k, v in first.items() if k != 'trial_inputs_sha256'})
        self.assertEqual(sorted(path.name for path in lab.root.iterdir()), files)
        self.assertEqual((first['published'], first['valid'], first['size']['exemplars']), (True, True, 0))
        self.assertEqual(lab._candidate(MERGED)['harness']['revision'], first['revision'])
        # Size facts: over the byte budget the child is reported invalid, and still published.
        with patch.object(paper_harness, 'GENOME_BYTES', 40):
            self.assertFalse(lab.execute(OperationCall('register', {'candidate': request})).data['valid'])
        # A malformed harness or a pin that is not a parent row is refused.
        for harness in ({**MERGED_HARNESS, 'revision': '0' * 64}, {**MERGED_HARNESS, 'exemplars': ['f' * 64]}):
            with self.subTest(harness=sorted(harness)), self.assertRaises(LabToolError):
                lab.execute(OperationCall('register', {'candidate': {'parent': lab._seed_id, 'harness': harness}}))

    def test_derive_reproduces_the_chosen_fit_and_is_idempotent(self):
        root = Path(self.enterContext(TemporaryDirectory())) / 'run'
        config, selection = loop._configuration(root, terms=1, paper_kernel=True)
        actor = loop._ScriptedModel(self, [
            ('route', loop.DATA_MODEL), ('diagnose:data', _diagnosis), ('domain:data', {'tasks': []}),
            ('diagnose:model', _diagnosis),
            ('domain:model', {'candidates': [loop.MODEL_PROPOSAL, {'learning_rate_scale': 'base'}]}),
            ('route', {'action': 'stop'}), ('rewrite_scheduler', {'action': 'keep'})], reject_questions=())
        actor.generate = authored.SOLVE  # The real fixture solver, captured before the engine was patched.
        self.actor = lambda *args, **options: actor.complete(*args, **options)
        with Application(config, modules=Registry().build(selection)) as app:
            self.assertEqual(app.run(wait_for_jobs=True).status, 'finished')
            report = app.controller_report()
            lab = app.assembly.lab_execution._labs['math']
            data, model = report['attempts']
            self.assertEqual((model['candidate'], model['transition']['candidate_screen']), (FIT, FIT_SCREEN))
            ops = [name for name, _ in loop._operations(app)]
            self.assertEqual(ops.count('math.derive'), 2)
            models = sorted(path.name for path in (lab.root / 'models').iterdir())
            chosen = lab._candidate(FIT)['model']['checkpoint']
            fitted = json.loads((lab.root / 'models' / chosen / 'checkpoint.json').read_bytes())
            again = lab.execute(OperationCall('derive', {'parent': data['candidate'], 'change': {
                'operator': 'model', 'recipe': fitted['recipe']['paper_model_plan']['proposal'],
                'round': model['round'], 'profile': 'compact'}})).data
            self.assertEqual((again['candidate_id'], again['checkpoint']), (FIT, chosen))
            self.assertEqual(sorted(path.name for path in (lab.root / 'models').iterdir()), models)  # No new fit.
            with self.assertRaisesRegex(LabToolError, 'Invalid paper Model recipe'):
                lab.execute(OperationCall('derive', {'parent': data['candidate'], 'change': {
                    'operator': 'model', 'recipe': {'learning_rate_scale': 'tenfold'}, 'round': model['round'],
                    'profile': 'compact'}}))
            with self.assertRaisesRegex(LabToolError, 'fresh verified data'):
                lab.execute(OperationCall('derive', {'parent': report['initial'], 'change': {
                    'operator': 'model', 'recipe': {'learning_rate_scale': 'half'}, 'round': 1,
                    'profile': 'compact'}}))


class ScreenGateTests(_Labs, unittest.TestCase):
    """The Lab takes the Controller's choice only when it is the registered child its own records support."""

    def screened(self, round_number=1):
        actor = _Model(harness=lambda gap: {'instruction': 'compact', 'exemplars': [], 'guidance': {
            'output_protocol': FORMAT, 'arithmetic_error': ARITHMETIC}[gap['harness_shard']['cause']]},
            solver=_arithmetic_solver)
        lab = self.launch('paper', actor)
        args = self.request(lab, 'paper', 'harness', round=round_number)
        return lab, args

    def test_propose_refuses_a_choice_or_screen_its_records_do_not_support(self):
        lab, args = self.screened()
        brief = driver.prepare(lab, args)
        search = harness_search.plan(brief, args, scores={}, origins={})
        authored = {}
        for shard in search['shards']:
            messages = authoring.diagnosis_messages(brief, args, shard['view'])
            raw = driver.decode(lab, args['parent'], messages, args['round'])
            authored[authoring.diagnosis_binding(messages, args['round'])] = {'kind': 'diagnosis', 'response': raw}
            diagnosis = authoring.diagnosis_record(brief, args, raw, shard['view'])
            gap = {'harness_shard': shard['view'], 'removable_entries': shard['removable_entries']}
            messages = authoring.domain_messages(brief, args, gap=gap, diagnosis=diagnosis)
            authored[authoring.domain_binding(args, brief['train_protocol_id'], messages)] = {
                'kind': 'proposal', 'response': driver.decode(lab, args['parent'], messages, args['round'])}
        extra = {'prepare_id': brief['prepare_id'], 'authored': authored}
        shards = [{key: shard[key] for key in ('cause', 'indices', 'removable_entries')} for shard in search['shards']]
        gated = lab.execute(OperationCall('gate_authored', {**args, **extra, 'shards': shards})).data
        honest, outcome = driver.screen(lab, args, search, gated)
        self.assertEqual(outcome['chosen'], MERGED)
        merged = outcome['screen']['candidates'][-1]
        forgeries = {
            'a candidate other than the selected trial': {**honest, 'chosen': lab._seed_id},
            'an unregistered child': {**honest, 'chosen': 'metarsi-' + '0' * 64},
            'a misreported full-split score': {**honest, 'screen': {**honest['screen'], 'candidates': [
                *honest['screen']['candidates'][:-1], {**merged, 'adaptation': {**merged['adaptation'], 'correct': 1}}]}},
            'a trial that is no stored proposal': {**honest, 'screen': {**honest['screen'], 'candidates': [
                {**honest['screen']['candidates'][0], 'patch_sha256': '0' * 64}, *honest['screen']['candidates'][1:]]}},
            'a selection of an ineligible trial': {**honest, 'screen': {**honest['screen'], 'selected_index': 0}},
            'a different baseline': {**honest, 'screen': {**honest['screen'], 'full_adaptation': {
                **honest['screen']['full_adaptation'], 'correct': 3}}},
            'shards the gate did not store replies for': {**honest, 'shards': shards[:1]},
        }
        for name, forged in forgeries.items():
            with self.subTest(forgery=name), self.assertRaises(LabToolError):
                lab.execute(OperationCall('propose', {**args, **extra, **forged}))
        self.assertFalse(list(lab.root.glob('proposal-*.json')))
        receipt = lab.execute(OperationCall('propose', {**args, **extra, **honest})).data
        self.assertEqual(receipt['candidate_id'], MERGED)

    def test_gate_refuses_shards_that_do_not_group_one_observed_cause(self):
        lab, args = self.screened()
        brief = driver.prepare(lab, args)
        search = harness_search.plan(brief, args, scores={}, origins={})
        first, second = ({key: shard[key] for key in ('cause', 'indices', 'removable_entries')}
                         for shard in search['shards'])
        for shards in ([{**first, 'indices': first['indices'] + second['indices']}],
                       [{**first, 'cause': 'checkpoint_reconciliation', 'removable_entries': ['exemplar:x']}],
                       [first, first]):
            with self.subTest(shards=shards), self.assertRaises(LabToolError):
                lab.execute(OperationCall('gate_authored', {**args, 'prepare_id': brief['prepare_id'],
                                                            'authored': {}, 'shards': shards}))


class StepBudgetTests(unittest.TestCase):
    def test_emitted_step_budget_covers_the_controller_side_search(self):
        for paper_kernel in (False, True):
            with self.subTest(paper_kernel=paper_kernel), TemporaryDirectory() as directory:
                config = model_config(Path(directory) / 'run', paper_kernel=paper_kernel)
                terms = campaign_config(config['framework']['method']['config']['controller']['campaign'])['terms']
                # A paper Harness proposal may take 6S + 9 steps for S <= 6 shards (aime_run_config.py).
                self.assertEqual(len(paper_harness.SIGNATURES), 6)
                self.assertEqual(config['max_decision_steps'], max(100, terms * (45 * 4 + 16)))


if __name__ == '__main__':
    unittest.main()
