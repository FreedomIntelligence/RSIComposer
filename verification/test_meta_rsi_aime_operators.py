"""AIME Lab contracts using only CPU fixtures and synthetic adapter bytes."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsicomposer.api import OperationCall, json_bytes
from rsicomposer.algorithms.meta_rsi.engine import ADAPTER_FILES, FixtureEngine, digest
from rsicomposer.algorithms.meta_rsi.lab import MetaRSILab
from rsicomposer.loops.contracts.execution import LabToolError
from rsicomposer.runtime.storage.artifacts import InMemoryArtifactStore


DATA = (Path(__file__).resolve().parents[1] /
        'src/rsicomposer/algorithms/meta_rsi/configs/cpu/data')


def config(*, child=False):
    return {'manifest': str(DATA / ('meta-manifest.json' if child else 'manifest.json')), 'aime': {},
            'split_roles': {'train': 'train', 'search': 'meta_search' if child else 'search',
                            'validation': 'meta_validation' if child else 'validation',
                            **({} if child else {'test': 'test'})}}


def bind(root, options=None):
    return MetaRSILab(SimpleNamespace(data_dir=root, models=None, artifacts=InMemoryArtifactStore()), options or config())


def call(lab, name, **arguments):
    return lab.execute(OperationCall(name, arguments)).data


def propose(lab, candidate, operator, round_number, profile='compact'):
    return call(lab, 'propose', parent=candidate, operator=operator, round=round_number, profile=profile)


def owned_child(parent):
    call_id = 'fixture-owned-nested-call'
    parent = parent.resolve()
    ident = sha256(call_id.encode()).hexdigest()[:32]
    job = parent / 'nested_runs' / ident
    child = job / 'child'
    child.mkdir(parents=True)
    request = {'schema': 1, 'manifest': {'schema': 2}, 'parent_call_id': call_id}
    documents = {
        'request': request,
        'bootstrap': {'schema': 1, 'run_id': ident, 'child_dir': str(child),
                      'host': {'application': {'data_dir': str(parent)}},
                      'manifest': request['manifest'], 'parent_call_id': call_id},
        'descriptor': {'schema': 2, 'job_id': ident, 'request_digest': digest(request)},
    }
    for name, doc in documents.items():
        (job / f'{name}.json').write_bytes(json_bytes(doc))
    return child


class SyntheticAdapterFixture(FixtureEngine):
    """No model imports or weights: exercises the real checkpoint file contract only."""
    name = 'transformers-lora-v1'
    simulated = False

    def __init__(self, _context, base, options):
        self.base, self.options = base, options
        self.fits = []

    def fit(self, rows, *, output, round_number, steps):
        self.fits.append(deepcopy(rows))
        adapter = output / 'adapter'
        adapter.mkdir()
        for name in ADAPTER_FILES:
            (adapter / name).write_bytes(('fixture payload ' + name).encode())
        return {'steps': steps, 'samples': len(rows)}


class AIMEOperatorTests(unittest.TestCase):
    def test_diagnosis_and_selection_require_matched_frozen_dev(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            lab = bind(root)
            seed = call(lab, 'seed')['candidate_id']
            with self.assertRaisesRegex(LabToolError, 'completed frozen'):
                call(lab, 'diagnose', candidate=seed, split='validation')
            with self.assertRaises(LabToolError):
                call(lab, 'diagnose', candidate=seed, split='test')
            evaluated = call(lab, 'evaluate', candidate=seed, split='search')
            signal = call(lab, 'diagnose', candidate=seed, split='search')
            self.assertEqual((signal['candidate_id'], signal['protocol_id'], signal['count'], signal['accuracy']),
                             (seed, evaluated['protocol_id'], 3, 1 / 3))
            self.assertEqual(signal['invalid_format'], 2)
            self.assertNotIn('records', signal)
            self.assertNotIn('evidence_refs', signal)
            with self.assertRaisesRegex(LabToolError, 'requires seed and candidate'):
                call(lab, 'select', candidate=seed)
            call(lab, 'evaluate', candidate=seed, split='validation')
            resumed = bind(root)
            resumed.restore(lab.state())
            self.assertEqual(signal, call(resumed, 'diagnose', candidate=seed, split='search'))
            release = call(resumed, 'select', candidate=seed)['selection_evidence']
            self.assertEqual(release['baseline'], release['candidate'])

    def test_data_to_prompt_and_model_then_replay_and_refresh(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            lab = bind(root)
            seed = call(lab, 'seed')['candidate_id']
            self.assertEqual(propose(lab, seed, 'model', 0)['reason'], 'no_verified_data')
            d0 = propose(lab, seed, 'data', 0)
            self.assertTrue(d0['data_fresh'])
            h = propose(lab, d0['candidate_id'], 'harness', 1)
            self.assertEqual(h['transition']['edges'], ['D→H', 'H→D'])
            self.assertFalse(h['data_fresh'])
            self.assertEqual(propose(lab, h['candidate_id'], 'model', 2)['reason'], 'fresh_data_required')
            d1 = propose(lab, h['candidate_id'], 'data', 2)
            dkey = d1['candidate_id']
            proof = d1['transition']['refresh_proof']
            self.assertEqual((proof['source_candidate_id'], proof['added_count'], proof['cumulative_count']),
                             (h['candidate_id'], 1, 2))
            self.assertEqual(lab._candidate(h['candidate_id'])['harness'], lab._candidate(dkey)['harness'])
            detail = propose(lab, dkey, 'harness', 3, 'detailed')
            revert = propose(lab, detail['candidate_id'], 'harness', 4)
            self.assertFalse(revert['data_fresh'])
            self.assertNotEqual(revert['candidate_id'], dkey)
            unchanged = propose(lab, revert['candidate_id'], 'data', 4)
            self.assertEqual(('no_new_verified_trajectories', False), (unchanged['reason'], unchanged['data_fresh']))
            self.assertEqual(propose(lab, revert['candidate_id'], 'model', 5)['reason'], 'fresh_data_required')
            restored = bind(root)
            restored.restore(lab.state())
            modeled = propose(restored, dkey, 'model', 6)
            self.assertEqual(modeled['transition']['edges'], ['D→M', 'M→D'])
            self.assertEqual(modeled['transition']['refresh_proof'], proof)
            self.assertFalse(modeled['training_performed'])
            self.assertFalse(modeled['data_fresh'])
            self.assertEqual(propose(restored, modeled['candidate_id'], 'model', 7)['reason'], 'fresh_data_required')
            pruned = propose(restored, modeled['candidate_id'], 'harness', 7)
            self.assertEqual(pruned['transition']['edges'], ['M→H', 'H→D'])
            replay = pruned['transition']['replay']
            self.assertTrue(replay['accepted'])
            self.assertEqual(replay['before']['protocol_id'], replay['after']['protocol_id'])
            self.assertEqual(replay['after']['candidate_id'], pruned['candidate_id'])
            model = restored._candidate(modeled['candidate_id'])
            prompt = restored._prompt(restored.datasets['search'][0], model['harness'], model['data'])
            reduced = restored._candidate(pruned['candidate_id'])
            short = restored._prompt(restored.datasets['search'][0], reduced['harness'], reduced['data'])
            self.assertEqual(prompt[1], short[1])
            self.assertNotEqual(prompt[0], short[0])
            self.assertEqual((model['data'], model['model']), (reduced['data'], reduced['model']))

    def test_long_verified_trajectory_is_opt_in_and_not_inserted_into_prompt(self):
        reasoning = 'Arithmetic reasoning. ' * 250
        default = config()
        opt_in = {**default, 'aime': {'max_completion_chars': 8000}}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for settings in (default, opt_in):
                lab = bind(root / ('opt-in' if settings is opt_in else 'default'), settings)
                seed = call(lab, 'seed')['candidate_id']
                legacy = lab.engine.generate
                def long_fixture(prompts, count, **kwargs):
                    result = legacy(prompts, count, **kwargs)
                    return [[reasoning + reply for reply in rows] for rows in result]
                with patch.object(lab.engine, 'generate', side_effect=long_fixture):
                    d = propose(lab, seed, 'data', 0)
                self.assertGreater(d['transition']['rollout']['verifier_correct'], 0)
                if settings is default:
                    self.assertIsNone(d['candidate_id'])
                    self.assertGreater(d['transition']['rollout']['too_long_for_storage'], 0)
                    continue
                self.assertTrue(d['data_fresh'])
                self.assertEqual(d['transition']['rollout']['too_long_for_storage'], 0)
                snap = call(lab, 'snapshot', candidate=d['candidate_id'])['snapshot']
                self.assertTrue(snap['data'][0]['completion'].startswith(reasoning))
                resumed = bind(lab.root.parent, settings)
                resumed.restore(lab.state())
                h = propose(resumed, d['candidate_id'], 'harness', 1)
                self.assertEqual(h['transition']['edges'], ['H→D'])
                self.assertFalse(resumed._candidate(h['candidate_id'])['harness']['exemplars'])

    def test_budget_overlength_is_aggregate_and_cannot_be_training_data(self):
        with TemporaryDirectory() as temporary:
            lab = bind(Path(temporary))
            seed = call(lab, 'seed')['candidate_id']
            with patch.object(lab.engine, 'generate', side_effect=lambda rows, count, **_: [[{
                    'status': 'truncated', 'finish_reason': 'prompt_budget', 'completion': r'\boxed{6}',
                    }] * count for _ in rows]):
                call(lab, 'evaluate', candidate=seed, split='validation')
                signal = call(lab, 'diagnose', candidate=seed, split='validation')
                self.assertEqual((signal['truncated'], signal['prompt_overlength'], signal['invalid_format']), (3, 3, 0))
                self.assertEqual(propose(lab, seed, 'data', 0)['reason'], 'no_new_verified_trajectories')

    def test_adapter_roundtrips_through_owned_children_and_rejects_tampering(self):
        with TemporaryDirectory() as temporary, patch(
                'rsicomposer.algorithms.meta_rsi.lab.TransformersEngine', SyntheticAdapterFixture):
            root = Path(temporary)
            base = root / 'synthetic-base'
            base.mkdir()
            (base / 'config.json').write_text('{}')
            settings = {'engine': 'transformers', 'base_model': str(base)}
            parent = bind(root, {**config(), **settings})
            seed = call(parent, 'seed')['candidate_id']
            fresh = propose(parent, seed, 'data', 0)['candidate_id']
            modeled = propose(parent, fresh, 'model', 1)
            self.assertTrue(modeled['training_performed'])
            rows, = parent.engine.fits
            self.assertEqual([item['role'] for item in rows[0]['prompt']], ['system', 'user'])
            self.assertEqual(set(rows[0]), {'prompt', 'completion'})
            challenger = propose(parent, modeled['candidate_id'], 'data', 2)['candidate_id']
            snap = call(parent, 'snapshot', candidate=challenger)['snapshot']
            self.assertEqual(set(snap), {'schema_version', 'candidate_id', 'base_sha256', 'data', 'harness', 'model'})
            child_cfg = {**config(child=True), **settings, 'initial_snapshot': snap}
            with self.assertRaisesRegex(ValueError, 'owned parent'):
                bind(root / 'not-owned', child_cfg)
            child_root = owned_child(root)
            child = bind(child_root, child_cfg)
            child_seed = call(child, 'seed')
            self.assertEqual(child_seed['candidate_id'], challenger)
            self.assertTrue(child_seed['data_fresh'])
            self.assertEqual(child.final_evaluations(), ())
            child_result = propose(child, challenger, 'model', 3)
            self.assertTrue(child_result['training_performed'])
            self.assertEqual(len(child.engine.fits[0]), len(snap['data']))
            grand_snapshot = call(child, 'snapshot', candidate=child_result['candidate_id'])['snapshot']
            grand_cfg = {**child_cfg, 'initial_snapshot': grand_snapshot}
            grand_root = owned_child(child_root)
            grand = bind(grand_root, grand_cfg)
            self.assertEqual(call(grand, 'seed')['candidate_id'], grand_snapshot['candidate_id'])
            self.assertFalse(call(grand, 'seed')['data_fresh'])
            call(grand, 'evaluate', candidate=grand_snapshot['candidate_id'], split='validation')
            source = child.root / 'models' / grand_snapshot['model']['checkpoint'] / 'adapter' / ADAPTER_FILES[1]
            source.write_bytes(b'changed fixture adapter')
            with self.assertRaisesRegex(ValueError, 'adapter files'):
                bind(grand_root, grand_cfg)
            (base / 'config.json').write_text('{"mutated":true}')
            with self.assertRaisesRegex(ValueError, 'changed after admission'):
                call(child, 'evaluate', candidate=challenger, split='validation')
