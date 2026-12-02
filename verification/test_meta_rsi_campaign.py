"""Checks for AIME MetaRSI campaign policy and contract boundaries."""
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rsicomposer.api import Application, ApplicationConfig, Registry
from rsicomposer.algorithms.meta_rsi.aime_results import (
    compare, optimizer_evidence, require_full_aime, summarize, summarize_development,
)
from rsicomposer.algorithms.meta_rsi.engine import ADAPTER_FILES, digest, fit_checkpoint
from rsicomposer.algorithms.meta_rsi.aime_run_config import build_config
from rsicomposer.algorithms.meta_rsi.campaign import (
    campaign_config, change_order, diagnose, route, vertical_patch,
)
from rsicomposer.algorithms.meta_rsi.controller import validate_config


class AIMECampaignPolicyTests(unittest.TestCase):
    def test_vertical_patch_touches_only_one_operator_profile(self):
        original = {'data': 'detailed', 'harness': 'compact', 'model': 'compact'}
        revised, difference = vertical_patch(original, 'model')
        self.assertEqual({k for k in original if original[k] != revised[k]}, {'model'})
        self.assertEqual(difference['surface'], 'operators.model.proposal_profile')
        self.assertEqual((difference['before'], difference['after']), ('compact', 'detailed'))
        self.assertEqual(original['model'], 'compact')

    def test_dev_diagnosis_never_introduces_an_inadmissible_operator(self):
        eligible = ['data', 'harness']
        self.assertEqual(route(eligible, diagnose({'count': 6, 'accuracy': .5, 'invalid_format': 3}, eligible)),
                         ['harness', 'data'])
        self.assertEqual(route(eligible, 'training_ready'), eligible)
        self.assertEqual(eligible, ['data', 'harness'])

    def test_horizontal_challenger_prefers_observed_improvement_then_novelty(self):
        order = ['data', 'harness', 'model']
        self.assertEqual(change_order(order, order, [{'operator': 'model', 'gain': .25, 'selected': True}]),
                         ['model', 'data', 'harness'])
        self.assertIsNone(change_order(order, ['data'], []))

    def test_rejects_malformed_terms_and_recursive_trials(self):
        with self.assertRaisesRegex(ValueError, 'term count'):
            campaign_config({'terms': True})
        with self.assertRaisesRegex(ValueError, 'exactly one term'):
            campaign_config({'terms': 2, 'track': 'trial'})
        with self.assertRaisesRegex(ValueError, 'must agree'):
            validate_config({'campaign': {'track': 'trial'}})


PRESET = (Path(__file__).resolve().parents[1] / 'src/rsicomposer/algorithms/meta_rsi/configs/cpu/aime_campaign.json')


class AIMECampaignIntegrationTests(unittest.TestCase):
    def test_campaign_releases_terms_and_probes_next_term_from_same_pinned_state(self):
        raw = json.loads(PRESET.read_text())
        selection = raw.pop('framework')
        opts = selection['method']['config']
        opts['labs']['math']['manifest'] = str(PRESET.parent / 'data/manifest.json')
        opts['controller']['trial_lab']['manifest'] = str(PRESET.parent / 'data/meta-manifest.json')
        with TemporaryDirectory() as temp:
            raw['data_dir'] = str(Path(temp) / 'campaign')
            with Application(ApplicationConfig.from_dict(raw, base_dir=PRESET.parent),
                             modules=Registry().build(selection)) as app:
                result = app.run(wait_for_jobs=True)
                report = app.controller_report()
        self.assertEqual((result.status, result.stop_reason, report['status']),
                         ('finished', 'researcher_finished', 'done'), report)
        self.assertTrue(report['simulated'])
        # Step 2c: the rule-based Controller replays a pruned exemplar itself (register, two search evaluations,
        # then `propose` with the replay), and skips the search evaluation of the child it measured: two such
        # proposals take 72 decision steps instead of 68 on db9fdd3, with the same attempts and transitions.
        replays = [row['transition']['replay'] for row in report['attempts'] if 'replay' in row.get('transition', {})]
        self.assertEqual([replay['accepted'] for replay in replays], [True, True])
        self.assertEqual(result.decision_steps, 72)
        first, second = report['terms']
        self.assertEqual(first['start_id'], report['initial'])
        self.assertEqual(first['released_id'], second['start_id'])
        self.assertEqual(second['released_id'], report['selected'])
        self.assertTrue(all(term['operator_calls'] <= term['operator_budget'] for term in report['terms']))
        self.assertGreater(first['dev_items_scored'], 0)
        models = [r for r in report['attempts'] if r['operator'] == 'model' and r['candidate']]
        self.assertTrue(models, report['attempts'])
        self.assertTrue(all(not r['training_performed'] for r in models))
        first_cross, = [m for m in report['meta'] if m['stage'] == 'cross_term']
        self.assertEqual(first_cross['term'], 1)
        self.assertEqual(first_cross['target'], 'schedule')
        self.assertEqual([r.get('start_id') for r in first_cross['trials']], [second['start_id']] * 2)
        self.assertEqual(first_cross['trials'][0]['allocated_budget'], first_cross['trials'][1]['allocated_budget'])
        vertical = [m for m in report['meta'] if m['stage'] == 'vertical' and 'policy_diff' in m]
        self.assertTrue(vertical)
        self.assertTrue(all(m['policy_diff']['surface'].startswith('operators.') for m in vertical))
        finals = [e for e in result.events if e.get('phase') == 'host_finish']
        self.assertTrue(finals)
        self.assertEqual({e['operation']['arguments']['candidate_id'] for e in finals},
                         {report['initial'], report['selected']})
        summary = summarize({**asdict(result), 'controller_report': report})
        self.assertEqual(summary['terms'][1]['start_id'], second['start_id'])
        self.assertEqual(summary['sealed']['baseline']['candidate_id'], report['initial'])
        changes = summary['task_changes']
        self.assertIn('System Prompt', {a['changed_slot'] for a in changes})
        self.assertTrue(any(a['verified_added'] > 0 and a['selected'] for a in changes))
        self.assertTrue(all(not a['training_performed'] for a in changes))
        interrupted = {**asdict(result), 'controller_report': {**report, 'status': 'advance'},
                       'stop_reason': 'budget_exhausted', 'events': [{'phase': 'host_finish', 'receipt': None}]}
        development = summarize_development(interrupted)
        self.assertTrue(development['development_only'])
        self.assertNotIn('sealed', development)
        self.assertEqual(development['initial_validation']['count'], report['diagnoses'][report['initial']]['count'])
        self.assertEqual(development['task_changes'], changes)
        with self.assertRaisesRegex(ValueError, 'requires a finished campaign'):
            summarize(interrupted)
        control = {**summary, 'track': 'frozen'}
        self.assertEqual(compare([summary], [control])['mean_term2_dev_advantage_pp'], 0)
        with self.assertRaisesRegex(ValueError, 'share a measured S1'):
            terms = [{**summary['terms'][0], 'released_id': 'different'}, summary['terms'][1]]
            compare([summary], [{**control, 'terms': terms}])

    def test_cross_term_adoption_changes_the_second_term_policy(self):
        raw = json.loads(PRESET.read_text())
        selection = raw.pop('framework')
        opts = selection['method']['config']
        opts['labs']['math']['manifest'] = str(PRESET.parent / 'data/manifest.json')
        opts['controller']['trial_lab']['manifest'] = str(PRESET.parent / 'data/meta-manifest.json')
        opts['controller'].update(steps=1, warmup=0, trial_steps=1, meta_targets=['schedule'])
        with TemporaryDirectory() as temp:
            raw['data_dir'] = str(Path(temp) / 'campaign')
            with Application(ApplicationConfig.from_dict(raw, base_dir=PRESET.parent),
                             modules=Registry().build(selection)) as app:
                result = app.run(wait_for_jobs=True)
                report = app.controller_report()
        self.assertEqual(result.stop_reason, 'researcher_finished')
        comparison, = report['meta']
        self.assertEqual((comparison['term'], comparison['stage'], comparison['decision']), (1, 'cross_term', 'adopted'),
                         comparison)
        old, new = comparison['trials']
        self.assertEqual(old['start_id'], new['start_id'])
        self.assertEqual(old['start_id'], report['terms'][1]['start_id'])
        self.assertLess(old['delta'], new['delta'])
        self.assertEqual([t['operators'] for t in report['terms']], [['data'], ['harness']])
        self.assertTrue(report['active_version'])
        run = {**asdict(result), 'controller_report': report}
        summary = summarize(run)
        self.assertEqual(summary['adopted'][0]['target'], 'schedule')
        trial, = summary['meta_comparisons']
        self.assertTrue(trial['matched'])
        self.assertAlmostEqual(trial['challenger_advantage_pp'], 100 * (new['delta'] - old['delta']))
        incomplete = {**comparison, 'decision': 'kept', 'trials': [old, {'error': 'timed out'}]}
        mismatch = {**comparison, 'decision': 'kept', 'trials': [old, {**new, 'allocated_budget': {'seconds': 1}}]}
        for item in (incomplete, mismatch):
            comparison_summary, = summarize({**run, 'controller_report': {**report, 'meta': [item]}})['meta_comparisons']
            self.assertFalse(comparison_summary['matched'])
            self.assertIsNone(comparison_summary['challenger_advantage_pp'])

    def test_full_report_excludes_pilots_missing_exams_and_nonreal_receipts(self):
        def aggregate():
            return {'count': 60, 'correct': 32, 'accuracy': 32 / 60, 'invalid_format': 1, 'truncated': 2,
                    'exams': {f'aime-{year}-{paper}': {'count': 15, 'correct': 8, 'accuracy': 8 / 15}
                              for year in (2025, 2026) for paper in ('i', 'ii')}}

        baseline, selected = aggregate(), aggregate()
        run = {'simulated': False, 'sealed': {'baseline': baseline, 'selected': selected}}
        require_full_aime(run)
        with self.assertRaisesRegex(ValueError, 'two real Host'):
            require_full_aime({**run, 'simulated': True})
        with self.assertRaisesRegex(ValueError, 'two real Host'):
            require_full_aime({**run, 'sealed': {'baseline': baseline}})
        for key, value in (('count', 14), ('correct', 9), ('accuracy', .9)):
            with self.subTest(key=key):
                stamp = selected['exams']['aime-2026-ii']
                original = stamp[key]
                stamp[key] = value
                with self.assertRaises(ValueError):
                    require_full_aime(run)
                stamp[key] = original
        selected['exams']['pilot-aime-2026-ii'] = selected['exams'].pop('aime-2026-ii')
        with self.assertRaisesRegex(ValueError, 'four 15-question'):
            require_full_aime(run)

    def test_numeric_optimizer_evidence_matches_published_checkpoint_and_recipe(self):
        stats = {'steps': 1, 'microsteps': 1, 'samples': 1, 'completion_tokens_seen': 9742,
                 'last_loss': 0.24, 'token_weighted_loss': 0.24, 'elapsed_seconds': 18.5}

        class StubFit:
            simulated = False

            def fit(self, _rows, *, output, **_options):
                adapter = output / 'adapter'
                adapter.mkdir()
                for name in ADAPTER_FILES:
                    (adapter / name).write_bytes(name.encode())
                (output / 'training.json').write_text(json.dumps({**stats, 'private': 'not in receipt'}))
                return {'steps': 1, 'samples': 1}

        with TemporaryDirectory() as temp:
            path = Path(temp)
            root = path / 'meta-rsi'
            root.mkdir()
            proof = {'candidate_id': 'metarsi-' + '1' * 64}
            recipe = {'round': 2, 'steps': 1, 'base_sha256': 'a' * 64, 'label_scope': 'assistant_only',
                      'refresh_sha256': digest(proof)}
            stamp = fit_checkpoint(root / 'models', StubFit(), recipe, [{}])
            candidate = 'metarsi-' + '2' * 64
            (root / f'{candidate}.json').write_text(json.dumps({'model': stamp}))
            row = {'term': 1, 'round': 2, 'operator': 'model', 'candidate': candidate, 'selected': False,
                   'training_performed': True, 'transition': {'refresh_proof': proof, 'training': {
                       'cumulative_count': 1, 'checkpoint': stamp['checkpoint'], 'label_scope': 'assistant_only',
                       'base_sha256': recipe['base_sha256']}}}
            run = {'controller_report': {'simulated': False, 'attempts': [row]}}
            evidence, = optimizer_evidence(run, path)
            self.assertEqual({k: evidence[k] for k in stats}, stats)
            self.assertFalse(evidence['selected'])
            self.assertNotIn('private', evidence)
            record = root / 'models' / stamp['checkpoint'] / 'training.json'
            record.write_text(json.dumps({**stats, 'completion_tokens_seen': False}))
            with self.assertRaisesRegex(ValueError, 'optimizer statistics'):
                optimizer_evidence(run, path)

    def test_config_binder_uses_identical_runtime_and_explicit_arms(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            model, bundle = root / 'model', root / 'bundle'
            model.mkdir(); bundle.mkdir()
            for file in (model / 'config.json', model / 'model.safetensors',
                         bundle / 'manifest.json', bundle / 'meta-manifest.json'):
                file.touch()
            arms = {a: build_config(bundle=bundle, model=model, run=root / a, arm=a, seed=145,
                                    device='cuda', gpu_index=3, model_kind='qwen3_5_moe', thinking=True, max_length=65536,
                                    generation_tokens=1024, generation_batch_size=4)
                    for a in ('adaptive', 'frozen', 'reference', 'model-after-data', 'uniform-admissible')}
            methods = {a: raw['framework']['method']['config'] for a, raw in arms.items()}
            controller = methods['adaptive']['controller']
            self.assertEqual(controller['trial_lab']['model_options'], methods['adaptive']['labs']['math']['model_options'])
            resources = arms['adaptive']['resources']
            self.assertEqual(resources['pools']['aime-gpu']['gpus'], [3])
            self.assertEqual(set(resources['placement']), {'math.rollout', 'math.trainer'})
            self.assertEqual(resources, arms['frozen']['resources'])
            settings = controller['trial_lab']['model_options']
            self.assertEqual((settings['device'], settings['max_length'], settings['max_new_tokens'],
                              settings['generation_batch_size']), ('cuda', 65536, 1024, 4))
            self.assertEqual((settings['model_kind'], settings['enable_thinking']), ('qwen3_5_moe', True))
            self.assertEqual(settings, methods['frozen']['labs']['math']['model_options'])
            self.assertNotIn('rollout_backend', settings)
            alternate = build_config(bundle=bundle, model=model, run=root / 'graph', device='cuda',
                                     model_kind='qwen3_5_moe', rollout_backend='vllm_graph',
                                     max_length=65536, generation_batch_size=16)['framework']['method']['config']
            self.assertEqual(alternate['labs']['math']['model_options']['rollout_backend'], 'vllm_graph')
            self.assertEqual(alternate['controller']['trial_lab']['model_options'],
                             alternate['labs']['math']['model_options'])
            with self.assertRaisesRegex(ValueError, 'rollout_backend'):
                build_config(bundle=bundle, model=model, run=root / 'bad-graph',
                             model_kind='qwen3_5_moe', rollout_backend='vllm_graph')
            self.assertEqual(controller['campaign']['policy_seed'], 145)
            with self.assertRaisesRegex(ValueError, 'cap must leave room'):
                build_config(bundle=bundle, model=model, run=root / 'bad', max_length=1024, generation_tokens=1024)
            self.assertEqual(methods['frozen']['controller']['meta_targets'], [])
            self.assertEqual(methods['reference']['controller']['campaign']['track'], 'reference')
            self.assertEqual(methods['model-after-data']['controller']['order'], ['data', 'model'])
            self.assertEqual(methods['uniform-admissible']['controller']['campaign']['routing'], 'uniform')


if __name__ == '__main__':
    unittest.main()
