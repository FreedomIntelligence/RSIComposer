"""Cold-start paper Method; only the solver/structured model replies are a CPU fixture."""
from dataclasses import asdict
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsicomposer.api import Application, ApplicationConfig, OperationCall, Registry
from rsicomposer.algorithms.meta_rsi.aime_results import require_full_aime, summarize
from rsicomposer.algorithms.meta_rsi.aime_run_config import build_config
from rsicomposer.algorithms.meta_rsi.aime_synthesis import build_exclusion_index
from rsicomposer.algorithms.meta_rsi.engine import FixtureEngine


class PaperAimeEntryTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.base, self.bundle, self.run = (root / name for name in ('base', 'corpus', 'run'))
        self.base.mkdir()
        self.bundle.mkdir()
        (self.base / 'model.safetensors').touch()  # Config rendering must not load weights.
        (self.base / 'config.json').write_text('{}')
        fixture = files('rsicomposer.algorithms.meta_rsi').joinpath('configs/cpu/data')
        for name in ('manifest.json', 'train.jsonl', 'search.jsonl', 'validation.jsonl', 'test.jsonl'):
            copyfile(fixture.joinpath(name), self.bundle / name)
        self.questions = [json.loads(line)['prompt'] for line in (self.bundle / 'test.jsonl').read_text().splitlines()]
        self.index = self.bundle / 'paper-data-exclusion.json'
        self.index.write_text(json.dumps(build_exclusion_index(self.questions)))
        (self.bundle / 'provenance.json').write_text(json.dumps({
            'manifests': {'manifest.json': sha256((self.bundle / 'manifest.json').read_bytes()).hexdigest()},
            'paper_data_exclusion_sha256': sha256(self.index.read_bytes()).hexdigest()}))

    def config(self, **options):
        return build_config(bundle=self.bundle, model=self.base, run=self.run, paper_kernel=True,
                            steps=2, terms=2, **options)

    def test_requires_pinned_corpus_and_rejects_rule_only_switches(self):
        self.assertFalse((self.bundle / 'meta-manifest.json').exists())
        for switches in ({'scheduler_only': True}, {'arm': 'frozen'}, {'controller_harness': True}):
            with self.subTest(switches=switches), self.assertRaises(ValueError):
                self.config(**switches)
        self.index.write_text('[]')
        with self.assertRaisesRegex(ValueError, 'pinned exclusion'):
            self.config()
        (self.bundle / 'manifest.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'pinned parent manifest'):
            self.config()

    def test_cold_start_adoption_and_host_only_final_scores(self):
        raw = self.config()
        method = raw.pop('framework')['method']
        self.assertEqual(method['name'], 'meta_rsi_model')
        options = method['config']; lab = options['labs']['math']
        self.assertTrue(options['controller']['paper_kernel'])
        self.assertNotIn('trial_lab', options['controller'])
        self.assertFalse({'wide_loop', 'initial_snapshot'} & lab.keys())
        self.assertEqual(lab.pop('base_model'), str(self.base))
        self.assertEqual(lab['engine'], 'transformers')
        lab['engine'] = 'fixture'
        generate = FixtureEngine.generate
        phases, sealed_calls = [], []

        def target(engine, rows, count, **kwargs):
            if rows[0]['question']:
                if any(row['question'] in self.questions for row in rows):
                    sealed_calls.append(tuple(phases))
                return generate(engine, rows, count, **kwargs)
            messages = rows[0]['prompt']
            for question in self.questions:
                self.assertNotIn(question, json.dumps(messages))
            request, _ = json.JSONDecoder().raw_decode(messages[-1]['content'])
            role = request['role']; phases.append(role)
            if role == 'route':
                if phases.count(role) == 2:
                    self.assertEqual(request['scheduler']['prefer_axis'], 'vertical')
                reply = {'action': 'stop'}
            else:
                self.assertEqual(role, 'rewrite_scheduler')
                reply = {'action': 'keep', 'contract_id': request['contract']['contract_id']}
                if phases.count(role) == 1:
                    reply.update(action=role, patch={'prefer_axis': 'vertical'}, modified_surfaces=['prefer_axis'],
                        diff=[{'path': 'scheduler.prefer_axis', 'before': 'balanced', 'after': 'vertical'}])
            return [[json.dumps(reply)]]

        with (patch.object(FixtureEngine, 'generate', target), Application(ApplicationConfig.from_dict(raw, base_dir=self.bundle),
                modules=Registry().build({'method': method})) as app):
            result = app.run(wait_for_jobs=True)
            report = app.controller_report()
        self.assertEqual((result.status, result.stop_reason, report['status']), ('finished', 'researcher_finished', 'done'))
        self.assertEqual(phases, ['route', 'rewrite_scheduler'] * 2)
        self.assertEqual(sealed_calls, [tuple(phases)] * 2)
        summary = summarize({**asdict(result), 'controller_report': report})
        self.assertEqual(summary['sealed']['selected']['candidate_id'], report['last_released'])
        self.assertEqual(len(summary['adopted']), 1)
        self.assertFalse(summary['meta_comparisons'][0]['matched'])
        self.assertIsNone(summary['meta_comparisons'][0]['challenger_advantage_pp'])
        with self.assertRaisesRegex(ValueError, 'real Host'):
            require_full_aime(summary)

    def test_denied_sealed_operation_and_step_limit_never_run_final_scoring(self):
        raw = self.config(); raw['max_decision_steps'] = 1
        selection = raw.pop('framework'); math = selection['method']['config']['labs']['math']
        del math['base_model']; math['engine'] = 'fixture'
        with Application(ApplicationConfig.from_dict(raw, base_dir=self.bundle), modules=Registry().build(selection)) as app:
            group = app.assembly.lab_execution
            call = OperationCall('math.evaluate', {'candidate': 'm-' + 'b' * 24, 'split': 'test', 'baseline': True})
            denied = group.execute(call)
            self.assertEqual(denied.status.value, 'failed')
            self.assertIn('sealed split', denied.error)
            result = app.run(wait_for_jobs=True)
            self.assertEqual(result.status, 'step_limit')
            self.assertFalse(any(event.get('operation', {}).get('arguments', {}).get('split') == 'test'
                                 for event in result.events))
