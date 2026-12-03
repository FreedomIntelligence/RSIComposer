"""Bind single-sample actor temperature to the wire, measured evidence and adopted version."""
from collections import Counter
import json
import tomllib
import unittest

from rsicomposer.algorithms.drsi.reflection_trial import MANIFEST_SHA256, METRIC, validate_development
from rsicomposer.api import ArtifactRef, load_controller_version
from rsicomposer.runtime.storage.artifacts import FileArtifactStore
from verification import test_reflection_b8_cli as batch
from verification import test_reflection_ten_cli as ten


class ReflectionTemperatureCLITest(unittest.TestCase):
    def run_experiment(self, preset, rounds, temperature):
        with (ten.PRESETS / preset).open('rb') as stream:
            config = tomllib.load(stream)
        options = config['framework']['controller']['config']
        for lab in (options['trial_lab'], config['framework']['labs']['math']['config']):
            self.assertEqual(lab['evaluation_concurrency'], 8)
            if temperature == 0:
                self.assertNotIn('actor_temperature', lab)
            else:
                self.assertEqual(lab['actor_temperature'], temperature)

        # The threaded provider checks each HTTP body, gates/reverses each wave, and
        # supplies a billed truncation and two format failures in every 60-item evaluation.
        harness = batch.ReflectionB8CLITest
        run, report, fixture, rows = harness.run_fixture(self, preset, rounds, 8)
        self.assertEqual(fixture.actor_draws, Counter({(solver, temperature, 1): 60 for solver in fixture.cutoffs}))
        self.assertEqual(len(fixture.cutoffs), 1 + 2 * len(rounds))
        self.assertEqual(Counter(row['benchmark'] for row in rows), {'aime2024': 30, 'aime2025': 30})
        self.assertEqual(fixture.calls, 60 + 123 * len(rounds))

        events = ten.durable_events(run)
        store = FileArtifactStore(run / 'artifacts')
        seed = report['baseline']
        seed_event, = (e for e in events.values() if (e.get('request') or {}).get('call_id') == seed['call_id'])
        trace = json.loads(store.read(ArtifactRef(**seed['trace'])))
        binding = trace['binding']
        self.assertEqual(binding['manifest_sha256'], MANIFEST_SHA256)
        self.assertEqual(binding['runtime']['settings'], {'temperature': temperature, 'max_output_tokens': None,
                                                         'evaluation_concurrency': 8})
        self.assertEqual(set(binding['benchmarks']), {'aime2024', 'aime2025'})
        output = seed_event['output']
        harness.check_trace(self, trace, rows, 6, 8, output['data']['execution_metrics'])
        parameters = {'metric': METRIC, 'evaluation_concurrency': 8}
        args = seed_event['request']['arguments']
        proof = validate_development(seed['instruction'], args, output, trace, actor_temperature=temperature, **parameters)
        self.assertEqual(proof['score'], 6 / 60)
        with self.assertRaisesRegex(ValueError, 'binding'):
            validate_development(seed['instruction'], args, output, trace, actor_temperature=0.7 if temperature == 0 else 0.0, **parameters)

        physical_scopes = {seed['instruction']: ('lab:math', seed['call_id'])}
        for row in report['rounds']:
            for arm in row['arms'].values():
                # Read the immutable version presented by the SelfReflection Lab, independently of its report.
                version = load_controller_version(store, arm['candidate_ref'])
                self.assertEqual(version.version_id, arm['version_id'])
                self.assertEqual(version.config['config'], arm['config'])
                self.assertEqual(arm['config'].get('actor_temperature', 0.0), temperature)
                self.assertEqual(arm['config']['evaluation_concurrency'], 8)
                solver = arm['development']['instruction']
                envelope = json.loads(store.read(ArtifactRef(**arm['development']['trace'])))
                child = run / 'nested_runs' / arm['terminal']['child_run_id']
                measurement, = (e for e in ten.load(child / 'worker_result.json')['evidence']
                                if (e.get('request') or {}).get('name') == 'math.evaluate')
                self.assertEqual(measurement['request']['call_id'], arm['development']['call_id'])
                self.assertEqual(envelope['content']['binding'], binding)
                self.assertEqual(envelope['content']['candidate']['instruction'], solver)
                harness.check_trace(self, envelope['content'], rows, fixture.cutoffs[solver], 8,
                                    measurement['output']['data']['execution_metrics'])
                start = arm['calls']['start']
                physical_scopes[solver] = ('nested:' + start, start)
                harness.check_actor_accounts(self, child / 'child', {solver: ('lab:math', measurement['request']['call_id'])}, rows)
        harness.check_actor_accounts(self, run, physical_scopes, rows)
        return report, events, fixture

    def test_ten_native_rounds_sample_each_actor_once_at_point_seven(self):
        rounds = [ten.Round(ten.RULE_A, 12, 24, 'new'), ten.Round(ten.RULE_C, 36, 30, 'old'),
                  *[ten.Round(ten.RULE_C, 12, 30, 'incumbent') for _ in range(8)]]
        report, events, fixture = self.run_experiment('aime_reflection10_t07_batch8.toml', rounds, 0.7)
        self.assertEqual((report['total_rounds'], report['rounds_completed'], fixture.calls), (10, 10, 1290))
        self.assertEqual([tag for tag, _ in fixture.proposals], [ten.RULE_CALL, ten.SOLVER_CALL, ten.SOLVER_CALL] * 10)
        first, second, *later = report['rounds']
        adopted, = (e for e in events.values() if e['kind'] == 'controller_adopted')
        self.assertEqual(adopted['event_id'], first['adoption']['event_id'])
        self.assertEqual(adopted['output']['controller_version'], first['arms']['new']['version_id'])
        self.assertEqual(first['adoption']['candidate_ref'], first['arms']['new']['candidate_ref'])
        self.assertEqual((first['selection']['instruction'], first['selection']['score']), (ten.instruction(1, 'new'), 24 / 60))
        self.assertEqual((second['selection']['instruction'], second['selection']['score']), (ten.instruction(2, 'old'), 36 / 60))
        for previous, row in zip(report['rounds'], report['rounds'][1:]):
            selected = previous['selection']
            self.assertEqual(row['incumbent'], selected)
            self.assertEqual(row['parent_version'], adopted['output']['controller_version'])
            self.assertEqual(row['adoption']['status'], 'not_requested')
            start = (row['round'] - 1) * 3
            for (_, payload), rule in zip(fixture.proposals[start:start + 3], (ten.RULE_A, ten.RULE_A, ten.RULE_C)):
                self.assertEqual((payload['incumbent'], payload['mutation_rule']), (selected['instruction'], rule))
            for arm in row['arms'].values():
                self.assertEqual(arm['config']['baseline']['call_id'], selected['evaluation_call_id'])
                self.assertEqual(arm['config']['baseline']['score'], selected['score'])
        self.assertTrue(all(row['selection'] == second['selection'] for row in later))
        self.assertEqual((report['current_rule'], report['current_version'], report['selection']),
                         (ten.RULE_A, adopted['output']['controller_version'], second['selection']))

    def test_omitted_actor_temperature_reaches_parent_and_child_at_zero(self):
        self.run_experiment('aime_reflection10_batch8.toml', [ten.Round(ten.RULE_A, 12, 24, 'new')], 0.0)


if __name__ == '__main__':
    unittest.main()
