"""What a person sees when a run or its configuration goes wrong. No model, network or extras."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
ALGORITHMS = SRC / 'rsicomposer' / 'algorithms'
QUICKSTART = ALGORITHMS / 'rest_em' / 'configs' / 'cpu' / 'rest_em.json'
TEMPLATES = ('--plugin', str(SRC / 'rsicomposer' / 'labs' / '_template'), '--plugin', str(ALGORITHMS / '_template'))


class CliFeedbackTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)

    def cli(self, *args):
        # Preset data paths are relative to the checkout root, like the documented commands.
        return subprocess.run([sys.executable, '-B', '-m', 'rsicomposer', *args], cwd=ROOT, capture_output=True,
                              text=True, timeout=120, env={**os.environ, 'PYTHONPATH': str(SRC)})

    def config(self, source, change):
        raw = copy.deepcopy(json.loads(source.read_text(encoding='utf-8')))
        change(raw)
        path = self.temp / f'config-{len(list(self.temp.iterdir()))}.json'
        path.write_text(json.dumps(raw), encoding='utf-8')
        return path

    def test_a_run_whose_work_failed_exits_nonzero_and_says_why(self):
        def unreachable(raw):
            raw['backends']['gpu']['endpoint'] = 'http://127.0.0.1:1/v1'
        run = self.temp / 'run'
        result = self.cli('run', *TEMPLATES, '--data-dir', str(run), '--no-monitor',
                          '--config', str(self.config(ALGORITHMS / '_template' / 'configs' / 'run.json', unreachable)))
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn('1 failed', result.stderr)
        self.assertIn('http://127.0.0.1:1/v1 could not be reached', result.stderr)
        # The run itself ended normally and its summary is still published.
        self.assertEqual(json.loads(result.stdout)['status'], 'finished')
        self.assertTrue((run / 'result.json').is_file())

    def test_template_runs_without_a_model_server_and_marks_receipts_simulated(self):
        for package in (ALGORITHMS, SRC / 'rsicomposer' / 'labs'):
            with self.subTest(package=package.name):
                result = self.cli('run', *TEMPLATES, '--no-monitor', '--data-dir', str(self.temp / package.name),
                                  '--config', str(package / '_template' / 'configs' / 'cpu.json'))
                self.assertEqual(result.returncode, 0, result.stderr)
                receipts = [event['operation_result'] for event in json.loads(result.stdout)['events']
                            if event.get('operation_result')]
                self.assertEqual([receipt['status'] for receipt in receipts], ['completed'] * 3)
                self.assertTrue(all(receipt['simulated'] for receipt in receipts))
                self.assertIn('3 operations, 0 failed', result.stderr)

    def test_configuration_errors_name_the_key(self):
        method = lambda raw: raw['framework']['method']
        cases = [
            (lambda raw: raw.update(max_decision_step=3),
             ('`max_decision_step` in the run config', 'Did you mean `max_decision_steps`?')),
            (lambda raw: method(raw)['config']['controller'].update(iteration=2),
             ('`iteration` in the rest_em Controller config', 'Did you mean `iterations`?', 'Accepted:')),
            (lambda raw: method(raw)['config']['labs']['math'].update(manifst='x'),
             ('`manifst` in the rest_em Lab config', 'Did you mean `manifest`?')),
            (lambda raw: method(raw).update(name='rest_emm'),
             ("Unknown host method: 'rest_emm'", 'Did you mean `rest_em`?', 'rsicomposer catalog')),
            (lambda raw: raw.pop('objective'), ('run config requires `objective`',)),
            (lambda raw: raw.update(backends={'gpu': {'kind': 'chat_completions', 'endpont': 'http://x/v1'}}),
             ('`endpont` in backends.gpu', 'Did you mean `endpoint`?')),
        ]
        for change, expected in cases:
            with self.subTest(expected=expected[0]):
                result = self.cli('explain', '--config', str(self.config(QUICKSTART, change)))
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertNotIn('Traceback', result.stderr)
                for text in expected:
                    self.assertIn(text, result.stderr)

    def test_output_directory_comes_from_the_flag_or_the_config(self):
        path = self.config(QUICKSTART, lambda raw: raw.pop('data_dir'))
        missing = self.cli('explain', '--config', str(path))
        self.assertEqual(missing.returncode, 2)
        self.assertIn('pass --data-dir or set `data_dir`', missing.stderr)
        given = self.cli('explain', '--config', str(path), '--data-dir', str(self.temp / 'out'))
        self.assertEqual(json.loads(given.stdout)['data_dir'], str((self.temp / 'out').resolve()))
        # A relative data_dir resolves from the working directory, like every other path in a run config.
        relative = self.cli('explain', '--config', str(QUICKSTART))
        self.assertEqual(json.loads(relative.stdout)['data_dir'], str(ROOT / 'runs' / 'rest-em-quickstart'))

    def test_a_failed_start_leaves_no_directory_behind(self):
        def missing_manifest(raw):
            raw['framework']['method']['config']['labs']['math']['manifest'] = 'nope/manifest.json'
        run = self.temp / 'run'
        failed = self.cli('run', '--no-monitor', '--data-dir', str(run), '--config',
                          str(self.config(QUICKSTART, missing_manifest)))
        self.assertEqual(failed.returncode, 2, failed.stdout)
        self.assertIn('Lab `manifest` not found', failed.stderr)
        self.assertIn('resolves from the directory the command runs in', failed.stderr)
        self.assertFalse(run.exists())
        retry = self.cli('run', '--no-monitor', '--data-dir', str(run), '--config', str(QUICKSTART))
        self.assertEqual(retry.returncode, 0, retry.stderr)
        again = self.cli('run', '--no-monitor', '--data-dir', str(run), '--config', str(QUICKSTART))
        self.assertEqual(again.returncode, 2)
        self.assertIn('is not empty. Choose a new --data-dir', again.stderr)
        self.assertTrue((run / 'result.json').is_file())

    def test_resume_keeps_the_earlier_result_and_explains_what_cannot_be_resumed(self):
        run = self.temp / 'run'
        paused = self.cli('run', '--no-monitor', '--durable', '--max-decision-steps', '4', '--data-dir', str(run),
                          '--config', str(QUICKSTART))
        self.assertEqual(paused.returncode, 0, paused.stderr)
        self.assertIn('rsicomposer resume --data-dir', paused.stderr)
        first = json.loads((run / 'result.json').read_text(encoding='utf-8'))
        resumed = self.cli('resume', '--no-monitor', '--data-dir', str(run))
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        self.assertEqual(json.loads((run / 'result.1.json').read_text(encoding='utf-8')), first)
        self.assertEqual(json.loads(resumed.stdout)['earlier_results'], ['result.1.json'])

        absent = self.cli('resume', '--data-dir', str(self.temp / 'absent'))
        self.assertEqual(absent.returncode, 2)
        self.assertIn('does not exist', absent.stderr)
        plain = self.temp / 'plain'
        self.assertEqual(self.cli('run', '--no-monitor', '--data-dir', str(plain), '--config', str(QUICKSTART)).returncode, 0)
        not_durable = self.cli('resume', '--data-dir', str(plain))
        self.assertEqual(not_durable.returncode, 2)
        self.assertIn('was not started with `rsicomposer run --durable`', not_durable.stderr)

    def test_no_command_prints_help(self):
        result = self.cli()
        self.assertEqual(result.returncode, 2)
        self.assertIn('rsicomposer catalog', result.stdout)


if __name__ == '__main__':
    unittest.main()
