"""Run with a Python environment containing the installed wheel, not an editable checkout."""
import json
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from shutil import copytree
import sysconfig
from tempfile import TemporaryDirectory

from rsicomposer import __file__ as installed_package


def main():
    fixture = (Path(installed_package).resolve().parent / 'algorithms' / 'rest_em'
               / 'configs' / 'cpu')
    config = json.loads((fixture / 'rest_em.json').read_text(encoding='utf-8'))
    config['framework']['method']['config']['labs']['math']['manifest'] = str(fixture / 'data' / 'manifest.json')
    cli = Path(sysconfig.get_path('scripts')) / 'rsicomposer'
    # Deliberately do not inherit model keys, PYTHONPATH, or the source working directory.
    env = {'PATH': os.defpath, 'LC_ALL': 'C'}
    with TemporaryDirectory(prefix='rsicomposer-wheel-smoke-') as temp:
        root = Path(temp)
        config['data_dir'] = 'run'
        config_path = root / 'smoke.json'
        config_path.write_text(json.dumps(config), encoding='utf-8')

        def command(*args):
            result = subprocess.run([str(cli), *args], cwd=root, env=env, check=True,
                                    capture_output=True, text=True, timeout=30)
            return json.loads(result.stdout)

        assert 'rest_em' in command('catalog')['methods']
        explanation = command('explain', '--config', str(config_path))
        assert explanation['framework']['method']['name'] == 'rest_em', explanation
        assert not (root / 'run').exists()
        paused = command('run', '--config', str(config_path), '--no-monitor', '--durable',
                         '--max-decision-steps', '4')
        assert paused['status'] == 'step_limit' and paused['cleanup'] == {'status': 'completed'}, paused
        assert paused['effective_run_limits'] == {'rounds': 1, 'max_decision_steps': 4,
                                                   'max_decision_steps_source': 'flag'}, paused
        result = command('resume', '--data-dir', 'run', '--no-monitor')
        assert result['status'] == 'finished' and result['stop_reason'] == 'researcher_finished', result
        assert result['cleanup'] == {'status': 'completed'}, result
        assert result['postprocessing']['snapshot'] == {'status': 'completed'}, result
        assert Path(result['snapshot']).is_dir(), result
        assert result['postprocessing']['controller_report'] == {'status': 'completed'}, result
        assert result['effective_run_limits'] == {'rounds': 1, 'max_decision_steps': 12,
                                                   'max_decision_steps_source': 'saved_config'}, result

        def train_receipt(run):
            receipt, = [event['operation_result'] for event in run['events']
                        if (event.get('operation_result') or {}).get('summary') == 'train completed']
            assert receipt['simulated'] and not receipt['data']['training_performed'], receipt
            return receipt['call_id']

        assert train_receipt(paused) != train_receipt(result), 'the original training operation was replayed'
        assert json.loads((root / 'run' / 'result.json').read_text(encoding='utf-8')) == result

        assert 'meta_rsi' in command('catalog')['methods']
        meta_fixture = fixture.parents[1].parent / 'meta_rsi' / 'configs' / 'cpu'
        meta = json.loads((meta_fixture / 'meta_rsi.json').read_text(encoding='utf-8'))
        options = meta['framework']['method']['config']
        options['labs']['math']['manifest'] = str(meta_fixture / 'data' / 'manifest.json')
        options['controller']['trial_lab']['manifest'] = str(meta_fixture / 'data' / 'meta-manifest.json')
        options['controller']['meta_targets'] = ['schedule']
        meta['data_dir'] = 'meta-run'
        meta_path = root / 'meta.json'
        meta_path.write_text(json.dumps(meta), encoding='utf-8')
        result = command('run', '--config', str(meta_path), '--no-monitor')
        assert result['stop_reason'] == 'researcher_finished', result
        report = result['controller_report']
        assert report['simulated'] and report['meta'][0]['decision'] == 'adopted', report
        assert not report['attempts'][2]['training_performed'], report

        # Exercise the installed cold-start renderer without downloading weights or scoring a benchmark.
        from rsicomposer.algorithms.meta_rsi.aime_run_config import build_config
        from rsicomposer.algorithms.meta_rsi.aime_synthesis import build_exclusion_index
        assert (meta_fixture.parents[1] / 'AIME.md').is_file()
        bundle = copytree(meta_fixture / 'data', root / 'corpus')
        base = root / 'base'; base.mkdir()
        (base / 'config.json').write_text('{}'); (base / 'model.safetensors').touch()
        index = json.dumps(build_exclusion_index(json.loads(line)['prompt'] for line in
                           (bundle / 'test.jsonl').read_text().splitlines())).encode()
        (bundle / 'paper-data-exclusion.json').write_bytes(index)
        (bundle / 'provenance.json').write_text(json.dumps({'paper_data_exclusion_sha256': sha256(index).hexdigest(),
            'manifests': {'manifest.json': sha256((bundle / 'manifest.json').read_bytes()).hexdigest()}}))
        paper = build_config(bundle=bundle, model=base, run=root / 'paper', paper_kernel=True)['framework']['method']
        assert paper['name'] == 'meta_rsi_model' and paper['config']['controller']['paper_kernel'] is True
        assert 'test' in paper['config']['labs']['math']['split_roles'] and 'trial_lab' not in paper['config']['controller']
    print('Installed CLI wheel: durable run/resume, MetaRSI adoption and cold-start AIME configuration passed')


if __name__ == '__main__':
    main()
