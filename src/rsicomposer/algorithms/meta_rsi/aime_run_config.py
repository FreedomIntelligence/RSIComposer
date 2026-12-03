"""Emit fully bound AIME experiment configs without loading a model or running it."""
import argparse
from copy import deepcopy
from importlib.resources import files
import json
from pathlib import Path

from .campaign import campaign_config
from .controller import NAME as METHOD_NAME, validate_config
from .lab import validate_config as validate_lab


ARMS = ('adaptive', 'frozen', 'reference', 'data', 'prompt', 'model-after-data', 'fixed-order',
         'uniform-admissible', 'diagnostic-router')
ENGINE_BACKEND = 'math_engine'


def decision_model_config(lab):
    """The run-config entries a model-driven run needs for its decision calls.

    The Controller calls the model under improvement through the host, and the
    Math Lab serves that model from its own engine: a backend of kind `lab`,
    and `roles.decision_maker` bound to it. The role's revision names the base
    weights; the host admits each trained adapter as a further revision.
    """
    from .engine import FixtureEngine
    model = Path(lab['base_model']).name if lab.get('engine', 'fixture') == 'transformers' else FixtureEngine.name
    return {'backends': {ENGINE_BACKEND: {'kind': 'lab'}},
            'roles': {'decision_maker': {'backend_id': ENGINE_BACKEND, 'model_id': model, 'revision': 'base'}}}


def model_driven_config(config, *, paper_kernel=False, steps=4):
    """Switch an emitted AIME config to the target-driven Controller, optionally with the paper kernel."""
    from .model_controller import validate_model_config
    from .model_policy import seed_scheduler

    config = deepcopy(config)
    if Path(config['data_dir']).exists():
        raise ValueError('Model-driven validation requires a new run directory')
    method = config['framework']['method']
    method['name'] = METHOD_NAME
    options = method['config']
    old, lab = options['controller'], options['labs']['math']
    # Per proposal at most 45 steps, the worst case of a paper Harness proposal, whose search now runs in the
    # Controller with one Lab operation per decision: an admission of the parent's adapter, prepare, gate_authored,
    # then for S <= 6 shards (one per observed failure cause, len(paper_harness.SIGNATURES)) of at most two patches
    # each at most 2S + 1 register (with the merge), 2S shard evaluations and 2S + 1 whole-split evaluations, then
    # propose, validation, compare and diagnose (its search evaluation was the screen's): 6S + 9. A paper Model
    # proposal takes at most 11 (prepare, gate_authored, two derive, two evaluate, propose, validation, compare,
    # diagnose and one host.admit_model for a newly selected adapter), and at most 12 with the host.retire_model
    # of that adapter at a later term boundary; a paper Data proposal at most 7 (the admission, prepare, four
    # gate_authored reports (MAX_GATES) and propose). Per term add the release, its confirmation and an adoption.
    # Model calls run inside decide() and cost none: the decision calls and every request the Controller authors
    # (reviews, diagnoses, proposals, revisions; per paper Data proposal at most one review per train recovery,
    # two, and three per authored draft) count against budget.model_calls instead.
    config['max_decision_steps'] = max(100, campaign_config(old['campaign'])['terms'] * (45 * steps + 16))
    lab['model_driven'] = True
    for section, entries in decision_model_config(lab).items():
        for name in config.get(section, {}).keys() & entries.keys():
            raise ValueError(f'The config already defines `{section}.{name}`; a model-driven run binds it to the '
                             'engine that the Math Lab serves')
        config[section] = {**config.get(section, {}), **entries}
    options['controller'] = {'warmup': 0, 'steps': steps, 'campaign': old['campaign'], 'scheduler': seed_scheduler(
        old['order'], operator_budget=steps, evidence='ledger',
        diagnostics=('candidate_validation' if paper_kernel else
                     'Probe observed training gaps. Prefer testing an eligible fresh Data→Model chain before spending the last slots.'),
        prefer_axis='balanced', original=paper_kernel)}
    if paper_kernel:
        lab['paper_kernel'] = {}
        options['controller']['paper_kernel'] = True
    validate_lab(lab)
    validate_model_config(options['controller'])
    return config


def build_config(*, bundle, model, run, arm='adaptive', terms=None, steps=None, seed=23,
                 device='cpu', gpu_index=None, model_kind=None, thinking=False, generation_tokens=None, max_length=2048,
                 generation_batch_size=None, rollout_backend=None, scheduler_only=False, data_policy='rollout',
                 max_completion_chars=None, controller_harness=False, paper_kernel=False):
    if arm not in ARMS or type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError('Choose a known AIME arm and an unsigned 32-bit seed')
    if paper_kernel and (arm != 'adaptive' or scheduler_only or controller_harness or data_policy != 'rollout'):
        raise ValueError('The paper kernel runs its own adaptive scheduler and target-authored Data policy')
    if steps is not None and (type(steps) is not int or not 1 <= steps <= 24):
        raise ValueError('Set an integer proposal horizon between 1 and 24')
    if type(max_length) is not int or not 64 <= max_length <= 65536:
        raise ValueError('Set a local context window between 64 and 65536 tokens')
    if generation_tokens is not None and (type(generation_tokens) is not int or not 1 <= generation_tokens < max_length):
        raise ValueError('Generation cap must leave room for the prompt in the selected context window')
    if generation_batch_size is not None and (type(generation_batch_size) is not int or not 1 <= generation_batch_size <= 16):
        raise ValueError('Set a generation batch size between 1 and 16')
    if gpu_index is not None and (device != 'cuda' or type(gpu_index) is not int or gpu_index < 0):
        raise ValueError('A physical GPU index must be non-negative and requires CUDA')
    preset = files(__package__).joinpath('configs/aime.json')
    config = json.loads(preset.read_text(encoding='utf-8'))
    if device == 'cuda':
        # Child trials inherit the same single-GPU Host placement.
        index = 0 if gpu_index is None else gpu_index
        config['resources'] = {'executor': 'local',
            'pools': {'aime-gpu': {'nodes': 1, 'gpus': [index], 'gpus_per_node': 1}},
            'placement': {role: {'pool': 'aime-gpu', 'gpus': 1} for role in ('math.rollout', 'math.trainer')}}
    method = config['framework']['method']['config']
    policy, lab = method['controller'], method['labs']['math']
    base, data = Path(model).expanduser().resolve(strict=True), Path(bundle).expanduser().resolve(strict=True)
    if not (base / 'config.json').is_file() or not any((base / name).is_file() for name in (
            'model.safetensors', 'model.safetensors.index.json')):
        raise ValueError('Model directory must contain local Transformers config and safetensors')
    mounts = [(lab, 'manifest.json')]
    if not paper_kernel:
        mounts.append((policy['trial_lab'], 'meta-manifest.json'))
    for options, manifest in mounts:
        if not (data / manifest).is_file():
            raise ValueError(f'AIME bundle lacks the prepared manifest {manifest}')
        options['base_model'] = str(base)
        options['manifest'] = str(data / manifest)
        options['model_options'].update(seed=seed, device=device, max_length=max_length)
        if model_kind is not None:
            options['model_options']['model_kind'] = model_kind
        if thinking:
            options['model_options']['enable_thinking'] = True
        if generation_batch_size is not None:
            options['model_options']['generation_batch_size'] = generation_batch_size
        if rollout_backend is not None:
            options['model_options']['rollout_backend'] = rollout_backend
        options['aime']['data_policy'] = data_policy
        if max_completion_chars is not None:
            options['aime']['max_completion_chars'] = max_completion_chars
        if generation_tokens is not None:
            options['model_options']['max_new_tokens'] = generation_tokens
        if options['model_options']['max_new_tokens'] >= max_length:
            raise ValueError('Generation cap must leave room for the prompt in the selected context window')
    campaign = policy['campaign']
    campaign['policy_seed'] = seed
    if terms is not None:
        campaign['terms'] = terms
    if steps is not None:
        policy.update(steps=steps, warmup=min(policy['warmup'], steps - 1), trial_steps=min(steps, 6))
    if scheduler_only:
        policy['meta_targets'] = [target for target in policy['meta_targets'] if target == 'schedule']
    if controller_harness and arm == 'adaptive':
        policy['meta_targets'].append('controller_harness')
    if arm != 'adaptive':
        campaign['track'] = 'reference' if arm == 'reference' else 'frozen'
        policy['meta_targets'] = []
    if arm == 'reference':
        campaign['terms'] = 1
    elif arm == 'data':
        policy['order'] = ['data']
    elif arm == 'prompt':
        policy['order'] = ['harness']
    elif arm == 'model-after-data':
        policy['order'] = ['data', 'model']
    elif arm == 'fixed-order':
        policy['order'] = ['data', 'model', 'harness']
    elif arm == 'diagnostic-router':
        campaign['routing'] = 'diagnostic'
    elif arm == 'uniform-admissible':
        campaign['routing'] = 'uniform'
    config['data_dir'] = str(Path(run).expanduser().resolve())
    if paper_kernel:
        from .engine import file_hash
        index = data / 'paper-data-exclusion.json'
        source = data / 'provenance.json'
        if not source.is_file() or source.is_symlink():
            raise ValueError('AIME paper kernel requires provenance from prepare_aime')
        provenance = json.loads(source.read_bytes())
        manifest = data / 'manifest.json'
        if manifest.is_symlink() or file_hash(manifest) != provenance.get('manifests', {}).get(manifest.name):
            raise ValueError('AIME paper kernel requires the pinned parent manifest from prepare_aime')
        pin = provenance.get('paper_data_exclusion_sha256')
        if not pin or index.is_symlink() or not index.is_file() or file_hash(index) != pin:
            raise ValueError('AIME paper kernel requires the pinned exclusion index from prepare_aime')
        lab['paper_data_exclusion'] = {'file': str(index), 'sha256': pin}
        config['objective'] = f'MetaRSI paper method on AIME from a clean base / seed {seed}'
        return model_driven_config(config, paper_kernel=True, steps=policy['steps'])
    config['objective'] += f' / {arm} / seed {seed}'
    validate_config(policy)
    validate_lab(lab)
    validate_lab(policy['trial_lab'])
    # Per proposal at most six steps: propose, search, validation and diagnose; a compact Harness proposal of a
    # trained candidate instead registers its pruned child and evaluates parent and child on search before
    # propose (register, two evaluations, propose, validation, diagnose). Per term add trials and the release.
    config['max_decision_steps'] = max(config['max_decision_steps'], campaign['terms'] * (6 * policy['steps'] + 44))
    return deepcopy(config)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True, help='Prepared AIME data bundle')
    parser.add_argument('--model', type=Path, required=True, help='Pinned local Transformers files')
    parser.add_argument('--run', type=Path, required=True, help='Fresh RSIComposer run directory')
    parser.add_argument('--arm', choices=ARMS, default='adaptive')
    parser.add_argument('--paper-kernel', action='store_true',
                        help='Run the target-authored method from a clean local base, with Host-only final AIME scoring')
    parser.add_argument('--terms', type=int)
    parser.add_argument('--steps', type=int, help='Maximum operator proposals per term')
    parser.add_argument('--seed', type=int, default=23)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--gpu-index', type=int, help='Physical CUDA index for the single-GPU Host pool (default: 0)')
    parser.add_argument('--model-kind', choices=('causal_lm', 'qwen3_5', 'qwen3_5_moe'),
                        help='Explicit Transformers architecture for the staged local checkpoint')
    parser.add_argument('--thinking', action='store_true', help='Enable the model chat template reasoning mode')
    parser.add_argument('--generation-tokens', type=int, help='Fixed cap: choose before comparing any arms')
    parser.add_argument('--max-length', type=int, default=2048, help='Fixed context window including generation')
    parser.add_argument('--generation-batch-size', type=int, help='Fixed worker batch or vLLM concurrency for every arm')
    parser.add_argument('--rollout-backend', choices=('vllm_graph',),
                        help='Use single-GPU vLLM graphs for rollout in a trusted vLLM/PEFT Python environment')
    parser.add_argument('--max-completion-chars', type=int,
                        help='Bound verified SFT trajectory storage (4096 default; at most 131072)')
    parser.add_argument('--data-policy', choices=('rollout', 'affine'), default='rollout',
                        help='Use ordinary verified rollouts or bounded task synthesis with a blind Anchor')
    parser.add_argument('--controller-harness', action='store_true',
                        help='Also trial the Controller Harness evidence projection across terms')
    parser.add_argument('--scheduler-only', action='store_true',
                        help='Keep term 1 operator policies identical to the frozen track')
    args = parser.parse_args(argv)
    try:
        config = build_config(bundle=args.bundle, model=args.model, run=args.run, arm=args.arm, terms=args.terms,
                              steps=args.steps, seed=args.seed, device=args.device, gpu_index=args.gpu_index,
                              model_kind=args.model_kind,
                              thinking=args.thinking, generation_tokens=args.generation_tokens, max_length=args.max_length,
                              generation_batch_size=args.generation_batch_size, rollout_backend=args.rollout_backend,
                              scheduler_only=args.scheduler_only,
                              data_policy=args.data_policy, max_completion_chars=args.max_completion_chars,
                               controller_harness=args.controller_harness, paper_kernel=args.paper_kernel)
    except (OSError, ValueError) as error:
        parser.exit(2, f'AIME configuration failed: {error}\n')
    print(json.dumps(config, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
