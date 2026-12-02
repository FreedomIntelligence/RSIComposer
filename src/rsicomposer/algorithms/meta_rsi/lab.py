"""MetaRSI domain-agent operators over frozen math cohorts and verified rollouts."""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, RLock
from unicodedata import normalize

from rsicomposer.api import (
    Candidate, GenerationResponse, Invariant, LabToolError, MathAttempt, MathLab, ModelRef, ModelTransportError,
    OperationCall, OperationResult, OperationSpec, TrainingResult, json_bytes, reject_unknown_options)
from rsicomposer.labs.math.tasks import load_splits
from rsicomposer.loops.contracts.domain_agent import DomainAgentSpec, runtime_identity
from rsicomposer.loops.contracts.profiles import SPLIT_ROLES
from rsicomposer.runtime.storage.files import atomic_write

from . import aime, aime_synthesis
from .engine import (
    POLICY_MAX_NEW_TOKENS, FixtureEngine, TransformersEngine, digest, fit_checkpoint, inherit_checkpoint, model_identity,
    model_stamp, read_checkpoint,
)
from .trial_inputs import mounted_inputs, validate_inputs, validate_seed_id


PROFILE = 'meta-rsi/v1'
OPERATORS = ('data', 'harness', 'model')
PROFILES = ('compact', 'detailed')
MATH_ROLES = {'train': 'train', 'search': 'dev', 'validation': 'dev', 'test': 'sealed'}
HARNESSES = {
    'seed': 'Solve the problem.',
    'compact': 'Solve the problem. Identify which operation is required before calculating.',
    'detailed': 'Solve the problem carefully. Identify each operation, work it out, and check your result.',
}
MAX_ROWS, MAX_COMPLETION = aime.MAX_ROWS, aime.MAX_COMPLETION
DEFAULT_OPTIONS = {'device': 'cpu', 'model_kind': 'causal_lm', 'seed': 73, 'max_new_tokens': 256, 'max_length': 2048,
                   'generation_batch_size': 1, 'train_batch_size': 1, 'gradient_accumulation_steps': 1,
                   'learning_rate': 2e-4, 'steps': 1, 'temperature': 0.7}


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _check_harness(value):
    if (not isinstance(value, dict) or set(value) != {'instruction', 'few_shot'}
            or value['instruction'] not in tuple(HARNESSES) or type(value['few_shot']) is not bool):
        raise ValueError('MetaRSI harness must select a bounded instruction and a boolean few_shot')


def _check_snapshot(value):
    if (not isinstance(value, dict) or set(value) != {'schema_version', 'harness', 'data'}
            or type(value['schema_version']) is not int or value['schema_version'] != 1
            or not isinstance(value['data'], list) or len(value['data']) > MAX_ROWS):
        raise ValueError('Only bounded, adapter-free MetaRSI snapshots can seed a run')
    _check_harness(value['harness'])
    for row in value['data']:
        if (not isinstance(row, dict) or set(row) != {'id', 'prompt', 'completion'}
                or not all(_text(text) for text in row.values()) or len(row['completion']) > MAX_COMPLETION):
            raise ValueError('Malformed MetaRSI verified trajectory')


def validate_config(config):
    required = {'manifest', 'split_roles'}
    if not isinstance(config, dict) or not required <= config.keys() <= required | {
            'engine', 'base_model', 'model_options', 'initial_snapshot', 'aime', 'model_driven',
            'paper_kernel', 'paper_data_exclusion'}:
        raise ValueError('MetaRSI Lab requires manifest and split_roles')
    if 'paper_data_exclusion' in config:
        ref = config['paper_data_exclusion']
        if ('paper_kernel' not in config or type(ref) is not dict or ref.keys() != {'file', 'sha256'}
                or not _text(ref['file']) or not aime.sha256_text(ref['sha256'])):
            raise ValueError('Expected a pinned private paper Data exclusion index')
    if not _text(config['manifest']) or config.get('engine', 'fixture') not in ('fixture', 'transformers'):
        raise ValueError('MetaRSI requires a math manifest and a fixture or transformers engine')
    roles = config['split_roles']
    if (not isinstance(roles, dict) or not {'train', 'search', 'validation'} <= roles.keys() <= MATH_ROLES.keys()
            or any(not _text(name) or (name in MATH_ROLES and name != role) for role, name in roles.items())
            or len(set(roles.values())) != len(roles)):
        raise ValueError('Assign distinct manifest splits to train, search, validation, and optionally test')
    if (type(config.get('model_driven', False)) is not bool
            or config.get('model_driven') and ('aime' not in config or ('test' in roles and 'paper_kernel' not in config)
                or 'initial_snapshot' in config)):
        raise ValueError('Model-driven MetaRSI requires an AIME Lab with only train and development roles')
    if 'paper_kernel' in config:
        from .aime_release import validate_release_options
        if not config.get('model_driven'):
            raise ValueError('Paper kernel requires the model-driven AIME Lab')
        validate_release_options(config['paper_kernel'])
    real = config.get('engine', 'fixture') == 'transformers'
    if (real and not _text(config.get('base_model'))) or (not real and 'base_model' in config):
        raise ValueError('Only the transformers engine takes a pinned local base_model')
    options = config.get('model_options', {})
    reject_unknown_options(options, DEFAULT_OPTIONS.keys() | {'enable_thinking', 'rollout_backend'},
                           'the MetaRSI Lab `model_options`')
    for key, value in options.items():
        if key == 'device':
            valid = value == 'cpu' or (real and value == 'cuda')
        elif key == 'model_kind':
            valid = value in ('causal_lm', 'qwen3_5', 'qwen3_5_moe')
        elif key == 'enable_thinking':
            valid = type(value) is bool
        elif key == 'rollout_backend':
            valid = (value == 'vllm_graph' and 'aime' in config and real and options.get('device') == 'cuda'
                     and options.get('model_kind') == 'qwen3_5_moe')
        elif key in ('learning_rate', 'temperature'):
            valid = type(value) in (int, float) and math.isfinite(value) and (value > 0 or key == 'temperature' and value == 0)
        else:
            valid = type(value) is int and value >= (0 if key == 'seed' else 1)
        if not valid:
            raise ValueError(f'Invalid MetaRSI model option: {key}')
    if 'aime' in config:
        options = aime.check_options(config['aime'])
        if 'initial_snapshot' in config:
            aime.check_snapshot(config['initial_snapshot'], options, HARNESSES)
    elif 'initial_snapshot' in config:
        _check_snapshot(config['initial_snapshot'])


def _manifest_subset(path, names, directory):
    """Mount selected cohorts only, preserving the original manifest's file resolution."""
    raw = json.loads(path.read_bytes())
    if (not isinstance(raw, dict) or raw.get('schema_version') != 1 or not isinstance(raw.get('splits'), dict)
            or not set(names) <= raw['splits'].keys()):
        raise ValueError('MetaRSI requires a version 1 math manifest with all assigned split names')
    if set(names) == raw['splits'].keys():
        return path

    def project(entry):
        if isinstance(entry, list):
            return [project(item) for item in entry]
        if isinstance(entry, dict):
            return {key: str(path.parent / value) if key in ('file', 'benchmarks_manifest') and isinstance(value, str)
                    else value for key, value in entry.items()}
        return entry

    subset = Path(directory) / 'manifest.json'
    subset.write_bytes(json_bytes({'schema_version': 1, 'splits': {name: project(raw['splits'][name]) for name in names}}))
    return subset


def _trial_settings(config):
    base = config.get('base_model')
    return (config.get('engine', 'fixture'), Path(base).expanduser().resolve() if base else None,
            {**DEFAULT_OPTIONS, **config.get('model_options', {})},
            aime.check_options(config['aime']) if 'aime' in config else None,
            config.get('model_driven', False), config.get('paper_kernel'))


def _cohort_identity(roles, rows, bindings):
    train = next(binding for binding in bindings if binding.split == roles['train'])
    train_rows = [(row.id, row.prompt, row.answer, row.verifier.spec) for row in rows[roles['train']]]
    measured = [row for role, name in roles.items() if role != 'train' for row in rows[name]]
    return ((train.content_digest, train.provenance, train_rows), {row.id for row in measured},
            {' '.join(normalize('NFKC', row.prompt).split()).casefold() for row in measured})


def _cohort_protocols(names, bindings, runtime_settings, aime_options, model_driven):
    return {role: digest({'profile': PROFILE, 'role': role, 'content': binding.content_digest,
        'benchmarks': binding.provenance['benchmarks'], 'runtime': runtime_settings,
        **({'synthesis': 'model-authored-v1' if model_driven else aime_options['data_policy']}
           if aime_options is not None and role == 'train' else {})})
        for role, name in names.items() for binding in bindings if binding.split == name}


def _load_trial_data(config, runtime):
    names = config['split_roles']
    path = Path(config['manifest']).expanduser().resolve()
    with TemporaryDirectory(prefix='meta-rsi-preflight-') as temporary:
        rows, bindings, _, _ = load_splits(_manifest_subset(path, names.values(), temporary), {
            name: SPLIT_ROLES[MATH_ROLES[role]] for role, name in names.items()}, budgets=False, runtime=runtime)
    return rows, bindings


def _check_trial(settings, parent, child_config, *, runtime):
    validate_config(child_config)
    if 'test' in child_config['split_roles']:
        raise ValueError('MetaRSI child trials may not mount a sealed split')
    if settings != _trial_settings(child_config):
        raise ValueError('MetaRSI trials must use the parent base model, engine and generation/training options')
    names = child_config['split_roles']
    rows, bindings = _load_trial_data(child_config, runtime)
    child = _cohort_identity(names, rows, bindings)
    if parent[0] != child[0]:
        raise ValueError('MetaRSI parent and child must share the same verified training cohort')
    if parent[1] & child[1] or parent[2] & child[2]:
        raise ValueError('MetaRSI child measurement cohorts must not overlap parent measurements')
    protocols = _cohort_protocols(names, bindings, runtime['settings'],
        aime.check_options(child_config['aime']) if 'aime' in child_config else None,
        child_config.get('model_driven', False))
    return mounted_inputs(names, rows, protocols)


def _spec(name, description, properties, *, read_only=False, optional=()):
    return OperationSpec(name, description, {'type': 'object', 'properties': properties,
        'required': [key for key in properties if key not in optional], 'additionalProperties': False},
        read_only=read_only, idempotent=True)


def _string(values=None):
    return {'type': 'string', **({'enum': list(values)} if values is not None else {'minLength': 1})}


@dataclass(frozen=True)
class _Runtime:
    lab: object
    name: str = 'meta-rsi-math'
    version: str = '1'
    model_access: str = 'engine'
    accepts: DomainAgentSpec = DomainAgentSpec('config', {
        key: {'type': kind, 'required': True} for key, kind in
        (('data', 'array'), ('harness', 'object'), ('model', 'object'))})

    @property
    def settings(self):
        return {'engine': self.lab.engine.name, 'base_model_sha256': self.lab.base_digest,
                **self.lab.options, 'decode': 'greedy', 'prompt': 'aime-system-prompt/v1' if self.lab.aime is not None else self.name + '/v' + self.version}

    def run(self, domain_agent, problems, run):
        return [answers[0] for answers in self.lab._generate(domain_agent, problems, count=1)]


class _ServedEngine:
    """Serve the Lab's own weights to the Host model service: the base, or an adapter the Host activated.

    The Host calls this from Controller decisions and checkpoint boundaries, outside
    the Lab's operation lock, so it keeps its own lock and never takes the Lab's. A
    call reads only published, immutable files and runs the engine. The hosted LoRA
    engine loads the base and the adapter in a fresh leased worker for every
    generation, so activation only registers a revision: nothing is loaded ahead.
    """

    def __init__(self, lab, base):
        self._lab, self.base = lab, base
        self._lock = Lock()
        self._held, self._active = {}, set()

    def hold(self, model, data):
        """Record an adapter of a published candidate. Candidates that share weights share one entry."""
        with self._lock:
            if model['checkpoint'] not in self._held:
                self._held[model['checkpoint']] = {'harness': self._lab._seed['harness'], 'data': deepcopy(data),
                                                   'model': deepcopy(model)}

    def held(self, revision):
        with self._lock:
            return self._held.get(revision)

    def forget(self):
        """Lab state was replaced: serve only what the restored candidates hold and the Host activates again."""
        with self._lock:
            self._held.clear()
            self._active.clear()

    def validate_activation_route(self, base, model, *, prepared):
        with self._lock:
            known = model.revision in (self._active if prepared else self._held)
        if base != self.base or replace(model, revision=base.revision) != base:
            raise ValueError(f'the MetaRSI Lab serves only adapters of {self.base.model_id!r} on backend '
                             f'{self.base.backend_id!r}')
        if not known:
            raise ValueError(f'the MetaRSI Lab has not activated revision {model.revision!r}' if prepared else
                             f'the MetaRSI Lab holds no adapter {model.revision!r}')

    def activate(self, result, *, idempotency_key):
        self.validate_activation_route(result.base, result.model, prepared=False)
        with self._lock:
            self._active.add(result.model.revision)
        return result.model

    def generate(self, request):
        model = request.model
        if replace(model, revision=self.base.revision) != self.base:
            raise ModelTransportError(f'The MetaRSI Lab serves only {self.base.model_id!r} on backend '
                                      f'{self.base.backend_id!r}')
        # One fixed decode. A request for any other is refused, so the recorded decode label stays true.
        if (request.messages is None or request.tools or request.response_schema is not None
                or request.temperature != 0 or request.top_p is not None or request.stop is not None
                or request.enable_thinking is not False or request.max_output_tokens != POLICY_MAX_NEW_TOKENS
                or type(request.seed) is not int or not 0 <= request.seed <= 4096):
            raise ModelTransportError('The MetaRSI Lab decodes decisions one way only: chat messages, temperature 0, '
                                      f'enable_thinking false, max_output_tokens {POLICY_MAX_NEW_TOKENS} and the '
                                      'round (0 to 4096) as seed')
        with self._lock:
            view = (self._lab._seed if model == self.base else
                    self._held[model.revision] if model.revision in self._active else None)
        if view is None:
            raise ModelTransportError(f'The MetaRSI Lab has not activated revision {model.revision!r}; '
                                      'admit the adapter with host.admit_model first')
        text = self._lab._policy_completion(view, request.chat_messages(), request.seed)
        return GenerationResponse(text, model, simulated=self._lab.engine.simulated)


class _AuthoringNeeded(Exception):
    """`gate_authored` reached an authored request with neither a stored nor a supplied reply."""

    def __init__(self, kind, binding, item=None):
        super().__init__(kind, binding)
        self.kind, self.binding, self.item = kind, binding, item


class MetaRSILab(MathLab):
    profile = PROFILE
    source_budgets = False
    paper_kernel = None  # A partial offline verifier has no mounted paper protocol.

    def __init__(self, context, config):
        validate_config(config)
        self._trial_settings = _trial_settings(config)
        self.aime = aime.check_options(config['aime']) if 'aime' in config else None
        self.model_driven = config.get('model_driven', False)
        self.paper_kernel = config.get('paper_kernel')
        self._capacity = aime.data_capacity(self.aime)
        self.cohorts = dict(config['split_roles'])
        self.options = {**DEFAULT_OPTIONS, **config.get('model_options', {})}
        self.base_path = Path(config['base_model']).expanduser().resolve() if 'base_model' in config else None
        self._base_stamp = model_stamp(self.base_path) if self.aime is not None and self.base_path is not None else None
        self.base_digest = model_identity(self.base_path) if self.base_path is not None else None
        self._assert_base()
        engine_options = {key: value for key, value in self.options.items() if key not in ('steps', 'temperature')}
        if self.aime is not None:
            engine_options['report_truncated_attempts'] = True
        self.engine = (FixtureEngine() if self.base_path is None else
                       TransformersEngine(context, self.base_path, engine_options))
        self.root = Path(context.data_dir).resolve() / 'meta-rsi'
        self._parent_root = aime.owned_parent(self.root.parent) if self.aime is not None else None
        if self._parent_root is not None and 'test' in self.cohorts:
            raise ValueError('AIME nested trials may not mount a sealed split')
        self._lock = RLock()
        manifest = Path(config['manifest']).expanduser().resolve()
        with TemporaryDirectory(prefix='meta-rsi-manifest-') as temporary:
            super().__init__(context, {'manifest': str(_manifest_subset(manifest, self.cohorts.values(), temporary)),
                'split_roles': {name: MATH_ROLES[role] for role, name in self.cohorts.items()},
                'max_output_tokens': self.options['max_new_tokens'], 'primary_metric': {'aggregate': 'pooled-accuracy'}})
        self._train_rows = {row.id: row for row in self.datasets[self.cohorts['train']]}
        self._exclusion = self._exclusion_hash = None
        if self.paper_kernel is not None:
            self._development_exclusion = aime_synthesis.build_exclusion_index(
                p.prompt for role in ('search', 'validation') for p in self.datasets[self.cohorts[role]])
            sealed = [p.prompt for p in self.datasets[self.cohorts['test']]] if 'test' in self.cohorts else []
            if ref := config.get('paper_data_exclusion'):
                from hashlib import sha256
                path = Path(ref['file']).expanduser()
                if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024 * 1024:
                    raise ValueError('Invalid private paper Data exclusion file')
                raw = path.read_bytes()
                if sha256(raw).hexdigest() != ref['sha256']:
                    raise ValueError('Private paper Data exclusion digest differs')
                self._exclusion = json.loads(raw)
                aime_synthesis.validate_exclusion_index(self._exclusion, mounted=sealed)
                self._development_exclusion['reviewed_disjoint'] = self._exclusion['reviewed_disjoint']
                self._exclusion_hash = ref['sha256']
            elif sealed:
                raise ValueError('Paper Data requires a pinned index covering its sealed corpus')
        self._synthesis_sources = ({aime_synthesis.source_key(row): row for row in self._train_rows.values()}
                                   if self.aime and self.aime['data_policy'] == 'affine' else {})
        if self._synthesis_sources and len(self._synthesis_sources) != len(self._train_rows):
            raise ValueError('AIME synthesis source identity collision')
        self._candidates = {}
        self._measured = {}
        self._selected = None
        self._protocols = _cohort_protocols(self.cohorts, self.bindings, self.runtime.settings, self.aime, self.model_driven)
        self._trial_offers = {}  # Candidates are not active; only their own seed call can commit an offer.
        self._approved_trial_inputs = None  # The comparison protocol survives Controller replacement.
        # An observation about the actual mount, independent of any prospective Controller.
        self._mounted_inputs = (mounted_inputs(self.cohorts, self.datasets, self._protocols)
                                if 'test' not in self.cohorts and not self.model_driven else None)
        self._mounted_inputs_sha256 = digest(self._mounted_inputs) if self._mounted_inputs is not None else None

        seed = {'harness': {'instruction': 'seed', 'few_shot': False}, 'data': [], 'model': {'checkpoint': None}}
        inherited = deepcopy(config.get('initial_snapshot'))
        if self.aime is None:
            if inherited is not None:
                seed.update({key: inherited[key] for key in ('harness', 'data')})
            self._verify_data(seed['data'])
        else:
            seed['harness'].update(exemplars=[], revision=digest('aime-system-prompt/v1'))
            if inherited is not None:
                seed = self._import_snapshot(inherited)
        self._seed = seed
        self._seed_id = self._id(seed)
        # A model-driven Controller authors its decisions with these weights through the Host model service.
        # The Lab serves its engine as the `lab` backend that roles.decision_maker names; that revision is the base.
        self._served = None
        # The authoring context of the operation in progress (see _authoring_operation), and review-item refs.
        self._authoring, self._review_refs = None, {}
        # The rule-mode `propose` in progress: the Controller's replay of a pruned exemplar, if it sent one.
        self._replay = None
        base = context.roles.get('decision_maker') if self.model_driven else None
        if base is not None:
            self._served = _ServedEngine(self, base)
            context.serve_backend(base.backend_id, self._served)

    def validate_binding(self, requirement):
        mode = 'paper_kernel' if self.paper_kernel is not None else 'model' if self.model_driven else 'rule'
        if requirement.get('operation_mode') != mode:
            raise ValueError(f'MetaRSI Controller and Lab operation modes differ: Lab requires {mode}')
        fields = requirement.keys() - {'operation_mode'}
        if mode == 'rule' and not fields:
            return
        if mode == 'rule' and fields == {'trial_lab', 'approved_trial_inputs', 'seed_call_id', 'fresh_run'}:
            ticket = requirement['seed_call_id']
            validate_seed_id(ticket)
            if type(requirement['fresh_run']) is not bool:
                raise ValueError('Invalid MetaRSI trial admission mode')
            parent = _cohort_identity(self.cohorts, self.datasets, self.bindings)
            approved = _check_trial(self._trial_settings, parent, requirement['trial_lab'],
                                    runtime=runtime_identity(self.runtime))
            prior_state = requirement['approved_trial_inputs']
            if prior_state is not None and self._approved_trial_inputs is None and not requirement['fresh_run']:
                raise ValueError('Cannot restore past the trial seed without approval from this parent Lab')
            for prior in (self._trial_offers.get(ticket), self._approved_trial_inputs, prior_state):
                if prior is not None:
                    validate_inputs(prior)
                    if prior != approved:
                        raise ValueError('MetaRSI approved trial inputs changed since admission')
            if requirement['fresh_run']:
                self._approved_trial_inputs = approved
            elif self._approved_trial_inputs is None:
                self._trial_offers[ticket] = approved
        elif mode == 'rule' and fields == {'mounted_trial_inputs'}:
            expected = requirement['mounted_trial_inputs']
            validate_inputs(expected)
            if self._mounted_inputs != expected:
                raise ValueError('Mounted MetaRSI trial inputs differ from parent approval')
        elif mode != 'rule' and fields == {'min_delta', 'decision_model'}:
            if type(requirement['min_delta']) not in (int, float) or not 0 <= requirement['min_delta'] <= 1:
                raise ValueError('Invalid model-driven MetaRSI release requirement')
            if self.paper_kernel is not None:
                from .aime_release import validate_release_options
                if validate_release_options(self.paper_kernel)['min_gain'] < requirement['min_delta']:
                    raise ValueError('Fixed paired release cannot be weaker than the controller margin')
            if self._served is None or requirement['decision_model'] != asdict(self._served.base):
                raise ValueError('The model-driven MetaRSI Controller calls the model under improvement through the '
                                 'host: declare a backend with kind "lab" in the run config and bind '
                                 'roles.decision_maker to it, so the Math Lab serves that model from its engine')
        else:
            raise ValueError('Unknown MetaRSI Controller binding requirement')

    # MathLab's constructor calls self.validate_config on its *derived* configuration.
    def bind_actor(self, context, config):
        return ModelRef('local-weights', self.engine.name, self.base_digest or 'arithmetic-fixture')

    def make_runtime(self, config):
        return _Runtime(self)

    def resource_roles(self):
        return self.engine.resource_roles() if not self.engine.simulated else {}

    def split_roles(self):
        return {**super().split_roles(), **{role: self.roles[name] for role, name in self.cohorts.items()}}

    def evaluation_operations(self):
        return ('evaluate',)

    def profiles(self):
        # register(candidate) and evaluate(candidate_id, split, indices); `derive` (paper Model) is Lab-specific.
        return ('artifact-search/v1',)

    def invariants(self):
        # A release needs the seed measured as the baseline first. When the Host seals a split after finish and
        # `select` names the candidate it releases (outside the paper kernel), the Host also requires that
        # candidate to be measured on a whole split and plans its sealed evaluation. A paper `select` names the
        # term's working end and may retain its start instead (the release rule, step 2d), so the Host cannot
        # track that selection by the request: there the Lab's own measured-validation check decides.
        return (Invariant.baseline_before('select'),
                *((Invariant.measured_selection('select'),) if self._host_selection() else ()))

    def _host_selection(self):
        return self.paper_kernel is None and 'test' in self.cohorts

    def candidate_identity_fields(self):
        return {'evaluate': ('candidate_id',), **({'select': ('candidate',)} if self._host_selection() else {})}

    def final_evaluations(self):
        with self._lock:
            if 'test' not in self.cohorts or self._selected is None:
                return ()
            if not self._measured.get(self._seed_id):
                raise ValueError('MetaRSI final evaluation requires a measured seed baseline')
            return tuple(OperationCall('evaluate', {'candidate_id': candidate, 'split': 'test', 'indices': None,
                                                    'baseline': baseline})
                for candidate, baseline in ((self._seed_id, True), (self._selected, False)))

    def describe(self):
        from .authoring import KINDS
        request = {
            'parent': _string(), 'operator': _string(OPERATORS), 'round': {'type': 'integer', 'minimum': 0},
            'profile': _string(PROFILES), **({'strategy': {'type': 'string', 'maxLength': 512}}
                                            if self.model_driven else {}),
            **({'program_step': {'type': 'object'}, 'transition_guidance': {'type': 'object'},
                'capability_epoch': {'type': 'integer', 'minimum': 0}} if self.paper_kernel is not None else {})}
        # A model-driven request carries the replies its Controller authored, by binding, and names its `prepare`:
        # this Lab decodes no authored request itself, so a model-driven `propose` always carries `authored`.
        authoring = {'prepare_id': _string(), 'authored': {'type': 'object', 'additionalProperties': {
            'type': 'object', 'properties': {'kind': _string(KINDS), 'response': {'type': 'string'}},
            'required': ['kind', 'response'], 'additionalProperties': False}}} if self.model_driven else {}
        # A paper Harness or Model proposal names the candidate its Controller screened and chose, and the screen;
        # a paper Harness proposal also its shards. A rule-mode AIME proposal may carry the Controller's replay.
        shards = {'shards': {'type': 'array', 'items': {'type': 'object', 'properties': {
            'cause': _string(), 'indices': {'type': 'array', 'items': {'type': 'integer', 'minimum': 0}},
            'removable_entries': {'type': 'array', 'items': {'type': 'string'}}},
            'required': ['cause', 'indices', 'removable_entries'], 'additionalProperties': False}}}
        choice = ({**shards, 'chosen': {'type': ['string', 'null']}, 'screen': {'type': 'object'}}
                  if self.paper_kernel is not None else
                  {'replay': {'type': 'object'}} if self.aime is not None and not self.model_driven else {})
        return (
            _spec('seed', 'Publish the starting MetaRSI candidate.', {}),
            _spec('propose', 'Change only the requested data, harness or model component.',
                  {**request, **authoring, **choice}, optional=('prepare_id', *choice)),
            _spec('register', 'Publish a harness-only child of a published candidate; report its validity and size.',
                  {'candidate': {'type': 'object', 'properties': {'parent': _string(), 'harness': {'type': 'object'}},
                                 'required': ['parent', 'harness'], 'additionalProperties': False}}),
            _spec('evaluate', 'Score one candidate on a frozen development cohort, or on the items at indices.', {
                'candidate_id': _string(), 'split': _string(('search', 'validation')),
                'indices': {'type': ['array', 'null'], 'items': {'type': 'integer', 'minimum': 0}}}),
            _spec('select', 'Release or retain the term system using the fixed evaluator.', {'candidate': _string(),
                **({'term_start': _string(), 'term': {'type': 'integer', 'minimum': 1}}
                   if self.paper_kernel is not None else {})}),
            _spec('snapshot', 'Export portable declarative state without model weights.', {'candidate': _string()},
                  read_only=True),
        ) + ((_spec('diagnose', 'Read the frozen aggregate signal from a completed development evaluation.', {
            'candidate': _string(), 'split': _string(aime.DEV_ROLES)}, read_only=True),) if self.aime is not None else ()) + (
            (_spec('compare', 'Apply the fixed paired development release gate.', {
                'incumbent': _string(), 'candidate': _string()}),
             _spec('confirm_release', 'Confirm that a scheduler review describes the term release this Lab deployed.', {
                'term': {'type': 'integer', 'minimum': 1}, 'candidate': _string(),
                'decision': _string(('released', 'retained')), 'incumbent': _string()}, read_only=True),
             ) if self.paper_kernel is not None else ()) + (
            (_spec('prepare', 'Return the brief a proposal is authored from, after its one train or search rollout.',
                   {**request, 'split': _string(('train', 'search'))}, optional=('split',)),
             ) if self.model_driven else ()) + (
            (_spec('gate_authored', 'Store the authored replies of a prepared paper proposal and report what this Lab '
                   'derives from the stored ones: Data draft stages, Harness shard patches or a Model portfolio.',
                   {**request, **authoring, **shards}, optional=('authored', 'shards')),
             _spec('derive', 'Fit one paper Model recipe on a published candidate; publish that Model-only child.', {
                 'parent': _string(), 'change': {'type': 'object', 'properties': {
                     'operator': _string(('model',)), 'recipe': {'type': 'object'},
                     'round': {'type': 'integer', 'minimum': 0}, 'profile': _string(PROFILES)},
                     'required': ['operator', 'recipe', 'round', 'profile'], 'additionalProperties': False}}),
             ) if self.paper_kernel is not None else ())

    def binding(self):
        return {**super().binding(), 'profile': PROFILE, 'cohorts': dict(self.cohorts), 'seed_candidate': self._seed_id,
                'cohort_protocols': dict(self._protocols),
                 **({'aime': dict(self.aime)} if self.aime is not None else {}),
                 **({'model_driven': True} if self.model_driven else {}),
                 **({'decision_model': asdict(self._served.base)} if self._served is not None else {}),
                 **({'data_gate': aime_synthesis.SCREEN, 'exclusion_sha256': self._exclusion_hash}
                    if self.paper_kernel is not None else {}),
                 **({'paper_kernel_sha256': digest(self.paper_kernel)} if self.paper_kernel is not None else {})}

    def state(self):
        with self._lock:
            return {'binding': self.binding(), 'candidates': sorted(self._candidates),
                    'measured': deepcopy(self._measured), 'selected': self._selected,
                    'approved_trial_inputs': deepcopy(self._approved_trial_inputs), 'trial_offers': deepcopy(self._trial_offers)}

    def restore(self, state):
        with self._lock:
            if not isinstance(state, dict) or state.get('binding') != self.binding():
                raise ValueError('MetaRSI Lab input binding changed since the checkpoint')
            approved = state['approved_trial_inputs']
            if approved is not None:
                validate_inputs(approved)
            if self._approved_trial_inputs is not None and self._approved_trial_inputs != approved:
                raise ValueError('MetaRSI approved trial inputs differ from the checkpoint')
            offers = state['trial_offers']
            if not isinstance(offers, dict) or (approved is not None and offers):
                raise ValueError('Invalid MetaRSI trial admission checkpoint')
            for ticket, offered in offers.items():
                validate_seed_id(ticket)
                validate_inputs(offered)
            ids, measured, selected = (state.get(key) for key in ('candidates', 'measured', 'selected'))
            if (not isinstance(ids, list) or not all(_text(key) for key in ids) or len(set(ids)) != len(ids)
                    or (ids and self._seed_id not in ids) or not isinstance(measured, dict)
                    or any(key not in ids or not isinstance(splits, list) or not splits
                          or any(split not in ('search', 'validation') for split in splits)
                          for key, splits in measured.items())
                    or (selected is not None and (not _text(selected) or not measured.get(selected)))):
                raise ValueError('Invalid MetaRSI Lab state')
            candidates = {key: self._read_candidate(key) for key in ids}
            if self.aime is not None:
                for key, splits in measured.items():
                    for split in splits:
                        self._diagnostic(key, split)
            if selected is not None:
                release = self._selection(selected)
                path = self.root / f'selection-{selected}.json'
                if path.is_symlink() or path.read_bytes() != json_bytes(release):
                    raise ValueError('Published MetaRSI selection changed since the checkpoint')
            self._candidates, self._measured, self._selected = candidates, deepcopy(measured), selected
            if self._served is not None:
                self._served.forget()
            for candidate in candidates.values():
                self._hold_adapter(candidate)
            if self.paper_kernel is not None and selected is not None and not self._release_qualified(selected):
                raise ValueError('Checkpointed selection no longer passes the paired release chain')
            self._approved_trial_inputs = deepcopy(approved)
            self._trial_offers = deepcopy(offers)

    def execute(self, call):
        args = call.arguments
        with self._lock:
            if call.name == 'compare' and self.paper_kernel is not None:
                if set(args) != {'incumbent', 'candidate'}:
                    raise LabToolError('Invalid paired selection request')
                return self._receipt(call, self._compare_candidates(args['incumbent'], args['candidate'], publish=True))
            if call.name == 'confirm_release' and self.paper_kernel is not None:
                return self._confirm_release(call)
            if call.name == 'seed' and args == {}:
                key = self._write_candidate(self._seed)
                data = self._candidate_data(key, self._seed)
                approval = self._approved_trial_inputs or self._trial_offers.get(call.call_id)
                if approval is not None:
                    data['approved_trial_inputs'] = approval
                receipt = self._receipt(call, data, components=self._seed)
                if approval is not None:
                    self._approved_trial_inputs = approval
                    self._trial_offers.clear()
                self._candidates[key] = self._seed
                return receipt
            required = {'parent', 'operator', 'round', 'profile'} | ({'strategy'} if self.model_driven else set())
            if self.paper_kernel is not None:
                required |= {'program_step', 'capability_epoch', 'transition_guidance'}
            # Model-driven only: `prepare`, `gate_authored` (paper kernel), and the authoring extras of `propose`;
            # with the paper kernel a Harness or Model `propose` also names the Controller's screen.
            paper = self.paper_kernel is not None
            extras = {'propose': {'prepare_id', 'authored', *(('shards', 'chosen', 'screen') if paper else ())},
                      'prepare': {'split'},
                      **({'gate_authored': {'prepare_id', 'authored', 'shards'}} if paper else {}),
                      }.get(call.name) if self.model_driven else None
            # Rule mode (AIME): a `propose` may carry the Controller's replay of a pruned exemplar.
            replay = (call.name == 'propose' and not self.model_driven and self.aime is not None
                      and set(args) == required | {'replay'})
            if call.name == 'propose' and set(args) == required or replay or (
                    extras is not None and required <= set(args) <= required | extras):
                if (not _text(args['parent']) or args['operator'] not in OPERATORS or args['profile'] not in PROFILES
                        or type(args['round']) is not int or args['round'] < 0):
                    raise LabToolError('Invalid MetaRSI proposal arguments')
                if self.model_driven and (not _text(args['strategy']) or len(args['strategy'].encode()) > 512
                                          or not args['strategy'].isprintable()):
                    raise LabToolError('Invalid bounded operator strategy')
                if self.paper_kernel is not None:
                    from .model_policy import program_step_invalidator
                    if (type(args['capability_epoch']) is not int or args['capability_epoch'] < 0 or
                            program_step_invalidator(args['program_step'], [args['operator']],
                                resource_budget=args['program_step']['step_budget']) is not None):
                        raise LabToolError('The kernel action does not match its typed horizontal plan')
                if call.name == 'propose' and set(args) == required:
                    if self.model_driven:
                        # Every operator of a model-driven Lab may need authored replies, and this Lab decodes
                        # none itself: its Controller runs `prepare`, authors the replies, then proposes with them.
                        raise LabToolError('A model-driven MetaRSI Lab decodes no authored request: run prepare, '
                                           'author its requests, then propose with prepare_id and authored')
                    return self._propose(call) if self.aime is None else self._propose_aime(call)
                if replay:
                    self._replay = args['replay']
                    try:
                        return self._propose_aime(call, request={key: args[key] for key in required})
                    finally:
                        self._replay = None
                return self._authoring_operation(call, {key: args[key] for key in required})
            if (self.aime is not None and call.name == 'diagnose' and set(args) == {'candidate', 'split'}
                    and _text(args['candidate']) and args['split'] in aime.DEV_ROLES):
                key, role = args['candidate'], args['split']
                self._candidate(key)
                if role not in self._measured.get(key, []):
                    raise LabToolError('AIME diagnose requires a completed frozen development evaluation')
                return self._receipt(call, {**self._candidate_data(key), **self._diagnostic(key, role)})
            if call.name == 'evaluate' and _text(args.get('candidate_id')):
                if set(args) == {'candidate_id', 'split', 'indices'} and args['split'] in ('search', 'validation'):
                    return self._evaluate(call, baseline=args['candidate_id'] == self._seed_id,
                                          indices=self._indices(args['indices'], args['split']))
                if (set(args) == {'candidate_id', 'split', 'indices', 'baseline'} and args['split'] == 'test'
                        and args['indices'] is None and 'test' in self.cohorts and self._selected is not None
                        and type(args['baseline']) is bool
                        and args['candidate_id'] == (self._seed_id if args['baseline'] else self._selected)):
                    return self._evaluate(call, baseline=args['baseline'])  # Group authorizes host finish only.
            if call.name == 'register' and set(args) == {'candidate'}:
                return self._register(call)
            if call.name == 'derive' and self.paper_kernel is not None and set(args) == {'parent', 'change'}:
                return self._derive(call)
            if call.name == 'select' and self.paper_kernel is not None:
                return self._release_term(call)
            if call.name in ('select', 'snapshot') and set(args) == {'candidate'} and _text(args['candidate']):
                key = args['candidate']
                candidate = self._candidate(key)
                if call.name == 'snapshot':
                    if self.aime is not None:
                        self._checkpoint(candidate['model'], candidate)
                        snapshot = {'schema_version': 2, 'candidate_id': key, 'base_sha256': self.base_digest, **candidate}
                        return self._receipt(call, {**self._candidate_data(key), 'snapshot': snapshot})
                    if candidate['model']['checkpoint'] is not None:
                        raise LabToolError('Model checkpoints are not portable MetaRSI snapshots')
                    result = {**self._candidate_data(key), 'snapshot': {'schema_version': 1,
                        'harness': candidate['harness'], 'data': candidate['data']}}
                    return self._receipt(call, result)
                if not self._measured.get(key):
                    raise LabToolError('MetaRSI selection requires a measured candidate')
                if self.aime is not None and ('validation' not in self._measured[key]
                        or 'validation' not in self._measured.get(self._seed_id, [])):
                    raise LabToolError('AIME selection requires seed and candidate on frozen validation')
                if self.paper_kernel is not None and not self._release_qualified(key):
                    raise LabToolError('The paper kernel requires an independent development release decision')
                result = self._selection(key)
                self._write_named(f'selection-{key}.json', result)
                receipt = self._receipt(call, result, components=candidate)
                self._selected = key
                return receipt
            raise LabToolError('Use the documented MetaRSI Lab operation arguments')

    def _policy_completion(self, candidate, messages, round_number):
        # The one policy decode, reached only from the `lab` backend transport (_ServedEngine.generate): the
        # Controller makes every authored and decision call through the Host; no Lab operation calls it.
        checkpoint = self._checkpoint(candidate['model'], candidate)
        if self.engine.simulated:
            groups = self.engine.generate([{'prompt': messages, 'question': ''}], 1,
                model={'checkpoint': checkpoint}, harness=candidate['harness'], round_number=round_number,
                sample=False, temperature=0.)
        else:
            groups = self.engine.generate_policy(messages, checkpoint=checkpoint, round_number=round_number)
        if (not isinstance(groups, list) or len(groups) != 1 or not isinstance(groups[0], list)
                or len(groups[0]) != 1):
            raise RuntimeError('MetaRSI policy worker returned an incomplete response')
        # The hosted worker represents length-capped generations with a non-string status.
        return groups[0][0] if isinstance(groups[0][0], str) else ''

    def _authored(self, kind, binding, *, item=None):
        """The reply to an authored request whose write-once file is absent (a stored reply always wins).

        Only the Controller authors: a reply it supplied for this binding is used, and passes the same cap,
        parse and gates as every stored reply. This Lab never decodes an authored request itself (its engine
        answers the Controller only through the Host's `lab` backend, _ServedEngine). A missing reply is
        refused, naming its kind and binding; `gate_authored` reports it as a stage instead."""
        supplied = self._authoring['supplied'].get(binding) if self._authoring is not None else None
        if supplied is not None:
            if supplied['kind'] != kind:
                raise LabToolError(f'The authored reply for binding {binding} is not a {kind} reply')
            return supplied['response']
        if self._authoring is not None and self._authoring['stages'] is not None:
            raise _AuthoringNeeded(kind, binding, item)
        raise LabToolError(f'The Controller authors this request: supply the authored {kind} reply for binding '
                           f'{binding}')

    def _authored_summary(self):
        """Per supplied binding, the digest of the reply the Lab stored; a differing earlier reply superseded it."""
        from . import authoring
        if not self._authoring['present']:
            return {}
        stored, superseded, unused = {}, [], []
        for binding, reply in sorted(self._authoring['supplied'].items()):
            record = self._read_owned(self.root, authoring.authored_name(reply['kind'], binding))
            if record is None:
                unused.append(binding)
                continue
            stored[binding] = authoring.stored_sha256(reply['kind'], record)
            if digest(authoring.cap_response(reply['kind'], reply['response'])) != stored[binding]:
                superseded.append(binding)
        return {'authored_sha256': stored, 'authored_superseded': superseded, 'authored_unused': unused}

    def _authoring_operation(self, call, request):
        """`prepare`, `gate_authored`, or a `propose` that names its `prepare` or carries authored replies."""
        from . import authoring
        args = call.arguments
        if call.name == 'gate_authored' and ('prepare_id' not in args or
                                             ('shards' in args) != (request['operator'] == 'harness')):
            raise LabToolError('gate_authored gates the authored replies of a prepared paper proposal (with the '
                               'shards of a Harness proposal)')
        if request['round'] > 4096:
            raise LabToolError('A model-driven MetaRSI round seeds its authored decode, so it must be at most 4096')
        supplied = args.get('authored', {})
        if type(supplied) is not dict or any(
                not aime.sha256_text(binding) or type(reply) is not dict or set(reply) != {'kind', 'response'}
                or reply['kind'] not in authoring.KINDS or type(reply['response']) is not str
                for binding, reply in supplied.items()):
            raise LabToolError('authored maps each request binding to {"kind", "response"}')
        if 'prepare_id' in args and not aime.sha256_text(args['prepare_id']):
            raise LabToolError('Invalid prepare_id')
        prepared = self._prepared(request, args['prepare_id']) if 'prepare_id' in args else None
        # The operation's authoring context, read deep in the proposal code: the supplied replies, the persisted
        # `prepare` rollout, and (only for `gate_authored`) the stage report of each authored draft.
        self._authoring = {'supplied': supplied, 'present': 'authored' in args, 'prepared': prepared,
                           'stages': [] if call.name == 'gate_authored' else None,
                           'extras': {key: args[key] for key in ('shards', 'chosen', 'screen') if key in args}}
        try:
            if call.name == 'prepare':
                return self._prepare(call, request)
            if call.name == 'gate_authored':
                try:
                    report = self._gate(replace(call, arguments=request), self._candidate(request['parent']))
                except _AuthoringNeeded as need:
                    raise LabToolError(f'gate_authored first needs the authored {need.kind} reply for binding '
                                       f'{need.binding}') from None
                return self._receipt(call, {'prepare_id': args['prepare_id'], **report, **self._authored_summary()})
            return self._propose_aime(call, request=request)
        finally:
            self._authoring = None

    def _gate(self, call, parent):
        """Store the supplied replies and report what this Lab derives from the stored ones, before `propose`.

        Data: the stage of each authored draft. Harness: per shard, the patches parsed from its stored proposal
        (None when its diagnosis or proposal is rejected). Model: the parsed portfolio (None when rejected). A
        Controller screens exactly these, so a reply stored earlier (the first writer wins) decides its screen."""
        operator = call.arguments['operator']
        if operator == 'data':
            self._collect_model_synthesis(call, parent)
            return {'authored_specs': self._authoring['stages']}
        if operator == 'harness':
            shards, _, _ = self._harness_shards(call.arguments, parent, self._authoring['extras']['shards'])
            proposals, _ = self._shard_proposals(call, parent, shards)
            return {'shards': [{'cause': shard['cause'], 'proposals': proposed}
                               for shard, proposed in zip(shards, proposals, strict=True)]}
        if not parent['data'] or self._fresh_proof(call.arguments['parent'], parent) is None:
            raise LabToolError('A Model proposal is authored only for a parent with fresh verified data')
        portfolio, _ = self._domain_proposal(call, parent)
        return {'portfolio': portfolio}

    def _prepare_request(self, request):
        """The `prepare` request of a proposal: it declares the split its rollout reads, if any."""
        operator = request['operator']
        split = ('train' if operator == 'data' else
                 'search' if operator == 'harness' and self.paper_kernel is not None else None)
        return {**request, **({'split': split} if split else {})}

    def _prepared(self, request, prepare_id):
        """The persisted rollout of the `prepare` that prepare_id names; None when that request has no rollout."""
        request = self._prepare_request(request)
        if prepare_id != digest({'binding': self.binding(), 'request': request}):
            raise LabToolError('prepare_id does not name a prepare of this request')
        if 'split' not in request:
            return None
        saved = self._read_owned(self.root, f'prepare-{prepare_id}.json')
        if saved is None or saved.get('request') != request:
            raise LabToolError('Run prepare for this request first')
        return saved

    def _prepare(self, call, request):
        """The brief of one proposal: what its authored requests are built from, after its one rollout."""
        full = self._prepare_request(request)
        if call.arguments.get('split') != full.get('split'):
            raise LabToolError(f"prepare for this operator declares split {full.get('split')!r}")
        prepare_id = digest({'binding': self.binding(), 'request': full})
        name = f'prepare-{prepare_id}.json'
        operator, parent = request['operator'], self._candidate(request['parent'])
        if operator == 'data':
            self._authoring['prepared'] = saved = self._read_owned(self.root, name)
            rollout = self._data_rollout(request, parent)
            if saved is None:
                self._write_named(name, {'request': full, 'rollout': rollout['encoded'] if rollout else None})
            originals, attempts, checks = ((rollout[key] for key in ('originals', 'attempts', 'checks'))
                                           if rollout else ([], [], []))
            failed = [(p, a) for p, a, v in zip(originals, attempts, checks, strict=True) if v is None or not v.correct]
            records = [self.record(p, a, v) for p, a, v in zip(originals, attempts, checks, strict=True)]
            brief = self._brief(request, parent, train_records=records)
            brief.update(rollout_id=digest(rollout['encoded']) if rollout else None,
                         public_gap=self._public_gap(failed), fresh_blind_originals=len(originals),
                         fresh_original_failures=len(failed), capacity_reached=len(parent['data']) >= self._capacity)
            if self.paper_kernel is not None:
                # Whether this proposal asks for a diagnosis and a proposal depends on how many recoveries are
                # admitted first: those the fixed arithmetic check certifies without a review, and the reviewed
                # ones the review approves, each only if its completion fits the stored-row bound.
                items, unreviewed, admissible = [], 0, []
                for p, a, anchor, _ in rollout['reviews'] if rollout else ():
                    item = self._quality_item(p, a, anchor)
                    if type(item) is dict:
                        items.append(self._review_item(item))
                        admissible.append(self._admissible_completion(a.completion))
                    elif item:
                        unreviewed += self._admissible_completion(a.completion)
                brief.update(review_items=items, recovery_admission={
                    'without_review': unreviewed, 'admissible_if_approved': admissible})
        elif 'split' in full:
            from .paper_harness import observe
            saved = self._read_owned(self.root, name)
            # The parent's greedy solves of the whole search split, persisted once: the screen's baseline. It is
            # the same observation an `evaluate` makes, but it neither measures the parent nor writes a diagnostic.
            before = saved['search'] if saved is not None else observe(self, parent, self._search_problems())
            if saved is None:
                self._write_named(name, {'request': full, 'search': before})
            brief = self._brief(request, parent, eligible=self._eligible(parent))
            brief.update(rollout_id=digest(before), **self._search_brief(request, parent, before))
        else:
            brief = self._brief(request, parent, eligible=self._eligible(parent) if operator == 'harness' else ())
        return self._receipt(call, {'prepare_id': prepare_id, **brief})

    def _register(self, call):
        """Publish the harness-only child `{**parent, harness}` (content-addressed, so registering it again is a
        no-op) and report the facts a screen gates on: `size`, and `valid` (within the prompt byte budgets)."""
        from . import paper_harness
        spec = call.arguments['candidate']
        if (type(spec) is not dict or set(spec) != {'parent', 'harness'} or not _text(spec['parent'])
                or type(spec['harness']) is not dict):
            raise LabToolError('register takes candidate {parent, harness}: a new harness for a published candidate')
        key = spec['parent']
        parent = self._candidate(key)
        harness = deepcopy(spec['harness'])
        rows = {digest(row) for row in parent['data']}
        if self.aime is None:
            try:
                _check_harness(harness)
            except ValueError as error:
                raise LabToolError(f'Invalid MetaRSI harness: {error}') from None
        else:
            # The harness surface: its revision is derived here, from the parent and the content.
            if ('revision' in harness or not {'instruction', 'few_shot', 'exemplars'} <= harness.keys()
                    or harness['instruction'] not in HARNESSES or type(harness['exemplars']) is not list
                    or not set(harness['exemplars']) <= rows):
                raise LabToolError('Register a harness surface (no revision) that pins rows of the parent')
            self._revise_prompt(key, harness)
        child = {**parent, 'harness': harness}
        size = paper_harness.size(self, child, self._search_problems())
        try:
            if self.aime is not None:
                aime.check_components(child, self.aime, HARNESSES, allow_model_guidance=self.model_driven)
            formed = True
        except ValueError:
            formed = False  # Reported, never published: e.g. a merge that pins more exemplars than the Lab allows.
        ident = self._id(child)
        if formed:
            self._write_candidate(child)
            self._candidates.setdefault(ident, child)
            self._hold_adapter(child)
        return self._receipt(call, {'candidate_id': ident, 'parent': key, 'published': formed,
                                    'valid': formed and paper_harness.within_budget(size), 'size': size,
                                    'revision': harness.get('revision')}, components=child if formed else None)

    def _derive(self, call):
        """Fit one paper Model recipe on the parent's verified data and publish the Model-only child.

        A fit is write-once by its recipe, so deriving the same change again returns the same child."""
        args = call.arguments
        change, key = args['change'], args['parent']
        if (not _text(key) or type(change) is not dict or set(change) != {'operator', 'recipe', 'round', 'profile'}
                or change['operator'] != 'model' or type(change['recipe']) is not dict
                or type(change['round']) is not int or change['round'] < 0 or change['profile'] not in PROFILES):
            raise LabToolError('derive takes a parent and a change {operator: model, recipe, round, profile}')
        parent = self._candidate(key)
        proof = self._fresh_proof(key, parent)
        if not parent['data'] or proof is None:
            raise LabToolError('A Model change requires fresh verified data on the parent')
        from .aime_domain_policy import paper_model_plan
        try:
            paper_model_plan(change['recipe'], self.options, change['profile'], len(parent['data']))
        except ValueError as error:
            raise LabToolError(f'Invalid paper Model recipe: {error}') from None
        child = {**parent, 'model': self._fit(parent, change, proof=proof, proposal=change['recipe'])}
        aime.check_components(child, self.aime, HARNESSES, allow_model_guidance=self.model_driven)
        ident = self._write_candidate(child)
        self._candidates.setdefault(ident, child)
        self._hold_adapter(child)
        return self._receipt(call, {'candidate_id': ident, 'parent': key, 'checkpoint': child['model']['checkpoint'],
                                    'recipe_sha256': digest(change['recipe'])}, components=child)

    def _search_problems(self):
        return self.datasets[self.cohorts['search']]

    def _episodes(self):
        return [digest([p.benchmark, p.id]) for p in self._search_problems()]

    def _from_model(self, request, parent):
        source = self._paper_source(request, self._kernel_identity(request['parent'], parent))
        return bool(source and source[0]['operator'] == 'model')

    def _search_brief(self, request, parent, before):
        """What a Controller's paper Harness search reads besides the brief: the parent's per-item search
        observation (dev role: per-item results, no labels), the parent's harness, and the texts of its verified
        train rows that `_patch` and `_combine` compare (train role)."""
        return {'search_protocol_id': self._protocols['search'], 'scores': [int(row['correct']) for row in before],
                'feedback': [{'episode_sha256': episode, 'cause': row['cause'], 'status': row['status'],
                              'finish_reason': row['finish_reason']}
                             for episode, row in zip(self._episodes(), before, strict=True)],
                'parent_harness': deepcopy(parent['harness']), 'from_model': self._from_model(request, parent),
                'exemplar_texts': {digest(row): row['prompt'] + '\n' + row['completion'] for row in parent['data']}}

    def _harness_shards(self, request, parent, shards):
        """The shards a Controller formed for a paper Harness proposal, with the view each diagnostician saw.

        Each shard must group items whose observed cause (in the persisted `prepare` observation) is its own,
        and only a parent exported by a Model step may carry a reconciliation shard over its own entries. How
        the items are grouped and capped is the Controller's search rule."""
        from .harness_search import _entries, frozen_measurement, shard_view
        from .paper_harness import SIGNATURES
        prepared = self._authoring['prepared'] if self._authoring is not None else None
        if prepared is None:
            raise LabToolError('A paper Harness proposal reads the search observation of its prepare: send prepare_id')
        before, episodes = prepared['search'], self._episodes()
        frozen = frozen_measurement(self._protocols['search'], episodes)
        reconciles = self._from_model(request, parent) and parent['model']['checkpoint'] is not None
        if type(shards) is not list:
            raise LabToolError('shards lists the Harness shards {cause, indices, removable_entries}')
        result, causes = [], set()
        for shard in shards:
            if (type(shard) is not dict or set(shard) != {'cause', 'indices', 'removable_entries'}
                    or shard['cause'] not in SIGNATURES or shard['cause'] in causes):
                raise LabToolError('Each Harness shard is one distinct observed cause {cause, indices, removable_entries}')
            cause, indices, removable = shard['cause'], shard['indices'], shard['removable_entries']
            if (type(indices) is not list or not indices or len(set(indices)) != len(indices)
                    or any(type(i) is not int or not 0 <= i < len(before) for i in indices)
                    or type(removable) is not list or any(type(entry) is not str for entry in removable)):
                raise LabToolError('A Harness shard selects distinct search items and names its removable entries')
            if cause == 'checkpoint_reconciliation':
                if (not reconciles or not removable or removable != sorted(set(removable))
                        or not set(removable) <= _entries(parent['harness'])):
                    raise LabToolError('Only a Model-exported parent reconciles, and only its own prompt entries')
            elif removable or any(before[i]['cause'] != cause for i in indices):
                raise LabToolError('A Harness shard groups items of its own observed failure cause')
            causes.add(cause)
            result.append({**shard, 'view': shard_view(frozen, cause, indices, before, episodes)})
        return result, frozen, before

    def _shard_proposals(self, call, parent, shards):
        """Each shard's stored diagnosis and proposal, parsed under this Lab's bounds, and the combined audit."""
        actors, proposals = [], []
        for shard in shards:
            proposed, actor = self._domain_proposal(call, parent, eligible=self._eligible(parent), gap={
                'harness_shard': shard['view'], 'removable_entries': shard['removable_entries']})
            actors.append(actor)
            proposals.append(proposed)
        return proposals, {
            'accepted': any(a['accepted'] for a in actors),
            'shard_actors': actors,
            **{k: digest([a.get(k) for a in actors]) for k in ('request_sha256', 'response_sha256', 'proposal_sha256')},
            'diagnosis': {k: digest([a['diagnosis'].get(k) for a in actors]) for k in ('signal_sha256', 'diagnosis_sha256')},
        }

    def _screen_failed(self, what):
        raise LabToolError(f'The candidate screen does not match this Lab\'s records: {what}')

    def _harness_choice(self, call, parent):
        """The candidate a Controller's paper Harness search chose, after checking the screen it reports.

        The Lab parses the stored replies itself and checks what it can from its own records: every screened
        patch is the normalised patch of a stored proposal (or the merge of the trials it names), with the size
        this Lab computes; every full-split adaptation equals the frozen search diagnostic of that candidate;
        the baseline is its own `prepare` observation; and the chosen candidate is that registered harness-only
        child, eligible by the screen and within the prompt budgets. The accept rules are the Controller's."""
        from . import harness_search as hs
        from .paper_harness import size, within_budget
        args, extras = call.arguments, self._authoring['extras']
        if not {'shards', 'chosen', 'screen'} <= extras.keys():
            raise LabToolError('A paper Harness proposal names its screen: run the search with register and '
                               'evaluate, then propose with shards, chosen and screen')
        shards, frozen, before = self._harness_shards(args, parent, extras['shards'])
        proposals, actor = self._shard_proposals(call, parent, shards)
        screen, chosen = extras['screen'], extras['chosen']
        base, key, problems = parent['harness'], args['parent'], self._search_problems()
        rows = {digest(row): row['prompt'] + '\n' + row['completion'] for row in parent['data']}

        def child(patch):
            harness = deepcopy(patch)
            self._revise_prompt(key, harness)
            return {**parent, 'harness': harness}

        if (type(screen) is not dict or set(screen) != {'candidates', 'shards', 'full_adaptation', 'selected_index'}
                or type(screen['candidates']) is not list or any(type(t) is not dict for t in screen['candidates'])):
            self._screen_failed('malformed screen')
        trials = screen['candidates']
        expected = [(shard, hs._patch(base, proposal, rows))
                    for shard, proposed in zip(shards, proposals, strict=True) for proposal in proposed or ()]
        if not len(expected) <= len(trials) <= len(expected) + 1:
            self._screen_failed('the trials are not the stored proposals')
        patches = []
        for trial, (shard, patch) in zip(trials, expected):
            local = [before[i] for i in shard['indices']]
            if ((trial.get('scope'), trial.get('measurement_sha256'), trial.get('before'), trial.get('count'),
                 trial.get('patch_sha256'), trial.get('size')) !=
                    (shard['cause'], shard['view']['measurement_sha256'], hs._counts(local), len(shard['indices']),
                     digest(patch), size(self, child(patch), problems))):
                self._screen_failed('a trial is not its shard\'s stored proposal')
            patches.append(patch)
        if len(trials) > len(expected):
            trial = trials[-1]
            sources = trial.get('sources')
            try:
                combined = (hs._combine(base, [patches[i] for i in sources], rows)
                            if type(sources) is list and len(sources) > 1 and all(
                                type(i) is int and 0 <= i < len(patches) for i in sources) else None)
            except ValueError:
                combined = None
            if (combined is None or trial.get('scope') != 'combined' or trial.get('patch_sha256') != digest(combined)
                    or trial.get('size') != size(self, child(combined), problems)):
                self._screen_failed('the merged trial is not the merge of the trials it names')
            patches.append(combined)
        for trial, patch in zip(trials, patches):
            if 'adaptation' in trial:
                record = self._read_owned(self.root, self._diagnostic_name(self._id(child(patch)), 'search'))
                adaptation = trial['adaptation']
                if (record is None or type(adaptation) is not dict or type(adaptation.get('eligible')) is not bool or
                        {k: adaptation.get(k) for k in ('correct', 'incomplete', 'prompt_overlength', 'count')} !=
                        {'correct': record['correct'], 'incomplete': record['invalid_format'] + record['truncated'],
                         'prompt_overlength': record['prompt_overlength'], 'count': record['count']}):
                    self._screen_failed('a full-split adaptation is not the frozen search diagnostic')
        full = screen['full_adaptation']
        if (screen['shards'] != [{'cause': shard['cause'], 'count': len(shard['indices'])} for shard in shards]
                or type(full) is not dict or {k: full.get(k) for k in (
                    'correct', 'incomplete', 'prompt_overlength', 'count', 'measurement_sha256')} !=
                {**hs._counts(before), 'count': len(before), 'measurement_sha256': frozen}
                or type(full.get('historical_best')) is not int or full['historical_best'] < full['correct']):
            self._screen_failed('the baseline is not the prepared search observation')
        index = screen['selected_index']
        if index is None:
            if chosen is not None:
                self._screen_failed('a chosen candidate needs a selected trial')
            return deepcopy(parent), None, screen, actor
        if (type(index) is not int or not 0 <= index < len(trials) or
                (trials[index].get('adaptation') or {}).get('eligible') is not True):
            self._screen_failed('the selected trial was not eligible on the whole split')
        value = child(patches[index])
        facts = size(self, value, problems)
        if (chosen != self._id(value) or chosen not in self._candidates
                or not within_budget(facts)
                or facts['exemplars'] > min(self.aime['max_exemplars'], 1 if args['profile'] == 'compact' else 2)):
            self._screen_failed('the chosen candidate is not the registered child of the selected trial')
        return value, patches[index], screen, actor

    def _model_choice(self, parent, args, proof, proposals):
        """The fit a Controller chose from a paper Model portfolio, after checking the screen it reports: one
        trial per stored recipe, in order, each derived (fitted) already and, with two or more, scored as the
        frozen search diagnostic of its fit. The ranking is the Controller's."""
        extras = self._authoring['extras'] if self._authoring is not None else {}
        if not {'chosen', 'screen'} <= extras.keys():
            raise LabToolError('A paper Model proposal names its screen: derive each recipe (and evaluate each '
                               'fit when there are several), then propose with chosen and screen')
        screen, chosen = extras['screen'], extras['chosen']
        if (type(screen) is not dict or set(screen) != {'candidates', 'selected_index'}
                or type(screen['candidates']) is not list or len(screen['candidates']) != len(proposals)):
            self._screen_failed('one trial per stored recipe')
        children = []
        for trial, patch in zip(screen['candidates'], proposals, strict=True):
            recipe, _ = self._fit_recipe(parent, args, proof=proof, proposal=patch)
            if not (self.root / 'models' / digest(recipe)).is_dir():
                self._screen_failed('derive each recipe before proposing it')
            value = {**parent, 'model': self._fit(parent, args, proof=proof, proposal=patch)}
            expected = {'recipe_sha256': digest(patch), 'checkpoint': value['model']['checkpoint']}
            if len(proposals) > 1:
                record = self._read_owned(self.root, self._diagnostic_name(self._id(value), 'search'))
                if record is None:
                    self._screen_failed('several fits are each scored on the whole search split')
                expected.update(search_count=record['count'], search_correct=record['correct'])
            if trial != expected:
                self._screen_failed('a trial is not its recipe\'s fit')
            children.append(value)
        index = screen['selected_index']
        if not children:
            if index is not None or chosen is not None:
                self._screen_failed('an empty portfolio chooses nothing')
            return parent, None, screen
        if type(index) is not int or not 0 <= index < len(children) or chosen != self._id(children[index]):
            self._screen_failed('the chosen candidate is not the fit of the selected trial')
        return children[index], proposals[index], screen

    def _prune_replay(self, parent, candidate):
        """Rule mode: the compact Harness of a trained candidate drops its last exemplar, kept or not by the
        Controller's replay of parent and child on search. The Lab checks the replay's facts: the removed
        exemplar, the registered child, and both aggregates equal to their frozen search diagnostics."""
        replay = self._replay
        harness = candidate['harness']
        removed = harness['exemplars'].pop()
        harness['few_shot'] = bool(harness['exemplars'])
        self._revise_prompt(self._id(parent), harness)
        child = self._id(candidate)
        if replay is None:
            raise LabToolError('This compact Harness proposal drops the last exemplar of a trained candidate: '
                               'register that child, evaluate parent and child on search, then propose with replay')
        try:
            facts = {'before': self._diagnostic(self._id(parent), 'search'), 'after': self._diagnostic(child, 'search')}
        except ValueError:
            facts = None
        if (type(replay) is not dict or set(replay) != {'removed_exemplar', 'before', 'after', 'accepted'}
                or type(replay['accepted']) is not bool or replay['removed_exemplar'] != removed
                or child not in self._candidates or facts is None
                or {k: replay[k] for k in ('before', 'after')} != facts):
            raise LabToolError('The replay does not match this Lab\'s pruned child and its frozen search diagnostics')
        return deepcopy(replay)

    def _review_item(self, item):
        """A semantic-review item travels as a Host artifact, so no receipt carries a completion."""
        key = digest(item)
        if key not in self._review_refs:
            self._review_refs[key] = asdict(self.artifacts.put(json_bytes(item), kind='meta-rsi-review-item'))
        return {'item_sha256': key, 'ref': self._review_refs[key]}

    def _confirm_release(self, call):
        from .aime_release import deployed_candidate
        args = call.arguments
        if set(args) != {'term', 'candidate', 'decision', 'incumbent'}:
            raise LabToolError('Invalid release confirmation request')
        term, actor_id = args['term'], args['candidate']
        record = self._read_owned(self.root, f'term-release-{term}.json') if type(term) is int else None
        # The meta-review reads the released state, but its own parameters (psi) never change: the seed writes it.
        if (record is None or (self.root / f'term-release-{term + 1}.json').exists() or
                deployed_candidate(record['verdict']) != actor_id or self._selected != actor_id or
                args['decision'] != record['verdict']['decision'] or args['incumbent'] != actor_id):
            raise LabToolError('Scheduler review requires the actual released candidate')
        return self._receipt(call, {'term': term, 'candidate_id': actor_id, 'decision': args['decision'],
                                    'actor_candidate_id': self._seed_id})

    def _hold_adapter(self, candidate):
        if self._served is not None and candidate['model']['checkpoint'] is not None:
            self._served.hold(candidate['model'], candidate['data'])

    def export_model(self, model_id):
        """Describe an adapter that a `propose model` operator published, for Host admission. Read-only."""
        with self._lock:
            view = self._served.held(model_id) if self._served is not None and isinstance(model_id, str) else None
            if view is None:
                raise LabToolError(f'The MetaRSI Lab holds no adapter {model_id!r}: only the checkpoint of a published '
                                   'candidate can be exported, and only when the Lab serves roles.decision_maker')
            self._checkpoint(view['model'], view)
            base = self._served.base
            return TrainingResult(base, replace(base, revision=model_id),
                                  Candidate(model_id, base.revision, {}, ('decision_maker',)),
                                  simulated=self.engine.simulated)

    def _release_term(self, call):
        from .aime_release import deployed_candidate
        args = call.arguments
        if (set(args) != {'candidate', 'term_start', 'term'} or type(args['term']) is not int or args['term'] < 1
                or not aime.candidate_id(args['term_start']) or not aime.candidate_id(args['candidate'])):
            raise LabToolError('Invalid original MetaRSI term release request')
        incumbent, candidate, term = args['term_start'], args['candidate'], args['term']
        name = f'term-release-{term}.json'
        saved = self._read_owned(self.root, name)
        previous = self._read_owned(self.root, f'term-release-{term - 1}.json') if term > 1 else None
        if (term > 1 and previous is None or
                incumbent != (deployed_candidate(previous['verdict']) if previous is not None else self._seed_id) or
                (self.root / f'term-release-{term + 1}.json').exists()):
            raise LabToolError('Term releases must advance in order from the previous deployed candidate')
        if (saved is not None and saved.get('request') != args or
                saved is None and (self._selected or self._seed_id) != incumbent or
                not self._release_qualified(incumbent) or not self._release_qualified(candidate, origin=incumbent) or
                any('validation' not in self._measured.get(ident, ()) for ident in (incumbent, candidate))):
            raise LabToolError('Term release does not start at the last deployment or end at a measured trial')
        comparator = self._compare_candidates(incumbent, candidate) if candidate != incumbent else None
        selected = candidate if comparator and comparator['eligible'] else incumbent
        verdict = {'start': incumbent, 'working_end': candidate, 'term': term,
                   'decision': 'released' if selected == candidate and candidate != incumbent else 'retained',
                   'comparison': comparator}
        if saved is not None and saved != {'request': args, 'verdict': verdict}:
            raise LabToolError('Term release no longer replays its fixed verdict')
        self._write_named(name, {'request': args, 'verdict': verdict})
        data = self._selection(selected)
        self._write_named(f'selection-{selected}.json', data)
        result = self._receipt(call, {**data, 'term_release': verdict}, components=self._candidate(selected))
        self._selected = selected
        return result

    def _compare_candidates(self, incumbent, candidate, *, publish=False):
        from .aime_release import compare
        if (not aime.candidate_id(incumbent) or not aime.candidate_id(candidate)
                or any('validation' not in self._measured.get(k, ()) for k in (incumbent, candidate))):
            raise LabToolError('Paired release requires completed frozen development measurements')
        anchor, challenger = self._candidate(incumbent), self._candidate(candidate)
        if all(anchor[slot] == challenger[slot] for slot in ('harness', 'model')):
            raise LabToolError('A data-only change cannot enter the capability release gate')
        before, after = (self._read_owned(self.root, f'paired-validation-{k}.json') for k in (incumbent, candidate))
        exported = self._read_owned(self.root, f'operator-export-{candidate}.json')
        reconciliation = bool(exported and exported.get('reconciles') == incumbent and
                              self._strict_prompt_removal(anchor, challenger))
        result = compare(before, after, self.paper_kernel, equivalent_reconciliation=reconciliation)
        if (result['incumbent'] != incumbent or result['candidate'] != candidate
                or result['protocol_id'] != self._protocols['validation'] or
                before['items'].keys() != {digest(p.id) for p in self.datasets[self.cohorts['validation']]}):
            raise LabToolError('Paired selection protocol does not match the Lab')
        if publish and result['eligible']:
            if not self._release_qualified(incumbent, origin=self._selected or self._seed_id):
                raise LabToolError('Paired release must descend from a previously eligible incumbent')
            self._write_named(f'approval-{candidate}-{incumbent}.json', result)
        return result

    def _release_qualified(self, key, *, origin=None):
        origin = self._seed_id if origin is None else origin
        def walk(ident, visiting):
            if ident == origin:
                return True
            if ident in visiting or not aime.candidate_id(ident) or len(visiting) >= 256:
                return False
            for entry in sorted(self.root.glob(f'approval-{ident}-metarsi-*.json')):
                approval = self._read_owned(self.root, entry.name)
                incumbent = approval['incumbent']
                if entry.name != f'approval-{ident}-{incumbent}.json' or approval.get('candidate') != ident:
                    raise LabToolError('Invalid paired selection proof identity')
                comparison = self._compare_candidates(incumbent, ident)
                if approval != comparison or approval['eligible'] is not True:
                    raise LabToolError('Paired selection proof changed after approval')
                if walk(incumbent, {*visiting, ident}):
                    return True
            return False
        return walk(key, set())

    def _selection(self, key):
        result = {'candidate_id': key, 'baseline_id': self._seed_id, 'profile': PROFILE,
                'training_performed': False, 'simulated': self.engine.simulated}
        if self.aime is not None:
            baseline, candidate = (self._diagnostic(item, 'validation') for item in (self._seed_id, key))
            if candidate['accuracy'] < baseline['accuracy']:
                raise LabToolError('AIME selection cannot regress relative to the seed on frozen validation')
            result['selection_evidence'] = {'baseline': baseline, 'candidate': candidate}
        return result

    def _candidate(self, key):
        if key not in self._candidates:
            raise LabToolError('Unknown MetaRSI candidate')
        return self._candidates[key]

    def _id(self, candidate):
        return 'metarsi-' + digest({'profile': PROFILE, 'base': self.base_digest, 'components': candidate,
                                    **({'schema_version': 2} if self.aime is not None else {})})

    def _write_named(self, name, data):
        path = self.root / name
        payload = json_bytes(data)
        if self.root.is_symlink() or path.is_symlink():
            raise ValueError('MetaRSI named artifacts cannot use symlinks')
        if path.exists():
            if path.read_bytes() != payload:
                raise ValueError('Published MetaRSI artifact does not match the replay')
        else:
            atomic_write(path, payload)

    def _write_candidate(self, value):
        key = self._id(value)
        self._write_named(f'{key}.json', value)
        return key

    def _read_candidate(self, key):
        if not key.startswith('metarsi-') or len(key) != 72 or any(c not in '0123456789abcdef' for c in key[8:]):
            raise ValueError('Invalid MetaRSI candidate identity')
        path = self.root / f'{key}.json'
        if self.root.is_symlink() or path.is_symlink():
            raise ValueError('MetaRSI candidate artifacts cannot use symlinks')
        value = json.loads(path.read_bytes())
        if (not isinstance(value, dict) or set(value) != {'harness', 'data', 'model'} or self._id(value) != key):
            raise ValueError('Published MetaRSI candidate changed since the checkpoint')
        if self.aime is None:
            _check_snapshot({'schema_version': 1, 'harness': value['harness'], 'data': value['data']})
        else:
            aime.check_components(value, self.aime, HARNESSES, allow_model_guidance=self.model_driven)
        self._verify_data(value['data'])
        self._checkpoint(value['model'], value)
        return value

    def _resolve_train_problem(self, ident):
        problem = self._train_rows.get(ident)
        from .aime_domain_policy import AUTHORED, materialize_authored
        if self.paper_kernel is not None and ident.startswith(AUTHORED + '-'):
            pin = ident[len(AUTHORED) + 1:]
            if not aime.sha256_text(pin):
                raise ValueError('Invalid authored task identity')
            private = self._read_owned(self.root, f'authored-task-{pin}.json')
            if private is None:
                raise ValueError('Authored paper Data source is missing')
            restored, _ = materialize_authored(private)
            if restored.id != ident or problem is not None:
                raise ValueError('Authored paper Data source identity changed')
            return restored
        if problem is None and self._synthesis_sources:
            derived = aime_synthesis.recover(ident, self._synthesis_sources)
            if derived is not None:
                problem = derived[0]
        if problem is None and self.model_driven:
            from .aime_domain_policy import recover_task
            recovered = recover_task(ident)
            if recovered is not None:
                problem = recovered[0]
        return problem

    def _verify_data(self, data):
        seen = set()
        for row in data:
            problem = self._resolve_train_problem(row['id'])
            key = (row['id'], row['completion'].strip())
            if (problem is None or row['prompt'] != problem.prompt or key in seen
                    or not self.verify([problem], [MathAttempt(row['completion'])])[0].correct):
                raise ValueError('MetaRSI snapshot/artifact data must be distinct, verified trajectories from this train split')
            if self.paper_kernel is not None and (not self._paper_data_clear(problem) or not self._paper_row_gate(row)):
                raise ValueError('Paper Data record did not pass its bound admission gates')
            seen.add(key)

    def _candidate_data(self, key, value=None, *, training=False):
        value = self._candidate(key) if value is None else value
        data = value['data']
        fresh = self._fresh_proof(key, value) if self.aime is not None else None
        model_available = bool(data) if self.aime is None else fresh is not None
        available = [*(['data'] if len(data) < self._capacity else []), 'harness', *(['model'] if model_available else [])]
        return {'candidate_id': key, 'available_operators': available, 'data_count': len(data),
                'training_performed': training,
                 **({'data_fresh': model_available} if self.aime is not None else {}),
                 # The Lab's ID for the candidate's weights (see export_model); None means the base model.
                 **({'model': value['model']['checkpoint']} if self.model_driven else {}),
                 # Rule mode (AIME): what a compact Harness proposal of this candidate would prune, and the replay
                 # tolerance of this Lab's protocol, for the Controller's exemplar replay.
                 **({'prompt': {'harness': deepcopy(value['harness']),
                                'adapter': value['model']['checkpoint'] is not None,
                                'replay_tolerance': self.aime['replay_tolerance']}}
                    if self.aime is not None and not self.model_driven else {})}

    def _receipt(self, call, values, *, components=None):
        data = {'protocol': PROFILE, 'simulated': self.engine.simulated, **deepcopy(values)}
        if self._mounted_inputs_sha256 is not None:
            data['trial_inputs_sha256'] = self._mounted_inputs_sha256
        payload = {'operation': call.name, 'request': call.arguments, 'result': data}
        if components is not None:
            payload['components'] = components
        ref = self.artifacts.put(json_bytes(payload), kind=f'meta-rsi-{call.name}')
        return OperationResult(f'MetaRSI {call.name}', (ref,), self.engine.simulated, data=data, call_id=call.call_id)

    def _propose(self, call):
        args = call.arguments
        parent = self._candidate(args['parent'])
        operator, profile = args['operator'], args['profile']
        name = 'proposal-' + digest({'binding': self.binding(), 'request': args}) + '.json'
        path = self.root / name
        if self.root.is_symlink() or path.is_symlink():
            raise ValueError('MetaRSI proposal artifacts cannot use symlinks')
        if path.is_file():
            saved = json.loads(path.read_bytes())
            if saved['request'] != args:
                raise ValueError('Published MetaRSI proposal does not match its request')
            key, reason = saved['candidate_id'], saved['reason']
            candidate = self._read_candidate(key) if key is not None else parent
            if key is not None and [part for part in OPERATORS if parent[part] != candidate[part]] != [operator]:
                raise ValueError('Published MetaRSI proposal does not match its operator')
        else:
            candidate = deepcopy(parent)
            reason = 'no_component_change'
            if operator == 'data':
                candidate['data'] = self._collect(parent, profile, args['round'])
                reason = 'no_new_verified_trajectories'
            elif operator == 'harness':
                candidate['harness'] = {'instruction': profile, 'few_shot': profile == 'detailed'}
            elif parent['data']:
                candidate['model'] = self._fit(parent, args)
            else:
                reason = 'no_verified_data'
            key = self._write_candidate(candidate) if candidate != parent else None
            self._write_named(name, {'request': args, 'candidate_id': key, 'reason': reason if key is None else None})
        output = self._candidate_data(key or args['parent'], candidate, training=(
            key is not None and operator == 'model' and not self.engine.simulated))
        if key is None:
            output.update(candidate_id=None, reason=reason)
        receipt = self._receipt(call, {**args, **output}, components=candidate if key is not None else None)
        if key is not None:
            self._candidates[key] = candidate
        return receipt

    def _import_snapshot(self, snapshot):
        key = snapshot['candidate_id']
        candidate = {part: snapshot[part] for part in OPERATORS}
        if snapshot['base_sha256'] != self.base_digest or key != self._id(candidate):
            raise ValueError('AIME snapshot does not match its exact candidate and pinned base')
        self._verify_data(candidate['data'])
        model = candidate['model']
        if self._parent_root is None:
            if model['checkpoint'] is not None:
                raise ValueError('AIME adapter snapshots require an owned parent run')
            return candidate
        path = self._parent_root / f'{key}.json'
        if (self._parent_root.is_symlink() or path.is_symlink() or not path.is_file()
                or path.read_bytes() != json_bytes(candidate)):
            raise ValueError('AIME child seed must match the owned parent candidate')
        if model['checkpoint'] is not None:
            inherit_checkpoint(self._parent_root / 'models', self.root / 'models', model,
                simulated=self.engine.simulated, validate=lambda payload: self._validate_fit(candidate, payload))
        proof = self._fresh_proof(key, candidate, root=self._parent_root)
        if proof is not None:
            self._write_named(f'refresh-{key}.json', proof)
        return candidate

    def _data_proof(self, key, candidate, previous_count):
        data = candidate['data']
        previous = {**candidate, 'data': data[:previous_count]}
        return {'candidate_id': key, 'source_candidate_id': self._id(previous),
                'train_protocol_id': self._protocols['train'], 'harness_sha256': digest(candidate['harness']),
                'model_sha256': digest(candidate['model']), 'previous_count': previous_count,
                'added_count': len(data) - previous_count, 'added_sha256': digest(data[previous_count:]),
                'cumulative_count': len(data), 'cumulative_sha256': digest(data)}

    def _fresh_proof(self, key, candidate, *, root=None):
        root = self.root if root is None else root
        name = f'refresh-{key}.json'
        value = self._read_owned(root, name)
        if value is None:
            return None
        count = value.get('previous_count') if isinstance(value, dict) else None
        if (type(count) is not int or not 0 <= count < len(candidate['data'])
                or key != self._id(candidate) or value != self._data_proof(key, candidate, count)):
            raise ValueError('AIME data refresh proof does not match the exact candidate and train protocol')
        return value

    @staticmethod
    def _read_owned(root, name):
        path = root / name
        if root.is_symlink() or path.is_symlink():
            raise ValueError('MetaRSI owned artifacts cannot use symlinks')
        if path.exists():
            if not path.is_file():
                raise ValueError('MetaRSI owned artifacts must be regular files')
            return json.loads(path.read_bytes())
        return None

    def _diagnostic_name(self, key, role):
        return f'diagnose-{key}-{self._protocols[role]}.json'

    def _diagnostic(self, key, role):
        value = self._read_owned(self.root, self._diagnostic_name(key, role))
        aime.check_metrics(value, key, role, self._protocols[role], len(self.datasets[self.cohorts[role]]))
        return value

    @staticmethod
    def _revise_prompt(parent_key, harness):
        # Avoid borrowing old D proof if a later H patch restores identical prompt text.
        harness['revision'] = digest({'parent': parent_key, 'instruction': harness['instruction'],
                                      'exemplars': harness['exemplars'],
                                      **({'guidance': harness['guidance']} if 'guidance' in harness else {})})

    @staticmethod
    def _strict_prompt_removal(parent, candidate):
        a, b = parent['harness'], candidate['harness']
        old, new = a['exemplars'], b['exemplars']
        return (parent['data'] == candidate['data'] and parent['model'] == candidate['model'] and
                a['instruction'] == b['instruction'] and new == [key for key in old if key in new] and
                ('guidance' not in b or b['guidance'] == a.get('guidance')) and
                (len(new) < len(old) or ('guidance' in a and 'guidance' not in b)))

    def _kernel_identity(self, key, components):
        from .kernel_evidence import build_state_identity
        return build_state_identity(key, components, protected={
            'base_model': self.base_digest, 'signal_compiler': 'meta-rsi/aime-diagnosis/v1',
            'verifier': self._protocols['train'], 'evaluator': {role: self._protocols[role] for role in aime.DEV_ROLES},
            'promotion_rule': self.paper_kernel, 'sealed_measurement': self._protocols.get('test', 'not-mounted'),
            'release_rule': 'meta-rsi/aime-paired-release-v1', 'ledger': self._protocols, 'runtime_permissions': self.options,
        })

    def _paper_learning_signal(self, key, candidate, train_records=()):
        from .aime_diagnosis import project_evidence
        # Data-only states share behavior with their closest measured predecessor.
        # Verify the data lineage instead of assigning its own evaluation score.
        origin, origin_state = key, candidate
        while not self._measured.get(origin):
            proof = self._fresh_proof(origin, origin_state)
            if proof is None:
                break
            origin = proof['source_candidate_id']
            origin_state = self._candidate(origin)
        development = {role: self._diagnostic(origin, role) for role in self._measured.get(origin, ())
                       if role in aime.DEV_ROLES}
        return origin, project_evidence(development=development, train_records=train_records)

    def _paper_source(self, args, state):
        from .transitions import edge_contract, validate_artifact
        key = args['parent']
        source = self._read_owned(self.root, f'operator-export-{key}.json')
        if source is None:
            return None
        contract = edge_contract(source['operator'], args['operator'])
        if contract.adapter is not None:
            artifact = source['artifacts'][contract.input_kind]
            validate_artifact(artifact)
            if artifact['source_state'] != state or artifact['capability_epoch'] > args['capability_epoch']:
                raise LabToolError('Transition input was not exported from the active operator state')
        return source, contract

    def _paper_handoff(self, args, parent, transition, prepared):
        if prepared is None:
            return None
        from .transitions import build_artifact, build_transition
        source, contract = prepared
        before = transition['kernel_execution']['stages'][0]['state']
        epoch = args['capability_epoch']
        actor = transition.get('actor') or transition.get('synthesis', {}).get('actor') or {}
        _, signal = self._paper_learning_signal(args['parent'], parent)
        hashes = {'signal_sha256': digest(signal)}
        if contract.adapter is None:
            artifact = build_artifact('learning_signal', source_state=before, capability_epoch=epoch,
                                      evidence_sha256=hashes)
            output = None
        else:
            artifact = source['artifacts'][contract.input_kind]
            if contract.output_kind == 'harness_patch':
                if 'selected_harness_patch_sha256' not in transition:
                    return None
                hashes = {'harness_patch_sha256': transition['selected_harness_patch_sha256']}
            elif contract.output_kind == 'materialized_dataset':
                if not transition.get('training'):
                    return None
                checkpoint = transition['training']['checkpoint']
                recipe = read_checkpoint(self.root / 'models', checkpoint, simulated=self.engine.simulated)['recipe']
                hashes = {'masked_shards_sha256': recipe['training_rows_sha256'], 'recipe_sha256': digest(recipe)}
            elif contract.output_kind == 'model_learning_signal':
                hashes['learning_signatures_sha256'] = (actor.get('diagnosis') or {}).get('diagnosis_sha256') or digest(signal)
            output = build_artifact(contract.output_kind, source_state=before, capability_epoch=epoch,
                evidence_sha256=hashes, derived_from=artifact['artifact_sha256'])
        return build_transition(source['operator'], args['operator'], artifact=artifact, output=output,
                                target_state=before, capability_epoch=epoch)

    def _paper_export(self, key, candidate, args, transition):
        from .transitions import build_artifact
        op, epoch = args['operator'], args['capability_epoch'] + int(args['operator'] != 'data')
        state = self._kernel_identity(key, candidate)
        if op == 'data':
            proof = transition['refresh_proof']
            values = {'experience': {'experience_sha256': proof['added_sha256']},
                      'dataset': {'cumulative_sha256': proof['cumulative_sha256'], 'refresh_sha256': digest(proof)}}
        elif op == 'harness':
            values = {'genome': {'genome_sha256': state['component_sha256']['harness']}}
        else:
            checkpoint = candidate['model']['checkpoint']
            report = read_checkpoint(self.root / 'models', checkpoint, simulated=self.engine.simulated)
            values = {'checkpoint': {'checkpoint_sha256': checkpoint},
                      'training_report': {'training_report_sha256': digest(report)}}
        self._write_named(f'operator-export-{key}.json', {'operator': op,
            **({'reconciles': transition['reconciles']} if 'reconciles' in transition else {}),
            'artifacts': {kind: build_artifact(kind, source_state=state, capability_epoch=epoch,
                                               evidence_sha256=hashes) for kind, hashes in values.items()}})

    def _propose_aime(self, call, *, request=None):
        # With `prepare_id` or `authored`, the proposal itself sees, and is named by, today's request.
        receipt_call = call
        if request is not None:
            call = replace(call, arguments=request)
        args = call.arguments
        parent_key, operator, profile = (args[key] for key in ('parent', 'operator', 'profile'))
        parent = self._candidate(parent_key)
        source = self._paper_source(args, self._kernel_identity(parent_key, parent)) if self.paper_kernel is not None else None
        name = 'proposal-' + digest({'binding': self.binding(), 'request': args}) + '.json'
        saved = self._read_owned(self.root, name)
        if saved is not None:
            if saved.get('request') != args:
                raise ValueError('Published AIME proposal does not match its request')
            key, reason, transition = (saved[field] for field in ('candidate_id', 'reason', 'transition'))
            candidate = self._read_candidate(key) if key is not None else parent
            if key is not None and [part for part in OPERATORS if parent[part] != candidate[part]] != [operator]:
                raise ValueError('Published AIME proposal does not match its operator')
            if key is not None and operator == 'data':
                proof = self._fresh_proof(key, candidate)
                if (proof is None or proof['source_candidate_id'] != parent_key or proof != transition['refresh_proof']):
                    raise ValueError('Published AIME data proposal is missing its exact original refresh proof')
        else:
            if self.paper_kernel is not None:
                from .kernel_evidence import operator_card, validate_action
                validate_action(operator, operator_card(operator).action)
            candidate = deepcopy(parent)
            transition = {'edges': [], 'requires_refresh': False}
            reason = 'no_component_change'
            if operator == 'data':
                old_count = len(parent['data'])
                if self.model_driven:
                    candidate['data'], transition['synthesis'] = self._collect_model_synthesis(call, parent)
                elif self.aime['data_policy'] == 'affine':
                    candidate['data'], transition['synthesis'] = self._collect_synthesis(parent, profile, args['round'])
                else:
                    transition['rollout'] = {}
                    candidate['data'] = self._collect(parent, profile, args['round'], audit=transition['rollout'])
                new_count = len(candidate['data'])
                reason = 'data_capacity_reached' if old_count == self._capacity else 'no_new_verified_trajectories'
                transition['verified_added'] = new_count - old_count
                if new_count > old_count:
                    self._verify_data(candidate['data'])
                    key = self._id(candidate)
                    proof = self._fresh_proof(key, candidate) or self._data_proof(key, candidate, old_count)
                    if proof['source_candidate_id'] != parent_key:
                        raise ValueError('AIME refresh proof does not start from the requested parent')
                    self._write_named(f'refresh-{key}.json', proof)
                    transition['refresh_proof'] = proof
            elif operator == 'harness':
                if self.model_driven:
                    exemplars = self._eligible(parent)
                    if self.paper_kernel is not None:
                        candidate, proposed, screen, audit = self._harness_choice(call, parent)
                        transition['candidate_screen'] = screen
                    else:
                        proposed, audit = self._domain_proposal(call, parent, eligible=exemplars)
                    transition['actor'] = audit
                    if proposed is None:
                        reason = ('no_harness_candidate_survived_replay' if self.paper_kernel is not None
                                  else 'domain_proposal_declined')
                    else:
                        if self.paper_kernel is not None:
                            from .harness_genome import experience_patch, genome
                            before_prompt = genome(prompt=json.dumps(parent['harness'], sort_keys=True))
                            projected = experience_patch(before_prompt, {
                                'prompt': json.dumps(candidate['harness'], sort_keys=True)}, writable_slots=('prompt',))
                            transition['selected_harness_patch_sha256'] = digest(projected)
                        else:
                            candidate['harness'].update(proposed)
                        if candidate != parent:
                            self._revise_prompt(parent_key, candidate['harness'])
                            if proposed['exemplars']:
                                transition['edges'].append('D→H')
                                transition['verified_exemplars'] = {'row_sha256': proposed['exemplars'],
                                    'train_protocol_id': self._protocols['train'], 'data_sha256': digest(parent['data'])}
                elif profile == 'compact' and parent['model']['checkpoint'] and parent['harness']['exemplars']:
                    replay = self._prune_replay(parent, candidate)
                    transition['replay'] = replay
                    if replay['accepted']:
                        transition['edges'].append('M→H')
                    else:
                        candidate = deepcopy(parent)
                        reason = 'exemplar_replay_regressed'
                else:
                    exemplars, seen = [], set()
                    cap = 1 if profile == 'compact' else self.aime['max_exemplars']
                    for row in parent['data']:
                        if len(row['completion']) <= MAX_COMPLETION and row['id'] not in seen:
                            seen.add(row['id'])
                            exemplars.append(digest(row))
                            if len(exemplars) == cap:
                                break
                    candidate['harness'].update(instruction=profile, few_shot=bool(exemplars), exemplars=exemplars)
                    if candidate != parent:
                        self._revise_prompt(parent_key, candidate['harness'])
                    if exemplars and candidate != parent:
                        transition['edges'].append('D→H')
                        transition['verified_exemplars'] = {'row_sha256': exemplars,
                            'train_protocol_id': self._protocols['train'], 'data_sha256': digest(parent['data'])}
                if candidate != parent:
                    transition['edges'].append('H→D')
                    transition['requires_refresh'] = True
            elif not parent['data']:
                reason = 'no_verified_data'
            else:
                proof = self._fresh_proof(parent_key, parent)
                if proof is None:
                    reason = 'fresh_data_required'
                    transition['requires_refresh'] = True
                else:
                    proposed = None
                    if self.model_driven:
                        proposed, transition['actor'] = self._domain_proposal(call, parent)
                    if self.model_driven and proposed is None:
                        reason = 'domain_proposal_declined'
                    else:
                        if self.paper_kernel is not None:
                            candidate, chosen, screen = self._model_choice(parent, args, proof, proposed)
                            transition['candidate_screen'] = screen
                            if chosen is None:
                                reason = 'no_model_candidate'
                            else:
                                transition['actor']['portfolio_sha256'] = transition['actor']['proposal_sha256']
                                transition['actor']['proposal_sha256'] = digest(chosen)
                        else:
                            candidate['model'] = self._fit(parent, args, proof=proof, proposal=proposed)
                if candidate != parent:
                    transition.update(edges=['D→M', 'M→D'], requires_refresh=True, refresh_proof=proof,
                        training={'base_sha256': self.base_digest, 'label_scope': 'assistant_only',
                                  'cumulative_count': len(parent['data']), 'checkpoint': candidate['model']['checkpoint']})
                    if self.paper_kernel is not None:
                        plan = self._curriculum(parent['data'], args['round'])
                        transition['training']['curriculum_sha256'] = digest(plan)
                        transition['training']['retention_monitor'] = self._replay_retention(parent, candidate, plan)
            if self.paper_kernel is not None:
                from .kernel_evidence import build_kernel_execution
                actor = transition.get('actor') or transition.get('synthesis', {}).get('actor') or {}
                before = self._kernel_identity(parent_key, parent)
                after = self._kernel_identity(self._id(candidate), candidate)
                rejected = before == after and (actor.get('accepted') is False or reason in (
                    'fresh_data_required', 'no_harness_candidate_survived_replay'))
                transition['kernel_execution'] = build_kernel_execution(operator, before=before, after=after,
                    signal=(actor.get('diagnosis') or {}).get('signal_sha256') or
                           digest(self._paper_learning_signal(parent_key, parent)[1]),
                    diagnosis=(actor.get('diagnosis') or {}).get('diagnosis_sha256'),
                    proposal=actor.get('portfolio_sha256', actor.get('proposal_sha256')),
                    validation='rejected' if rejected else 'accepted', allow_no_op=before == after)
                handoff = self._paper_handoff(args, parent, transition, source)
                transition['edges'] = [] if handoff is None else [
                    {'data': 'D', 'harness': 'H', 'model': 'M'}[handoff['source']] + '→' +
                    {'data': 'D', 'harness': 'H', 'model': 'M'}[handoff['target']]]
                if handoff is not None:
                    transition['handoff'] = handoff
                    if (handoff['adapter'] == 'redundancy_reconciliation'
                            and self._strict_prompt_removal(parent, candidate)):
                        transition['reconciles'] = parent_key
            if candidate != parent:
                aime.check_components(candidate, self.aime, HARNESSES, allow_model_guidance=self.model_driven)
                key = self._write_candidate(candidate)
                reason = None
            else:
                key = None
            self._write_named(name, {'request': args, 'candidate_id': key, 'reason': reason, 'transition': transition})
        if self.paper_kernel is not None:
            from .kernel_evidence import validate_kernel_execution
            execution = transition['kernel_execution']
            validate_kernel_execution(execution)
            if (execution['stages'][0]['state'] != self._kernel_identity(parent_key, parent) or
                    execution['stages'][4]['state'] != self._kernel_identity(key or parent_key, candidate)):
                raise ValueError('Persisted kernel execution no longer matches the proposal states')
            if 'handoff' in transition:
                from .transitions import validate_transition
                validate_transition(transition['handoff'], target_state=execution['stages'][0]['state'],
                                    capability_epoch=args['capability_epoch'])
            if key is not None:
                self._paper_export(key, candidate, args, transition)
        output = self._candidate_data(key or parent_key, candidate, training=(
            key is not None and operator == 'model' and not self.engine.simulated))
        if key is None:
            output.update(candidate_id=None, reason=reason)
        if request is not None and self._authoring is not None:
            if 'prepare_id' in receipt_call.arguments:
                output['prepare_id'] = receipt_call.arguments['prepare_id']
            output.update(self._authored_summary())
        receipt = self._receipt(receipt_call, {**args, **output, 'transition': transition},
                                components=candidate if key is not None else None)
        if key is not None:
            self._candidates[key] = candidate
            self._hold_adapter(candidate)
        return receipt

    def _assert_base(self):
        if self._base_stamp is not None and model_stamp(self.base_path) != self._base_stamp:
            raise ValueError('AIME pinned base model changed after admission')

    def _checkpoint(self, model, candidate=None):
        self._assert_base()
        key = model['checkpoint']
        if key is None:
            return None
        payload = read_checkpoint(self.root / 'models', key, simulated=self.engine.simulated)
        if digest(payload) != model['checkpoint_sha256']:
            raise ValueError('MetaRSI model component no longer matches its checkpoint')
        if self.aime is not None:
            self._validate_fit(candidate, payload)
        return key if self.engine.simulated else self.root / 'models' / key / 'adapter'

    def _training_rows(self, data):
        harness = {'instruction': 'seed', 'few_shot': False}
        if self.aime is not None:
            harness['exemplars'] = []
        return [{'prompt': self._prompt(self._resolve_train_problem(row['id']), harness, []),
                 'completion': row['completion']} for row in data]

    def _validate_fit(self, candidate, payload):
        recipe, count = payload['recipe'], payload['samples']
        if (not isinstance(recipe, dict) or not 1 <= count <= len(candidate['data'])
                or recipe.get('profile') != 'meta-rsi/aime/v2' or recipe.get('base_sha256') != self.base_digest
                or recipe.get('engine') != self.engine.name or recipe.get('options') != self.options
                or recipe.get('train_protocol_id') != self._protocols['train']
                or recipe.get('label_scope') != 'assistant_only' or not aime.sha256_text(recipe.get('refresh_sha256'))
                or recipe.get('source_rows_sha256' if self.paper_kernel is not None else 'training_rows_sha256')
                   != digest(self._training_rows(candidate['data'][:count]))):
            raise ValueError('AIME adapter is not bound to the pinned base and verified cumulative train rows')
        if self.paper_kernel is not None:
            source = candidate['data'][:count]
            if 'paper_model_plan' not in recipe:
                raise ValueError('Paper Model checkpoint is missing its approved local fit plan')
            plan = self._curriculum(source, recipe['round'])
            if (recipe.get('curriculum_sha256') != digest(plan) or
                    self._read_owned(self.root, f'curriculum-{digest(plan)}.json') != plan):
                raise ValueError('AIME adapter curriculum is missing or changed since fitting')
            rows = dict(zip((row['id'] for row in source), self._training_rows(source), strict=True))
            order = [rows[key] for key in plan['ordered_row_ids']]
            if recipe.get('training_rows_sha256') != digest(order):
                raise ValueError('AIME adapter row order does not match its verified curriculum')

    def _fit(self, candidate, args, *, proof=None, proposal=None):
        # Fresh LoRA over the pinned base; never warm-start from the previous adapter.
        return fit_checkpoint(self.root / 'models', self.engine,
                              *self._fit_recipe(candidate, args, proof=proof, proposal=proposal))

    def _fit_recipe(self, candidate, args, *, proof=None, proposal=None):
        """The recipe of a fit and its training rows; the fit is published by the recipe's digest."""
        self._assert_base()
        if self.paper_kernel is not None:
            self._require_paper_training_rows(candidate)
        rows = self._training_rows(candidate['data'])
        original_digest = digest(rows)
        curriculum = self._curriculum(candidate['data'], args['round']) if self.paper_kernel is not None else None
        if curriculum is not None:
            by_problem = dict(zip((row['id'] for row in candidate['data']), rows, strict=True))
            rows = [by_problem[key] for key in curriculum['ordered_row_ids']]
        recipe = {'profile': PROFILE, 'engine': self.engine.name, 'base_sha256': self.base_digest,
                  'training_rows_sha256': digest(rows), 'round': args['round'], 'options': self.options,
                  'steps': self.options['steps'] * (2 if args['profile'] == 'detailed' else 1)}
        if curriculum is not None:
            recipe['source_rows_sha256'] = original_digest
            recipe['curriculum_sha256'] = digest(curriculum)
            recipe['curriculum_counts'] = {'samples': len(rows), 'batch_size': curriculum['batch_size'],
                                          'retention_monitors': len(curriculum['retention_monitor_ids'])}
            self._write_named(f'curriculum-{digest(curriculum)}.json', curriculum)
        if self.aime is not None:
            if not candidate['data'] or proof is None or proof != self._fresh_proof(self._id(candidate), candidate):
                raise ValueError('AIME fit requires durable verified fresh data on this exact candidate')
            self._verify_data(candidate['data'])
            recipe.update(profile='meta-rsi/aime/v2', label_scope='assistant_only',
                          train_protocol_id=self._protocols['train'], refresh_sha256=digest(proof))
        plan = None
        if self.paper_kernel is not None:
            from .aime_domain_policy import paper_model_plan
            plan = paper_model_plan(proposal, self.options, args['profile'], len(rows))
        if plan is not None:
            recipe.update(paper_model_plan=plan, operator_proposal_sha256=digest(plan['proposal']), steps=plan['steps'])
            if not self.engine.simulated:
                recipe['fit_overrides'] = plan['worker']
        elif proposal is not None:
            from .aime_domain_policy import compile_model_recipe
            if not self.engine.simulated:
                recipe['fit_overrides'] = compile_model_recipe(proposal, base_learning_rate=self.options['learning_rate'])
            recipe['operator_proposal_sha256'] = digest(proposal)
        return recipe, rows

    def _prompt(self, problem, harness, data):
        if self.aime is not None:
            by_digest = {digest(row): row for row in data} if harness['exemplars'] else {}
            examples = [by_digest[key] for key in harness['exemplars'] if by_digest[key]['id'] != problem.id]
            demonstrations = ''.join(f"\n\nQuestion: {row['prompt']}\nAnswer: {row['completion']}" for row in examples)
            guidance = ('\nOptional solving guidance (does not change the answer format): ' + harness['guidance'] + '\n'
                        if 'guidance' in harness else '')
            return [{'role': 'system', 'content': HARNESSES[harness['instruction']] + guidance + ' '
                     + problem.verifier.answer_format + demonstrations}, {'role': 'user', 'content': problem.prompt}]
        demonstrations = ''
        if harness['few_shot']:
            examples = [row for row in data if row['id'] != problem.id][:2]
            demonstrations = ''.join(f"Question: {row['prompt']}\nAnswer: {row['completion']}\n\n" for row in examples)
        return (HARNESSES[harness['instruction']] + ' ' + problem.verifier.answer_format + '\n\n'
                + demonstrations + f'Question: {problem.prompt}\nAnswer:')

    def _generate(self, candidate, problems, *, count, round_number=0, sample=False, certificate=False):
        checkpoint = self._checkpoint(candidate['model'], candidate)
        harness = candidate['harness']
        rows = [{'question': problem.prompt, 'prompt': self._prompt(problem, harness, candidate['data'])}
                for problem in problems]
        if certificate:
            from .aime_curriculum import SUBSET_RESIDUE_CERTIFICATE_INSTRUCTION
            for row in rows:
                row['prompt'][-1]['content'] += '\n' + SUBSET_RESIDUE_CERTIFICATE_INSTRUCTION
        temperature = self.options['temperature'] if sample else 0.0
        answers = self.engine.generate(rows, count, model={'checkpoint': checkpoint}, harness=harness,
            round_number=round_number, sample=temperature > 0, temperature=temperature)
        if len(answers) != len(problems) or any(len(group) != count for group in answers):
            raise RuntimeError('MetaRSI engine returned an incomplete generation batch')
        def attempt(answer):
            if self.aime is not None and isinstance(answer, dict) and answer.get('status') == 'truncated':
                return MathAttempt(answer['completion'], 'truncated', answer['finish_reason'], simulated=self.engine.simulated)
            return MathAttempt(answer if _text(answer) else None, 'answered' if _text(answer) else 'invalid_format',
                               simulated=self.engine.simulated)
        return [[attempt(answer) for answer in group] for group in answers]

    def _eligible(self, candidate):
        """Digests of the parent's verified rows a Harness proposal may pin, most recent last."""
        return list({row['id']: digest(row) for row in candidate['data']
                     if len(row['completion']) <= MAX_COMPLETION}.values())[-24:]

    def _brief(self, args, candidate, *, eligible=(), train_records=()):
        """The Lab-computed inputs of a proposal's authored requests: aggregates, digests and bounds."""
        from . import authoring
        op, paper = args['operator'], self.paper_kernel is not None
        context = {'round': args['round'], 'data_count': len(candidate['data']),
                   'remaining_capacity': self._capacity - len(candidate['data']),
                   'has_adapter': candidate['model']['checkpoint'] is not None,
                   'data_fresh': self._fresh_proof(args['parent'], candidate) is not None}
        for role in (() if paper and op in ('data', 'harness') else ('search', 'validation')):
            if role in self._measured.get(args['parent'], []):
                signal = self._diagnostic(args['parent'], role)
                context[role] = {k: signal[k] for k in ('count', 'correct', 'invalid_format', 'truncated',
                                                        'prompt_overlength') if k in signal}
        bounds = {'eligible_exemplars': list(eligible), 'max_tasks': 2 if args['profile'] == 'compact' else 4,
                  'max_exemplars': min(self.aime['max_exemplars'], 1 if args['profile'] == 'compact' else 2)}
        if paper and op == 'data':
            bounds['allow_authored'] = True
        if paper and op == 'model' and candidate['data']:  # Without data no Model proposal is authored.
            from .aime_domain_policy import paper_model_space
            bounds['model_choices'] = paper_model_space(self.options, args['profile'], len(candidate['data']))
        if paper and op == 'harness':
            bounds['allow_clear_guidance'] = True
        brief = {'candidate_id': args['parent'], 'actor_model': candidate['model']['checkpoint'],
                 'train_protocol_id': self._protocols['train'], 'context': context, 'bounds': bounds}
        if not paper:
            return brief
        adapter_context = {'program_intent': args['program_step']}
        source = self._read_owned(self.root, f"operator-export-{args['parent']}.json")
        if source is not None:
            edge = f"{source['operator']}->{op}"
            guidance = args['transition_guidance'].get(edge)
            if guidance is not None:
                adapter_context['transition_advice'] = guidance
            if edge == 'model->harness':
                checkpoint = candidate['model']['checkpoint']
                report = read_checkpoint(self.root / 'models', checkpoint, simulated=self.engine.simulated)
                adapter_context['training_report'] = {'samples': report['samples'],
                    'active_exemplar_count': len(candidate['harness']['exemplars']),
                    'active_guidance': candidate['harness'].get('guidance')}
        brief.update(kernel_state_sha256=self._kernel_identity(args['parent'], candidate)['state_sha256'],
                     adapter_context=adapter_context)
        if op == 'data':
            from .aime_diagnosis import project_evidence
            brief.update(observed_behavior_source=args['parent'],
                         evidence=project_evidence(train_records=train_records),
                         experience_sha256=authoring.experience_digest(train_records))
        elif op == 'model':
            origin, evidence = self._paper_learning_signal(args['parent'], candidate, train_records)
            brief.update(observed_behavior_source=origin, evidence=evidence)
        return brief

    def _domain_diagnosis(self, brief, args, shard=None):
        from . import authoring
        messages = authoring.diagnosis_messages(brief, args, shard)
        binding = authoring.diagnosis_binding(messages, args['round'])
        name = authoring.authored_name('diagnosis', binding)
        record = self._read_owned(self.root, name)
        if record is None:
            raw = self._authored('diagnosis', binding)
            record = authoring.diagnosis_record(brief, args, raw, shard)
            self._write_named(name, record)
        _, evidence = authoring.diagnosis_source(brief, shard)
        if record['request_sha256'] != binding or record['signal_sha256'] != digest(evidence) or (record['accepted'] and
                digest(record['diagnosis']) != record['diagnosis_sha256']):
            raise LabToolError('Immutable model diagnosis differs from its canonical state binding')
        return record

    def _domain_proposal(self, call, candidate, *, eligible=(), gap=None, train_records=()):
        from . import authoring
        from .aime_domain_policy import PROTOCOL, parse_portfolio, parse_proposal
        args = call.arguments
        op = args['operator']
        brief = self._brief(args, candidate, eligible=eligible, train_records=train_records)
        bounds = brief['bounds']
        paper_data = self.paper_kernel is not None and op == 'data'
        portfolio = authoring.portfolio(brief, args)
        shard = gap['harness_shard'] if portfolio and op == 'harness' else None
        diagnosis = (self._domain_diagnosis(brief, args, shard) if self.paper_kernel is not None else None)
        if shard is not None and not diagnosis['accepted']:
            return None, {'accepted': False, 'reason': 'invalid_shard_diagnosis',
                          'diagnosis': {k: v for k, v in diagnosis.items() if k != 'diagnosis'}}
        directive = None
        if paper_data:
            directive = authoring.compose_directive(brief['evidence']['train'], brief['experience_sha256'],
                                                    self._protocols['train'], diagnosis)
            if directive is None:
                return None, {'protocol': PROTOCOL, 'accepted': False, 'reason': 'no_verified_train_directive'}
        messages = authoring.domain_messages(brief, args, gap=gap, diagnosis=diagnosis, directive=directive)
        binding = authoring.domain_binding(args, self._protocols['train'], messages)
        name = authoring.authored_name('proposal', binding)
        def checked(raw):
            if paper_data:
                return authoring.paper_data_proposal(bounds, raw)
            patch = (parse_portfolio if portfolio else parse_proposal)(op, raw, **bounds)
            if portfolio and op == 'model':
                from .aime_domain_policy import paper_model_plan
                plans = [paper_model_plan(p, self.options, args['profile'], len(candidate['data'])) for p in patch]
                if len({digest([p['worker'], p['steps']]) for p in plans}) != len(plans):
                    raise ValueError('Duplicate materialized Model training recipe')
            return patch

        prior = self._read_owned(self.root, name)
        if prior is not None:
            if prior.get('request_sha256') != binding or not aime.sha256_text(prior.get('response_sha256')):
                raise LabToolError('Domain proposal replay did not match its immutable binding')
            raw = prior['response']
            if not isinstance(raw, str) or digest(raw) != prior['response_sha256']:
                raise LabToolError('Domain proposal replay changed after publication')
        else:
            raw = authoring.cap_response('proposal', self._authored('proposal', binding))
            self._write_named(name, {'request_sha256': binding, 'response_sha256': digest(raw), 'response': raw})
        audit = {'protocol': PROTOCOL, 'request_sha256': binding, 'response_sha256': digest(raw), 'accepted': False,
                 **({'train_directive': directive} if directive is not None else {}),
                 **({'diagnosis': {k: v for k, v in diagnosis.items() if k != 'diagnosis'}} if diagnosis else {})}
        try:
            proposal = checked(raw)
        except ValueError as exc:
            return None, {**audit, **({'reason': str(exc)} if self.paper_kernel is not None else {})}
        audit.update(accepted=True, proposal_sha256=digest(proposal))
        return proposal, audit

    def _paper_data_clear(self, problem):
        return (aime_synthesis.screen_prompt(problem.prompt, self._development_exclusion)
                and (self._exclusion is None or aime_synthesis.screen_prompt(problem.prompt, self._exclusion)))

    def _paper_row_gate(self, row):
        row_key = digest(row)
        ref = self._read_owned(self.root, f'curriculum-row-{row_key}.json')
        if ref is None:
            return None
        gate = ref.get('admission_sha256')
        if not aime.sha256_text(gate):
            raise ValueError('Missing paper record admission receipt')
        record = self._read_owned(self.root, f'data-record-{gate}.json')
        if (not record or digest(record) != gate or ref.get('row_sha256') != row_key or record['row_sha256'] != row_key
                or ref['lane'] != record['lane'] or record['train_protocol'] != self._protocols['train']
                or record['exclusion_sha256'] != self._exclusion_hash or record['protocol'] != 'paper-three-record-gates/v1'):
            raise ValueError('Paper record admission receipt does not match training data or screening protocol')
        return record

    def _publish_paper_gate(self, row, lane, release, source, correctness, used, novelty, directive=None):
        receipt = {'row_sha256': digest(row), 'protocol': 'paper-three-record-gates/v1',
                   'lineage': source, 'directive_sha256': digest(directive) if directive else None,
                   'correctness': correctness, 'novelty': novelty, 'released_id': release,
                   'train_protocol': self._protocols['train'], 'exclusion_sha256': self._exclusion_hash,
                   'provenance': 'pinned_private_corpus' if self._exclusion else 'mounted_development_only',
                   'lane': lane, 'cost': {'record_answer_draws': used, 'release_presolves': 1}}
        gate, key = digest(receipt), receipt['row_sha256']
        self._write_named(f'data-record-{gate}.json', receipt)
        # The first admission of an exact row remains its curriculum origin. Later
        # independent probes can have a different release/lineage, stored separately.
        if self._paper_row_gate(row) is None:
            self._write_named(f'curriculum-row-{key}.json', {'row_sha256': key, 'lane': lane, 'admission_sha256': gate})
        return gate

    def _require_paper_training_rows(self, candidate):
        for row in candidate['data']:
            p = self._resolve_train_problem(row['id'])
            if p is None or not self._paper_data_clear(p):
                raise ValueError('Paper Data record did not pass provenance screening')
            if not self._paper_row_gate(row):
                raise ValueError('Missing paper record admission receipt for training')

    @staticmethod
    def _quality_item(problem, attempt, anchor):
        """The fixed checks before a semantic review: a verdict without one, or the item to review."""
        from .aime_domain_policy import solve_contract
        if not all(solve_contract(a.completion) for a in (attempt, anchor)):
            return None
        exact = aime_synthesis.check_arithmetic_target(problem.prompt, attempt.completion)
        if exact is not None:
            if exact and aime_synthesis.check_arithmetic_target(problem.prompt, anchor.completion):
                return 'independent_arithmetic'
            return None
        # An integer match cannot certify a free-form derivation. Independent blind
        # solve precedes the isolated target-model semantic review; no gold is shown.
        if not attempt.completion.strip().split(r'\boxed{')[0].strip():
            return None
        return {'problem': problem.prompt, 'draft': attempt.completion.strip(), 'blind': anchor.completion.strip()}

    def _original_quality(self, candidate, problem, attempt, anchor, round_number):
        from . import authoring
        from .aime_domain_policy import quality_approved
        item = self._quality_item(problem, attempt, anchor)
        if type(item) is not dict:
            return item
        messages = authoring.quality_messages(item)
        pin = authoring.quality_pin(self._id(candidate), round_number, messages)
        name = authoring.authored_name('quality', pin)
        saved = self._read_owned(self.root, name)
        if saved is None:
            reply = self._authored('quality', pin, item=item)
            saved = {'request_sha256': pin, 'reply': authoring.cap_response('quality', reply)}
            self._write_named(name, saved)
        if saved.get('request_sha256') == pin and quality_approved(saved.get('reply')):
            return 'independent_blind_and_semantic_review'
        return None

    def _gate_authored(self, candidate, blind, released, spec, round_number, report=None):
        from . import authoring
        from .aime_domain_policy import materialize_authored, revised_authored, solve_contract
        problem, provenance = materialize_authored(spec)
        # `gate_authored` fixes the draws once, so the later `propose` gates the drafts on the same ones.
        draws_name = f"authored-anchors-{provenance['spec_sha256']}-{round_number}.json"
        draws = self._read_owned(self.root, draws_name)
        probing = self._authoring is not None and self._authoring['stages'] is not None

        def stage(value, item=None):
            if report is not None:
                report.update(stage=value, **({'review_item': self._review_item(item)} if item else {}))

        def publish(attempts):
            if probing and draws is None:
                self._write_named(draws_name, {'presolve': self._attempt_json(pre),
                                               'anchors': [self._attempt_json(a) for a in attempts]})

        pre = self._attempt(draws['presolve']) if draws else self._generate(released, [problem], count=1)[0][0]
        precheck, = self.verify([problem], [pre])
        if precheck is None or not precheck.parsed:
            publish([])
            return stage('presolve_unparsed')
        # Fix blind evidence before any repair. Neither anchor ever sees a draft or
        # revision, and the author never sees anchors, reference labels, or a judge verdict.
        anchors = ([self._attempt(a) for a in draws['anchors']] if draws else
                   [self._generate(blind, [problem], count=1, sample=True,
                                   round_number=1024 + 2 * round_number + offset)[0][0] for offset in (0, 1)])
        publish(anchors)
        if not all(a.status == 'answered' and solve_contract(a.completion) for a in anchors):
            return stage('anchors_invalid')
        initial = spec
        for revision in range(2):
            problem, provenance = materialize_authored(spec)
            draft = MathAttempt(spec['derivation'] + '\n' + rf"\boxed{{{spec['claimed_answer']:03d}}}")
            if all(v and v.correct for v in self.verify([problem, problem], anchors)):
                try:
                    quality = self._original_quality(candidate, problem, draft, anchors[-1], round_number)
                except _AuthoringNeeded as need:
                    return stage('needs_review', need.item)
                if quality:
                    if not probing:
                        self._write_named(f"authored-task-{provenance['spec_sha256']}.json", spec)
                    precheck, = self.verify([problem], [pre])
                    lane = 'already_held' if precheck.correct else 'frontier'
                    stage('approved')
                    return (problem, draft, lane, quality,
                            {**provenance, 'revision_count': revision, 'first_draft_sha256': digest(initial),
                             'blind_completion_sha256': [digest(a.completion) for a in anchors]})
            if revision:
                break
            messages = authoring.revision_messages(spec)
            binding = authoring.revision_binding(self._id(candidate), messages, round_number)
            name = authoring.authored_name('revision', binding)
            saved = self._read_owned(self.root, name)
            if saved is None:
                try:
                    reply = self._authored('revision', binding)
                except _AuthoringNeeded:
                    return stage('needs_revision')
                saved = {'response': authoring.cap_response('revision', reply)}
                self._write_named(name, saved)
            spec = revised_authored(spec, saved['response'])
            if spec is None:
                break
        return stage('rejected')

    def _attempt(self, value):
        return MathAttempt(value['completion'], value['status'], value['finish_reason'],
                           simulated=self.engine.simulated)

    def _admissible_completion(self, completion):
        """Whether a verified completion may be stored as a training row (non-empty, within the row bound)."""
        return bool(completion) and len(completion) <= aime.completion_char_limit(self.aime)

    @staticmethod
    def _attempt_json(attempt):
        return {'completion': attempt.completion, 'status': attempt.status, 'finish_reason': attempt.finish_reason}

    def _data_rollout(self, args, candidate):
        """The blind train rollout a model-driven Data proposal starts from, or None when it has none.

        Blind greedy solves of fresh train originals and, with the paper kernel, a blind anchor and a
        released presolve of each recovery. A `prepare` persists it once; its `propose` replays it."""
        paper = self.paper_kernel is not None
        seen = {row['id'] for row in candidate['data']}
        prepared = self._authoring['prepared'] if self._authoring is not None else None
        remaining = [ident for ident in self._train_rows if ident not in seen]
        if len(candidate['data']) >= self._capacity or not remaining and self.paper_kernel is None:
            if prepared is not None and prepared['rollout'] is not None:
                raise LabToolError('The prepared train rollout no longer matches this Data proposal')
            return None
        start = (args['round'] * 7) % len(remaining) if remaining else 0
        width = (len(remaining) if self.paper_kernel is not None else
                 min(8 if args['profile'] == 'compact' else 16, len(remaining)))
        originals = [self._train_rows[remaining[(start + i) % len(remaining)]] for i in range(width)]
        if paper:
            # Even a nominally training-only episode must not send a known evaluation
            # duplicate into the solver or the synthesis Experience in the first place.
            originals = [p for p in originals if self._paper_data_clear(p)]
        blind = {**candidate, 'harness': {**candidate['harness'], 'few_shot': False, 'exemplars': []}}
        released_id = None
        if paper:
            released_id = self._selected or self._seed_id
            blind = {**candidate, 'harness': self._seed['harness']}
        saved = prepared['rollout'] if prepared is not None else None
        if prepared is not None and (saved is None or saved['originals'] != [p.id for p in originals]
                                     or saved['released'] != released_id):
            raise LabToolError('The prepared train rollout no longer matches this Data proposal')
        attempts = ([self._attempt(a) for a in saved['attempts']] if saved is not None else
                    [rows[0] for rows in self._generate(blind, originals, count=1)] if originals else [])
        checks = self.verify(originals, attempts)
        recoveries = [(p, a) for p, a, v in zip(originals, attempts, checks, strict=True)
                      if v is not None and v.correct]
        anchors, presolves, reviews = [], [], []
        if paper:
            items = [p for p, _ in recoveries]
            if saved is not None:
                anchors, presolves = ([self._attempt(a) for a in saved[key]] for key in ('anchors', 'presolves'))
            elif items:
                anchors = [group[0] for group in self._generate(blind, items, count=1, sample=True,
                           round_number=8192 + args['round'])]
                presolves = [group[0] for group in self._generate(self._candidate(released_id), items, count=1)]
            for (p, a), anchor, checked, check in zip(recoveries, anchors, self.verify(items, anchors),
                                                      self.verify(items, presolves), strict=True):
                if checked and checked.correct and check and check.parsed:
                    reviews.append((p, a, anchor, check))
        return {'originals': originals, 'blind': blind, 'released_id': released_id, 'attempts': attempts,
                'checks': checks, 'recoveries': recoveries, 'reviews': reviews,
                'encoded': {'originals': [p.id for p in originals], 'released': released_id,
                            **{key: [self._attempt_json(a) for a in value] for key, value in (
                                ('attempts', attempts), ('anchors', anchors), ('presolves', presolves))}}}

    @staticmethod
    def _public_gap(failed):
        # The model sees verified failure counts and broad train-only task types, never rows or answer keys.
        def classify(prompt):
            text = prompt.casefold()
            if any(w in text for w in ('ways', 'subsets', 'arrangements', 'choose', 'combinations', 'probability')):
                return 'counting_or_probability'
            if any(w in text for w in ('remainder', 'modulo', 'divisible', 'prime')):
                return 'number_theory'
            return 'other_math'
        public_gap = {label: sum(classify(p.prompt) == label for p, _ in failed) for label in (
            'counting_or_probability', 'number_theory', 'other_math')}
        public_gap['failed_attempts'] = len(failed)
        public_gap['truncated_attempts'] = sum(attempt.status == 'truncated' for _, attempt in failed)
        return public_gap

    def _collect_model_synthesis(self, call, candidate):
        from .aime_domain_policy import AUTHORED, materialize_authored, materialize_task
        args = call.arguments
        paper = self.paper_kernel is not None
        # `gate_authored` walks this proposal up to its authored drafts, publishing no admission.
        probing = self._authoring is not None and self._authoring['stages'] is not None
        data = deepcopy(candidate['data'])
        seen = {row['id'] for row in data}
        audit = {'rule': 'observed-train-gap-model-v1', 'fresh_blind_originals': 0, 'fresh_original_failures': 0,
                 'verified_original_recoveries': 0, 'nominated': 0, 'already_held': 0,
                 'rejected_by_anchor_or_verifier': 0, 'admitted': []}
        rollout = self._data_rollout(args, candidate)
        if rollout is None:
            return data, audit
        originals, blind, attempts, checks = (rollout[key] for key in ('originals', 'blind', 'attempts', 'checks'))
        if paper:
            released_id = rollout['released_id']
            released = self._candidate(released_id)
            audit.update(record_gate='paper-three-record-gates/v1', presolve_release=released_id,
                         provenance_scope='pinned_private_corpus' if self._exclusion else 'mounted_development_only')

        def gate_receipt(row, lane, source, correctness, used, novelty, *, directive=None):
            if probing:
                return
            gate = self._publish_paper_gate(row, lane, released_id, source, correctness, used, novelty, directive)
            audit.setdefault('record_gates', []).append(gate)

        def admit(problem, attempt):
            completion = attempt.completion
            if problem.id in seen or len(data) >= self._capacity or not self._admissible_completion(completion):
                return None
            row = {'id': problem.id, 'prompt': problem.prompt, 'completion': completion.strip()}
            seen.add(problem.id)
            data.append(row)
            return row

        failed = [(p, a) for p, a, v in zip(originals, attempts, checks, strict=True) if v is None or not v.correct]
        audit.update(fresh_blind_originals=len(originals), fresh_original_failures=len(failed))
        if paper:
            for p, a, anchor, check in rollout['reviews']:
                quality = self._original_quality(candidate, p, a, anchor, args['round'])
                if quality and (row := admit(p, a)):
                    # Original verified train rows are not newly synthesized frontier value.
                    lane = 'already_held' if check.correct else 'recovered'
                    gate_receipt(row, lane, {'external_train_ref': digest([self._protocols['train'], p.id])},
                                 quality, 2, 'held' if check.correct else 'not_solved')
                    audit['verified_original_recoveries'] += 1
        else:
            for p, a in rollout['recoveries']:
                if admit(p, a):
                    audit['verified_original_recoveries'] += 1
        if not failed or len(data) >= self._capacity:
            return data, audit
        public_gap = self._public_gap(failed)
        training_signal = [self.record(p, a, v) for p, a, v in zip(originals, attempts, checks, strict=True)]
        proposal, audit['actor'] = self._domain_proposal(call, candidate, gap=public_gap, train_records=training_signal)
        if proposal is None:
            return data, audit

        def norm(value):
            return ' '.join(normalize('NFKC', value).casefold().split())
        known = ({norm(p.prompt) for p in self._train_rows.values()} if paper else
                 {norm(p.prompt) for name in self.cohorts.values() for p in self.datasets[name]})
        known.update(norm(row['prompt']) for row in data)
        pool = []
        authored = []
        stages = self._authoring['stages'] if probing else None
        for spec in proposal['tasks']:
            general = paper and spec['family'] == AUTHORED
            problem, provenance = (materialize_authored if general else materialize_task)(spec)
            normalized = norm(problem.prompt)
            report = None
            if general and stages is not None:
                report = {'spec_sha256': provenance['spec_sha256'], 'stage': 'not_nominated'}
                stages.append(report)
            if problem.id not in seen and normalized not in known and (not paper or self._paper_data_clear(problem)):
                known.add(normalized)
                if general:
                    authored.append((spec, report))
                else:
                    pool.append((problem, provenance))
        audit['nominated'] = len(pool) + len(authored)
        for spec, report in authored:
            result = self._gate_authored(candidate, blind, released, spec, args['round'], report)
            if result is None:
                audit['rejected_by_anchor_or_verifier'] += 1
                continue
            p, draft, lane, quality, provenance = result
            if (row := admit(p, draft)):
                held = lane == 'already_held'
                audit['already_held'] += int(held)
                gate_receipt(row, lane, audit['actor']['train_directive']['experience_sha256'], quality, 2,
                             'held' if held else 'not_solved', directive=audit['actor']['train_directive'])
                audit.setdefault('consolidation' if held else 'admitted', []).append({**provenance,
                                      'item_sha256': digest(p.id), 'row_sha256': digest(row)})
        if not pool or probing:
            return data, audit

        def blind_draw(items, seed):
            return [batch[0] for batch in self._generate(blind, items, count=1, sample=True, round_number=seed,
                                                         certificate=paper)]
        items = [p for p, _ in pool]
        greedy = [a[0] for a in self._generate(released if paper else blind, items, count=1)]
        presolves = list(zip(pool, self.verify(items, greedy), strict=True))
        unknown = [pair for pair, check in presolves if (check is None or not check.correct)
                   and (not paper or check is not None and check.parsed)]
        retained = [pair for pair, check in presolves if check is not None and check.correct]
        audit['already_held'] += len(retained)
        if self.paper_kernel is not None:
            if retained:
                problems = [p for p, _ in retained]
                monitor = blind_draw(problems, 4096 + args['round'])
                for (p, provenance), attempt, v in zip(retained, monitor, self.verify(problems, monitor), strict=True):
                    if v is None or not v.correct:
                        continue
                    certificate = self._checked_certificate(p, attempt)
                    if certificate and (row := admit(p, attempt)):
                        gate_receipt(row, 'already_held', audit['actor']['train_directive']['experience_sha256'],
                                     'blind_enumeration_and_dp', 1, 'held', directive=audit['actor']['train_directive'])
                        audit.setdefault('consolidation', []).append({**provenance, 'item_sha256': digest(p.id),
                            'row_sha256': digest(row), **({'certificate_sha256': digest(certificate)} if certificate else {})})
        if not unknown:
            return data, audit
        # Independent invocations with distinct round seeds; neither sees the other completion or the reference.
        problems = [p for p, _ in unknown]
        left = blind_draw(problems, 1024 + args['round'] * 2)
        right = blind_draw(problems, 1025 + args['round'] * 2)
        for (p, provenance), attempt, anchor, a, b in zip(unknown, left, right, self.verify(problems, left),
                                                        self.verify(problems, right), strict=True):
            proofs = []
            if paper:
                proofs = [self._checked_certificate(p, atry) for atry in (attempt, anchor)]
            if a is None or not a.correct or b is None or not b.correct or any(proof is None for proof in proofs):
                audit['rejected_by_anchor_or_verifier'] += 1
            elif (row := admit(p, attempt)) is not None:
                if self.paper_kernel is not None:
                    gate_receipt(row, 'frontier', audit['actor']['train_directive']['experience_sha256'],
                                 'blind_enumeration_and_dp', 2, 'not_solved', directive=audit['actor']['train_directive'])
                audit['admitted'].append({**provenance, 'item_sha256': digest(p.id), 'row_sha256': digest(row),
                    'blind_completion_sha256': [digest(attempt.completion), digest(anchor.completion)],
                    **({'certificate_sha256': [digest(proof) for proof in proofs]} if proofs else {})})
        return data, audit

    @staticmethod
    def _checked_certificate(problem, attempt):
        from .aime_curriculum import check_subset_residue_completion, subset_residue_spec_from_id
        if not attempt.completion:
            return None
        try:
            return check_subset_residue_completion(subset_residue_spec_from_id(problem.id), attempt.completion.strip())
        except ValueError:
            return None

    def _curriculum(self, data, round_number):
        from .aime_curriculum import ALREADY_HELD, REPLAY, plan_curriculum
        labels = {}
        for row in data:
            key = digest(row)
            record = self._read_owned(self.root, f'curriculum-row-{key}.json')
            if record is not None and record.get('row_sha256') != key:
                raise ValueError('Curriculum provenance changed its verified row')
            labels[row['id']] = REPLAY if record is None else record['lane']
        plan = plan_curriculum(labels, seed=self.options['seed'], round_number=round_number,
                               min_retention=int(ALREADY_HELD in labels.values()))
        return plan

    def _replay_retention(self, parent, candidate, plan):
        ids = plan['retention_monitor_ids']
        if not ids:
            return {'count': 0, 'preserved': 0, 'regressed': 0, 'scope': 'verified_already_held_training_monitor'}
        problems = [self._resolve_train_problem(key) for key in ids]
        def vector(value):
            attempts = [group[0] for group in self._generate(value, problems, count=1)]
            return [check is not None and check.correct for check in self.verify(problems, attempts)]
        before, after = vector(parent), vector(candidate)
        return {'count': len(ids), 'preserved': sum(a and b for a, b in zip(before, after, strict=True)),
                'regressed': sum(a and not b for a, b in zip(before, after, strict=True)),
                'scope': 'verified_already_held_training_monitor'}

    def _collect_synthesis(self, candidate, profile, round_number):
        data = deepcopy(candidate['data'])
        audit = {'rule': 'aime-affine-v1', 'nominated': 0, 'already_held': 0,
                 'rejected_by_anchor_or_verifier': 0, 'admitted': []}
        if len(data) >= MAX_ROWS:
            return data, audit
        train = tuple(self._train_rows.values())
        width = min(len(train), 2 if profile == 'compact' else 4, MAX_ROWS - len(data))
        start = (round_number * width) % len(train)
        prior = {row['id'] for row in data}
        nominations = [aime_synthesis.propose(train[(start + i) % len(train)], self.options['seed'], round_number)
                       for i in range(width)]
        pool = [(p, source) for pair in nominations if pair is not None for p, source in (pair,) if p.id not in prior]
        if not pool:
            return data, audit
        audit['nominated'] = len(pool)
        tasks = [p for p, _ in pool]
        # Held-knowledge check is a blind greedy solve by the current system.
        first = [group[0] for group in self._generate(candidate, tasks, count=1)]
        checks = self.verify(tasks, first)
        remaining = [(p, source) for (p, source), check in zip(pool, checks, strict=True)
                     if check is None or not check.correct]
        audit['already_held'] = len(pool) - len(remaining)
        if not remaining:
            return data, audit
        tasks = [p for p, _ in remaining]
        # The same target model independently draws a blind author answer and
        # an Anchor answer. Neither sees a reference, earlier reply, or dev row.
        left = [group[0] for group in self._generate(candidate, tasks, count=1, sample=True,
                                                    round_number=round_number * 2 + 1)]
        right = [group[0] for group in self._generate(candidate, tasks, count=1, sample=True,
                                                     round_number=round_number * 2 + 2)]
        author_checks, anchor_checks = self.verify(tasks, left), self.verify(tasks, right)
        for (problem, source), attempt, authored, anchored in zip(remaining, left, author_checks, anchor_checks,
                                                                  strict=True):
            if (authored is None or not authored.correct or anchored is None or not anchored.correct
                    or len(attempt.completion) > aime.completion_char_limit(self.aime)):
                audit['rejected_by_anchor_or_verifier'] += 1
                continue
            row = {'id': problem.id, 'prompt': problem.prompt, 'completion': attempt.completion.strip()}
            data.append(row)
            audit['admitted'].append({**source, 'item_id': problem.id, 'row_sha256': digest(row)})
        return data, audit

    def _collect(self, candidate, profile, round_number, *, audit=None):
        data = deepcopy(candidate['data'])
        if audit is not None:
            audit.update(attempted=0, truncated=0, verifier_correct=0, too_long_for_storage=0)
        if len(data) == MAX_ROWS:
            return data
        train = self.datasets[self.cohorts['train']]
        start = (round_number * MAX_ROWS) % len(train)
        cohort = tuple(train[(start + i) % len(train)] for i in range(min(MAX_ROWS, len(train))))
        count = 3 if profile == 'compact' else 4
        groups = self._generate(candidate, cohort, count=count, round_number=round_number, sample=True)
        problems = [problem for problem in cohort for _ in range(count)]
        attempts = [attempt for group in groups for attempt in group]
        seen = {(row['id'], row['completion'].strip()) for row in data}
        checks = self.verify(problems, attempts)
        completion_limit = aime.completion_char_limit(self.aime)
        if audit is not None:
            audit.update(attempted=len(attempts), truncated=sum(x.status == 'truncated' for x in attempts),
                verifier_correct=sum(x is not None and x.correct for x in checks),
                too_long_for_storage=sum(x is not None and x.correct and len(a.completion) > completion_limit
                                         for a, x in zip(attempts, checks, strict=True)))
        for problem, attempt, check in zip(problems, attempts, checks, strict=True):
            if check is None or not check.correct or len(attempt.completion) > completion_limit:
                continue
            if self.aime is not None and max(len(problem.id), len(problem.prompt)) > aime.MAX_TRAIN_TEXT:
                continue
            key = (problem.id, attempt.completion.strip())
            if key not in seen:
                data.append({'id': problem.id, 'prompt': problem.prompt, 'completion': attempt.completion.strip()})
                seen.add(key)
                if len(data) == MAX_ROWS:
                    break
        return data

    def _indices(self, indices, role):
        """The offsets a development evaluation answers, in order; None for the whole split."""
        size = len(self.datasets[self.cohorts[role]])
        if indices is not None and (type(indices) is not list or not indices or len(set(indices)) != len(indices)
                                    or any(type(i) is not int or not 0 <= i < size for i in indices)):
            raise LabToolError('indices must be null or distinct offsets into the split')
        return indices

    def _evaluate(self, call, *, baseline, indices=None):
        """One evaluation. Only a whole split measures a candidate: an evaluation of the items at `indices`
        (screening) writes no aggregate diagnostic or paired vector and leaves the candidate unmeasured."""
        role, key = call.arguments['split'], call.arguments['candidate_id']
        candidate = self._candidate(key)
        if (self.paper_kernel is not None and key != self._seed_id and
                self._fresh_proof(key, candidate) is not None):
            raise LabToolError('A verified Data stage is a training input, not a measured capability candidate')
        result = self.evaluate(call.call_id, {'split': self.cohorts[role], '_role': role, 'candidate_id': key,
            'baseline': baseline, '_candidate': candidate, **({'_indices': indices} if indices is not None else {})})
        if role != 'test' and indices is None:
            if self.aime is not None:
                name = self._diagnostic_name(key, role)
                if self._read_owned(self.root, name) is None:
                    data = result.data
                    self._write_named(name, aime.metrics(key, role, self._protocols[role], data['count'],
                        data['quality_metrics']['correct'], data['execution_metrics']['invalid_format'],
                        data['execution_metrics']['truncated'], data['prompt_overlength']))
            self._measured[key] = sorted(set(self._measured.get(key, [])) | {role})
        return result

    def problems(self, arguments):
        rows = super().problems(arguments)
        return rows if '_indices' not in arguments else tuple(rows[i] for i in arguments['_indices'])

    def solve(self, problems, arguments):
        return self.run_runtime(arguments['_candidate'], problems, arguments)

    def result_data(self, records, ref, arguments):
        from .paper_harness import signature
        role = arguments['_role']
        indices = arguments.get('_indices')
        if self.paper_kernel is not None and role == 'validation' and indices is None:
            from .aime_release import make_measurement
            key = arguments['candidate_id']
            name = f'paired-validation-{key}.json'
            # Never return a second, inconsistent dev receipt against the first frozen vector.
            self._write_named(name, make_measurement(key, self._protocols[role], records))
        # artifact-search per-item evidence, only where the split role allows it (dev); a sealed receipt has none.
        # `feedback` is the model's own observed failure cause per item, never a label or a parsed answer.
        per_item = role in aime.DEV_ROLES
        items = {'valid': True, 'indices': indices,
                 # The pooled primary metric exists only when the items cover every benchmark of the split.
                 'scored': {row['benchmark'] for row in records} == {
                     p.benchmark for p in self.datasets[self.cohorts[role]]},
                 'scores': [int(row['correct']) for row in records] if per_item else [],
                 'trace_refs': [asdict(ref)] * len(records) if per_item else [],
                 'feedback': [{'episode_sha256': digest([row['benchmark'], row['id']]), 'cause': signature(row),
                               'status': row['status'], 'finish_reason': row['finish_reason']}
                              for row in records] if per_item else []}
        return {**items, 'split': role, 'candidate_id': arguments['candidate_id'], 'baseline': arguments['baseline'],
                 'score': sum(record['correct'] for record in records) / len(records),
                 'protocol': PROFILE, 'protocol_id': self._protocols[role], 'training_performed': False,
                 **({'trial_inputs_sha256': self._mounted_inputs_sha256} if self._mounted_inputs_sha256 is not None else {}),
                 **({'prompt_overlength': sum(row['finish_reason'] == 'prompt_budget' for row in records)}
                    if self.aime is not None and role in aime.DEV_ROLES else {})}
