"""One registered child Controller measures one rewrite from a shared parent baseline."""
from copy import deepcopy
from dataclasses import asdict
import json
from types import SimpleNamespace

from rsicomposer.api import (ArtifactRef, Decision, DomainAgent, ExecutionStatus, InstructionRuntime, MathLab, MetricSpec,
                             OperationCall)

from .proposer import PromptProposer


# Identity of manifest-dev-2024-2025.json produced by DRSI's prepare_aime.
MANIFEST_SHA256 = 'e44484739311cf35c5547c6237845b043fe362c97bf3fb9e082cb527b8bb15ec'
METRIC = MetricSpec('accuracy', 'maximize', 'math-answer-exact-match/pooled/v1')
MAX_OUTPUT_TOKENS = 32768
_COHORT = {f'AIME{year}-{part}-{number:02}': f'aime{year}'
           for year in (2024, 2025) for part in ('I', 'II') for number in range(1, 16)}
_HISTORY_KEYS = ('instruction', 'score', 'count', 'simulated')
_TERMINAL = ('evaluated', 'invalid', 'failed')
_PENDING = {'registering': 'register', 'evaluating': 'evaluate', 'selecting': 'select'}


def _text(value, name, limit=2048):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f'{name} must be nonempty text of at most {limit} characters')
    value.encode('utf-8')


def validate_development(instruction, arguments, output, trace, *, metric, evaluation_concurrency=1,
                         actor_temperature=0.0):
    """Verify one native artifact-search evaluation receipt against its local or imported math trace."""
    if metric != METRIC:
        raise ValueError('Expected the declared pooled AIME accuracy metric')
    _text(instruction, 'evaluation instruction')
    if (not isinstance(arguments, dict) or set(arguments) != {'candidate_id', 'split', 'indices'}
            or arguments['split'] != 'dev' or arguments['indices'] is not None):
        raise ValueError('Expected a math.evaluate request of the whole dev split')
    candidate_id = arguments['candidate_id']
    _text(candidate_id, 'candidate ID', 200)
    if not isinstance(output, dict) or not isinstance(output.get('data'), dict) or not isinstance(trace, dict):
        raise ValueError('Expected a native Lab receipt and its decoded math trace')
    call_id = output.get('call_id')
    _text(call_id, 'evaluation call ID', 200)
    data = output['data']
    count = data.get('count')
    if (output.get('status') != ExecutionStatus.COMPLETED or output.get('simulated') is not False
            or data.get('valid') is not True or data.get('scored') is not True or data.get('split') != 'dev'
            or data.get('request') != arguments or type(count) is not int or count != len(_COHORT)
            or not isinstance(data.get('scores'), list) or len(data['scores']) != count):
        raise ValueError('Expected a completed real evaluation of all 60 dev problems for its own request')
    refs = output['artifacts']
    if len(refs) != 1 or data.get('evidence_refs') != list(refs):
        raise ValueError('Development receipt must reference its single evaluation trace')
    ref = ArtifactRef(**refs[0])
    if ref.kind not in ('math-evaluation', 'nested-run-evidence-artifact'):
        raise ValueError('Development receipt has an unexpected trace kind')
    if (trace.get('split') != 'dev' or trace.get('candidate') != {'instruction': instruction}
            or trace.get('request') != arguments):
        raise ValueError('Development trace disagrees with the request or instruction')
    binding = trace['binding']
    if not isinstance(binding, dict) or not isinstance(binding.get('runtime'), dict):
        raise ValueError('Development trace is missing the native math runtime binding')
    runtime = binding['runtime']
    expected = InstructionRuntime(temperature=MathLab.checked_actor_temperature(actor_temperature),
                                  evaluation_concurrency=evaluation_concurrency)
    if (binding.get('manifest_sha256') != MANIFEST_SHA256 or binding.get('split_roles') != {'dev': 'dev'}
            or binding.get('primary_metric') != {'aggregate': 'pooled-accuracy'}
            or binding.get('max_output_tokens') != MAX_OUTPUT_TOKENS
            or runtime.get('name') != expected.name or runtime.get('version') != expected.version
            or runtime.get('settings') != expected.settings
            or data.get('runtime') != {'name': runtime['name'], 'version': runtime['version']}
            or data.get('model') != binding['actor']['model_id']
            or data.get('benchmarks') != binding['benchmarks'] or set(binding['benchmarks']) != set(_COHORT.values())):
        raise ValueError('Development trace has a different math manifest, actor, runtime or metric binding')
    if DomainAgent.from_data(expected.accepts.kind, trace['candidate']).sha256 != candidate_id:
        raise ValueError('Candidate ID is not the content hash of the measured instruction')
    records = trace['records']
    if (not isinstance(records, list) or len(records) != count
            or {row['id']: row['benchmark'] for row in records} != _COHORT
            or any(type(row['correct']) is not bool for row in records)
            or data['scores'] != [int(row['correct']) for row in records]):
        raise ValueError('Development trace must grade every expected AIME problem exactly once')
    score = metric.value(data)
    quality = data['quality_metrics']
    correct = sum(row['correct'] for row in records)
    if type(quality.get('correct')) is not int or quality['correct'] != correct or score != correct / count:
        raise ValueError('Pooled accuracy disagrees with the graded development trace')
    return {'instruction': instruction, 'score': score, 'count': count, 'simulated': output['simulated'],
            'call_id': call_id, 'candidate_id': candidate_id, 'metric': asdict(metric),
            'manifest_sha256': binding['manifest_sha256'], 'trace': asdict(ref)}


def _validate_history_row(row):
    if not isinstance(row, dict) or set(row) != set(_HISTORY_KEYS):
        raise ValueError('Expected instruction, score, count and simulated in measured history')
    _text(row['instruction'], 'measured instruction')
    score, count = row['score'], row['count']
    if (row['simulated'] is not False or type(count) is not int or count != len(_COHORT)
            or type(score) not in (int, float) or not 0 <= score <= 1 or round(score * count) / count != score):
        raise ValueError('Reflection requires a real native baseline accuracy on all 60 dev problems')


class SimulatedProposalError(ValueError):
    pass


class _RealProposals:
    """Inspect the metered response before PromptProposer extracts its text."""
    def __init__(self, models):
        self.models = models

    def generate(self, request):
        response = self.models.generate(request)
        if response.simulated is not False:
            raise SimulatedProposalError('Formal reflection requires a real model proposal')
        return response


def real_proposer(context, *, task_description, metric, max_output_tokens):
    """Use the usual DRSI sampler and reject simulated backend responses for formal trials."""
    guarded = SimpleNamespace(roles=context.roles, models=_RealProposals(context.models))
    return PromptProposer(guarded, task_description=task_description, metric=metric,
                          max_output_tokens=max_output_tokens)


class ReflectionTrialController:
    def __init__(self, context, config):
        self.validate_config(config)
        self.config = deepcopy(config)
        self.metric = context.lab_catalog.primary_metric('math')
        if self.metric != METRIC:
            raise ValueError('Reflection requires pooled AIME accuracy')
        self.actor = context.roles['actor']
        self.proposer = real_proposer(context, task_description=config['task_description'],
                                      metric=self.metric, max_output_tokens=config['max_output_tokens'])
        self.artifacts = context.artifacts
        self.record = context.record
        self.status = 'ready'
        self.instruction = self.reason = self.development = self.candidate_id = None
        self.calls = {}  # Call IDs of the issued register, evaluate and select operations.
        self.evaluation_receipt = None

    @staticmethod
    def validate_config(config):
        required = {'rule', 'baseline', 'task_description', 'max_output_tokens'}
        if (not isinstance(config, dict) or set(config) - {'evaluation_concurrency', 'actor_temperature'} not in (
                required, required | {'round', 'history'})):
            raise ValueError('Reflection trial requires a rule, parent baseline, task description and token cap')
        MathLab.checked_actor_temperature(config.get('actor_temperature', 0.0))
        width = config.get('evaluation_concurrency', 1)
        if type(width) is not int or width < 1:
            raise ValueError('evaluation_concurrency must be a positive integer')
        for key in ('rule', 'task_description'):
            _text(config[key], key)
        if type(config['max_output_tokens']) is not int or config['max_output_tokens'] != MAX_OUTPUT_TOKENS:
            raise ValueError('Reflection requires a 32768-token generation cap')
        seed = config['baseline']
        if not isinstance(seed, dict) or set(seed) != {*_HISTORY_KEYS, 'call_id'}:
            raise ValueError('Reflection requires an identified native parent baseline')
        _text(seed['call_id'], 'baseline call ID', 200)
        _validate_history_row({key: seed[key] for key in _HISTORY_KEYS})
        if 'history' in config:
            if (type(config['round']) is not int or config['round'] < 1 or not isinstance(config['history'], list)
                    or not 1 <= len(config['history']) <= 8):
                raise ValueError('Expected a positive round and one to eight measured history rows')
            for row in config['history']:
                _validate_history_row(row)

    def required_operations(self):
        return ('math.register', 'math.evaluate', 'math.select')

    def required_profiles(self):
        return {'math': 'artifact-search/v1'}

    def _history(self):
        if 'history' in self.config:
            return deepcopy(self.config['history'])
        return [{key: self.config['baseline'][key] for key in _HISTORY_KEYS}]

    def _finish(self, status, reason):
        self.status, self.reason = status, reason
        self.record('reflection_trial', self.report())
        return Decision('finish', reason=reason)

    def _invoke(self, status, name, arguments, reason):
        call = OperationCall(f'math.{name}', arguments)
        self.calls[name], self.status = call.call_id, status
        return Decision.invoke(call, reason=reason)

    def _prove(self, output, instruction, candidate_id, call_id):
        if output['call_id'] != call_id or len(output['artifacts']) != 1:
            raise ValueError('Development evaluation does not match the submitted call')
        ref = ArtifactRef(**output['artifacts'][0])
        if ref.kind != 'math-evaluation':
            raise ValueError('Expected a native development math trace')
        trace = json.loads(self.artifacts.read(ref))
        if trace['binding']['actor'] != asdict(self.actor):
            raise ValueError('Development trace belongs to a different actor')
        arguments = {'candidate_id': candidate_id, 'split': 'dev', 'indices': None}
        return validate_development(instruction, arguments, output, trace, metric=self.metric,
                                    evaluation_concurrency=self.config.get('evaluation_concurrency', 1),
                                    actor_temperature=self.config.get('actor_temperature', 0.0))

    def decide(self, window):
        if self.status in _TERMINAL:
            return Decision('finish', reason=self.reason)
        if self.status == 'ready':
            try:
                self.instruction = self.proposer.solver(self.config['rule'], self.config['baseline']['instruction'],
                                                        self._history())
            except SimulatedProposalError as error:
                return self._finish('failed', str(error))
            if self.instruction is None:
                return self._finish('invalid', 'The solver proposal did not contain a valid instruction')
            return self._invoke('registering', 'register', {'candidate': {'instruction': self.instruction}},
                                'Register the proposed instruction')

        call_id = self.calls[_PENDING[self.status]]
        if call_id in window.pending:
            return Decision('wait', reason=f'Waiting for reflection trial call {call_id}')
        receipt = next((item for item in window.feedbacks if item.call_id == call_id), None)
        if receipt is None:
            return self._finish('failed', f'Missing reflection trial receipt for {call_id}')
        if receipt.status != ExecutionStatus.COMPLETED or receipt.simulated is not False:
            return self._finish('failed', f'Unusable reflection trial receipt {call_id}: {receipt.status}, '
                                f'simulated={receipt.simulated}, error={receipt.error}')
        if self.status == 'registering':
            key = receipt.data.get('candidate_id')
            if not isinstance(key, str) or not key.strip():
                return self._finish('failed', f'Registration {call_id} returned no candidate ID')
            self.candidate_id = key
            return self._invoke('evaluating', 'evaluate', {'candidate_id': key, 'split': 'dev', 'indices': None},
                                'Measure the proposed instruction on the full development split')
        if self.status == 'evaluating':
            output = receipt.payload()
            try:
                self.development = self._prove(output, self.instruction, self.candidate_id, call_id)
            except (ValueError, TypeError, KeyError, IndexError, OSError) as error:
                return self._finish('failed', f'Invalid development evidence for {call_id}: {error}')
            self.evaluation_receipt = output
            return self._invoke('selecting', 'select', {'candidate_id': self.candidate_id},
                                'Select the single measured solver by its candidate ID')
        if receipt.data.get('candidate_id') != self.candidate_id:
            return self._finish('failed', 'Selection did not confirm the measured solver')
        return self._finish('evaluated', 'The Lab confirmed the full development evaluation and solver selection')

    def report(self):
        selection = ({'call_id': self.calls['select'], 'candidate_id': self.candidate_id}
                     if self.status == 'evaluated' else None)
        return deepcopy({'status': self.status, 'reason': self.reason, 'metric': asdict(self.metric),
                         'rule': self.config['rule'], 'baseline': self.config['baseline'],
                         'solver_history': [] if self.status == 'ready' else self._history(),
                         'instruction': self.instruction, 'candidate_id': self.candidate_id,
                         'evaluation_call_id': self.calls.get('evaluate'),
                         'development': self.development, 'selection': selection})

    def state(self):
        return deepcopy({'schema': 2, 'config': self.config, 'metric': asdict(self.metric), 'status': self.status,
                         'instruction': self.instruction, 'candidate_id': self.candidate_id, 'calls': self.calls,
                         'evaluation_receipt': self.evaluation_receipt, 'reason': self.reason})

    def restore(self, state):
        if (not isinstance(state, dict) or set(state) != set(self.state()) or type(state['schema']) is not int
                or state['schema'] != 2 or state['config'] != self.config or state['metric'] != asdict(self.metric)):
            raise ValueError('Incompatible reflection trial checkpoint')
        status, reason, instruction = state['status'], state['reason'], state['instruction']
        candidate_id, calls, output = state['candidate_id'], state['calls'], state['evaluation_receipt']
        stages = {'ready': 0, 'invalid': 0, 'registering': 1, 'evaluating': 2, 'selecting': 3, 'evaluated': 3}
        if (not isinstance(calls, dict) or set(calls) != set(list(_PENDING.values())[:len(calls)])
                or len(set(calls.values())) != len(calls) or status not in (*stages, 'failed')
                or stages.get(status, len(calls)) != len(calls)
                or (status in _TERMINAL) != (reason is not None)
                or (reason is not None and (not isinstance(reason, str) or not reason.strip()))
                or (instruction is None) != (not calls) or (candidate_id is None) != (len(calls) < 2)
                or (output is None) != (len(calls) < 3)):
            raise ValueError('Inconsistent reflection trial checkpoint')
        if calls:
            _text(instruction, 'saved instruction')
            for call_id in calls.values():
                _text(call_id, 'saved call ID', 200)
        development = (self._prove(output, instruction, candidate_id, calls['evaluate'])
                       if output is not None else None)
        self.status, self.reason, self.instruction = status, reason, instruction
        self.candidate_id, self.calls = candidate_id, dict(calls)
        self.evaluation_receipt, self.development = deepcopy(output), development


def build_trial(context, config):
    """The same immutable version measures in its child and consumes proof on adoption."""
    if context.parent_run_id is None:
        from .reflection_parent import AdoptedReflectionPolicy
        return AdoptedReflectionPolicy(context, config)
    return ReflectionTrialController(context, config)
