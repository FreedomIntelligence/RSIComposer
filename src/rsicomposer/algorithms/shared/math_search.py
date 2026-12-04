"""MathLab over the artifact-search protocol, for methods that search for a math artifact.

The data, verifiers, scoring and evidence are MathLab's: the Lab config names a
MathLab dataset manifest with development search splits and one sealed split,
and each split selects its verifier there. MathSearchLab adds the candidate
registry (register, evaluate, select), evaluation by integer offsets into a
split, and the per-example fields artifact-search Controllers read: scores,
feedback, trace_refs and receipt_id (the digest of the stored evaluation trace).

A Lab that sets reports_feedback declares MATH_FEEDBACK, the per-item facts it can
report. A call names the fields its Controller reads in `feedback`; evaluate
answers them for every evaluated item, and read_feedback answers them for chosen
items of a stored evaluation, with long text cut to max_chars. The Host hands a
Controller only the fields its call named and its split permits.

By default a candidate is the domain agent the Lab's runtime accepts (an
instruction, or an instruction with its decoding settings): its candidate_id is
that domain agent's content hash and the runtime answers with it. A method Lab
with another candidate shape overrides _candidate_id() and solve(), and maps its
own config to MathLab's in math_config(). PromptSearchLab is the case where the
candidate is prompt text for the actor under a pinned upstream template (GEPA,
OPRO); the harness Lab runs candidate programs against a model pool.
"""
from dataclasses import asdict
import json

from rsicomposer.api import (DomainAgent, FeedbackField, LabToolError, MathLab, MetricSpec, OperationResult,
                             OperationSpec, PromptTemplateRuntime)

from .experiment import ModelCalls
from .search_registry import SearchRegistry


# Field name -> how to read it from one MathLab record.
_FEEDBACK_VALUES = {
    'item': lambda row: row['id'],
    'status': lambda row: row['status'],
    'predicted': lambda row: row['predicted'],
    'output': lambda row: row['completion'],
    'output_tokens': lambda row: row['usage'].get('output_tokens'),
    'seconds': lambda row: row['elapsed_seconds'],
    'input': lambda row: row['question'],
    'reference': lambda row: row['expected'],
}
MATH_FEEDBACK = (
    FeedbackField('item', 'Identifier of the problem, the same in every evaluation', 'inputs'),
    FeedbackField('status', 'correct, incorrect, invalid_format (no usable answer) or truncated '
                            '(the output stopped at its token limit)'),
    FeedbackField('predicted', 'The answer read from the output, or null when none could be read'),
    FeedbackField('output', "The candidate's output text, or null when the provider returned none"),
    FeedbackField('output_tokens', 'Output tokens the provider reported, or null'),
    FeedbackField('seconds', 'Wall-clock seconds the attempt took'),
    FeedbackField('input', 'The problem text', 'inputs'),
    FeedbackField('reference', 'The reference answer', 'labels'),
)


def excerpt(text, limit):
    """text within limit characters: its head and tail around a note of how much was left out."""
    if limit is None or not isinstance(text, str) or len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    return f'{text[:head]}\n[... {len(text) - limit} characters omitted ...]\n{text[len(text) - tail:]}'


class MathSearchLab(SearchRegistry, MathLab):
    # Prefix of the receipts stored for register, select and other bookkeeping operations.
    receipt_kind = 'search'
    # True: the Lab declares MATH_FEEDBACK and answers feedback requests instead of writing its own feedback text.
    reports_feedback = False

    def __init__(self, context, config):
        self._search_init()
        self.config = config
        MathLab.__init__(self, context, self.math_config(config))

    @classmethod
    def math_config(cls, config):
        """The MathLab config this Lab's config describes; split roles follow the search splits."""
        return {'manifest': config['manifest'], 'split_roles': {
            **dict.fromkeys(cls.search_splits, 'dev'), **({cls.sealed_split: 'sealed'} if cls.sealed_split else {})}}

    def state(self):
        return {'binding': self.binding(), 'search': self._search_state()}

    def restore(self, state):
        if state['binding'] != self.binding():
            raise ValueError('Math search Lab input binding changed since the checkpoint')
        self._restore_search(state['search'])

    def primary_metric(self):
        # The sealed split's verifier defines what the reported accuracy means.
        return MetricSpec('accuracy', 'maximize', self.datasets[self.sealed_split][0].verifier.name)

    def describe(self):
        if not self.reports_feedback:
            return self._search_specs()
        fields = {'type': 'array', 'items': {'type': 'string', 'enum': [field.name for field in MATH_FEEDBACK]},
                  'uniqueItems': True}
        limit = {'type': 'integer', 'minimum': 1}
        register, evaluate, select = self._search_specs()
        evaluate.input_schema['properties'].update(feedback=fields, max_chars=limit)
        return (register, evaluate, select, OperationSpec(
            'read_feedback', 'Report feedback fields for chosen items of a stored evaluation of this split.',
            {'type': 'object', 'properties': {
                'split': {'type': 'string'}, 'evaluation': {'type': 'object'},
                'indices': {'type': 'array', 'items': {'type': 'integer', 'minimum': 0}, 'minItems': 1,
                            'uniqueItems': True},
                'feedback': {**fields, 'minItems': 1}, 'max_chars': limit},
             'required': ['split', 'evaluation', 'indices', 'feedback'], 'additionalProperties': False},
            read_only=True, idempotent=True))

    def feedback_fields(self):
        return MATH_FEEDBACK if self.reports_feedback else ()

    def execute(self, call):
        request = call.arguments
        if call.name == 'read_feedback' and self.reports_feedback:
            return OperationResult('Math evaluation feedback', (), False, call_id=call.call_id,
                                   data={'request': request, **self._read_feedback(request)})
        if call.name == 'evaluate':
            if request.get('split') not in self.datasets:
                raise LabToolError('Unknown evaluation split')
            result = self.evaluate(call.call_id, {'split': request['split'], 'request': request,
                                                  'candidate': self._candidate(request)})
            self._record_baseline(request)
            return result
        if call.name == 'register':
            return self.receipt(call, self._register(request))
        if call.name == 'select':
            return self.receipt(call, self._select(request))
        raise ValueError(f'Unknown {self.receipt_kind} operation: {call.name}')

    def receipt(self, call, values):
        """Store a bookkeeping operation's request and result; its digest is the receipt_id."""
        payload = {'operation': call.name, 'request': call.arguments, 'result': values}
        ref = self.artifacts.put(json.dumps(payload, ensure_ascii=False, allow_nan=False).encode(),
                                 kind=f'{self.receipt_kind}-{call.name}')
        return OperationResult(f'{self.receipt_kind} {call.name}', (ref,), False,
            data={'request': call.arguments, 'receipt_id': ref.digest, **values}, call_id=call.call_id)

    def _candidate_id(self, candidate):
        try:
            self.runtime.accepts.check(candidate)
            return DomainAgent.from_data(self.runtime.accepts.kind, candidate).sha256
        except ValueError as error:
            raise LabToolError(f'Invalid candidate: {error}') from error

    def solve(self, problems, arguments):
        return self.run_runtime(arguments['candidate'], problems, arguments['request'])

    def offsets(self, request, size):
        """Example offsets an evaluation answers, in order; all of the split when indices is null."""
        return self._indices(request, size)

    def problems(self, arguments):
        rows = self.datasets[arguments['split']]
        return [rows[i] for i in self.offsets(arguments['request'], len(rows))]

    def feedback(self, record):
        return 'Correct answer' if record['correct'] else f"Incorrect answer; reference: {record['expected']}"

    def _feedback_rows(self, records, request):
        """One row per record with the fields the request names; long text is cut to its max_chars."""
        names, limit = request.get('feedback', []), request.get('max_chars')
        if (not isinstance(names, list) or any(name not in _FEEDBACK_VALUES for name in names)
                or len(set(names)) != len(names)):
            raise LabToolError('feedback must list distinct fields of: ' + ', '.join(_FEEDBACK_VALUES))
        if limit is not None and (type(limit) is not int or limit < 1):
            raise LabToolError('max_chars must be a positive integer')
        return [{name: excerpt(_FEEDBACK_VALUES[name](row), limit) for name in names} for row in records]

    def _read_feedback(self, request):
        if not {'split', 'evaluation', 'indices', 'feedback'} <= request.keys() <= {
                'split', 'evaluation', 'indices', 'feedback', 'max_chars'}:
            raise LabToolError('read_feedback takes split, evaluation, indices, feedback and optionally max_chars')
        if request['split'] not in self.datasets or self.roles[request['split']].after_finish_only:
            raise LabToolError('read_feedback reads an evaluation of a development split')
        records = self.trace_records(request['split'], request['evaluation'])
        rows = [records[index] for index in self._indices(request, len(records))]
        return {'indices': list(request['indices']), 'feedback': self._feedback_rows(rows, request)}

    def result_data(self, records, ref, arguments):
        request = arguments['request']
        return {'request': request, 'receipt_id': ref.digest, 'valid': True,
                'scores': [int(row['correct']) for row in records],
                'trace_refs': [asdict(ref)] * len(records),
                'feedback': (self._feedback_rows(records, request) if self.reports_feedback
                             else [self.feedback(row) for row in records])}


class PromptSearchLab(MathSearchLab):
    """Prompt domain agents answered by the actor role under a model-call budget.

    The Lab runs a PromptTemplateRuntime, so the template name, system text, temperature, top_p,
    seed, token limit and call budget that decide a score are all recorded in each benchmark's
    protocol and are the values that execute. A method supplies render(), the render function
    that reproduces its pinned upstream prompt exactly.

    Config: {"manifest": ..., "seed": 17, "max_model_calls": 256,
             "model": {"max_output_tokens": 2048, "scorer_temperature": 0.0}}
    """
    source_budgets = False  # Generation is set by this Lab, not by a benchmark.
    template_name = None    # Names the method's upstream prompt format, e.g. 'gepa-instruction/v1'.
    system = ''

    def __init__(self, context, config):
        self.calls = ModelCalls(context, config['max_model_calls'])
        super().__init__(context, config)

    def make_runtime(self, _math_config):
        # Built from this Lab's own config (MathLab only passes its derived one).
        config = self.config
        return PromptTemplateRuntime(
            template=self.template_name, system=self.system_text(config), temperature=config['model']['scorer_temperature'],
            top_p=1.0, seed=self.seed_policy(config), max_output_tokens=config['model']['max_output_tokens'],
            max_model_calls=config['max_model_calls'], render=self.render)

    def system_text(self, config):
        return self.system

    def seed_policy(self, config):
        return config['seed']

    def render(self, problem, instruction, request):
        """User prompt for one problem under one domain agent, matching the pinned upstream prompt."""
        raise NotImplementedError

    def solve(self, problems, arguments):
        return self.run_runtime(self.domain_agent(arguments), problems, arguments['request'])

    def domain_agent(self, arguments):
        """The submitted domain agent as the runtime accepts it."""
        return {'instruction': arguments['candidate']['instruction']}

    @classmethod
    def math_config(cls, config):
        return {**super().math_config(config), 'max_output_tokens': config['model']['max_output_tokens']}

    def state(self):
        return {**super().state(), 'model_calls': self.calls.count}

    def restore(self, state):
        super().restore(state)
        self.calls.count = state['model_calls']

    def ask_actor(self, problem, text, **options):
        # Every actor call spends the Lab's model-call budget.
        return super().ask_actor(problem, text, generate=self.calls.generate, **options)
