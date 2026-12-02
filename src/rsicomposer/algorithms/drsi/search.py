"""Compare two solver rewrites on the full dev split before changing either prompt."""
from rsicomposer.api import reject_unknown_options
from copy import deepcopy
from dataclasses import asdict
from operator import gt, lt
import re

from rsicomposer.api import Decision, ExecutionStatus, OperationCall

from .inference_settings import baseline_settings, validate_settings
from .proposer import SEED_RULE, InferenceProposer, PromptProposer


_DEFAULTS = {'rounds': 3, 'unlock': 'adaptive', 'patience': 1, 'unlock_round': 2,
             'max_output_tokens': 32768, 'lab': 'math',
             'task_description': 'Follow the task requirements for each input.',
             'initial_instruction': 'Complete the task as instructed.'}
_ARMS = ('control', 'challenger')  # Control wins a tie between improving arms.
_HISTORY_LIMIT = 8
_MAX_ROUNDS = 20
_STATE_FIELDS = ('phase', 'pending_call_id', 'incumbent', 'mutation_rule', 'stalled_rounds',
                 'evaluations', 'rounds', 'selection')


def _text(proposal):
    return (proposal.strip() or None) if isinstance(proposal, str) else None


def _arm(rule, fields):
    return {'rule': rule, **fields, 'status': 'proposed' if fields['instruction'] else 'invalid', 'call_id': None}


def _development(record, include=()):
    if record is None:
        return None
    keys = ('score', 'accuracy', 'count', 'call_id', 'simulated', *include)
    return {key: record[key] for key in keys if key in record}


class PromptSearchController:
    mode = 'prompt_search'
    _version = 2
    _proposer = PromptProposer
    _candidate_keys = ('instruction',)
    _development_keys = ()  # v1/v2 report only the measurement here, not its instruction.

    def __init__(self, context, config):
        self.validate_config(config)
        self.config = {**_DEFAULTS, **config}
        self.lab = self.config['lab']
        self.task_description = self.config['task_description']
        self.initial_instruction = self.config['initial_instruction']
        self.metric = context.lab_catalog.primary_metric(self.lab)
        self.proposer = self._proposer(context, task_description=self.task_description, metric=self.metric,
                                       max_output_tokens=self.config['max_output_tokens'])
        self.phase = 'baseline'
        self.pending_call_id = None
        self.initial_candidate = self._seed()
        self.incumbent = self._identity(self.initial_candidate)
        self.mutation_rule = SEED_RULE
        self.stalled_rounds = 0
        # Chronological even when a checkpoint's JSON object keys are sorted.
        # At most one baseline and two new measurements per round.
        self.evaluations = []
        self.rounds = []
        self.selection = None

    @classmethod
    def validate_config(cls, config):
        if not isinstance(config, dict) or config.get('mode') != cls.mode:
            raise ValueError(f'DRSI {cls.mode.replace("_", " ")} requires mode={cls.mode}')
        reject_unknown_options(config, _DEFAULTS.keys() | {'mode'}, 'the DRSI search Controller config')
        if config.get('unlock', _DEFAULTS['unlock']) not in ('adaptive', 'fixed', 'always', 'scheduled'):
            raise ValueError('unlock must be adaptive, fixed, always or scheduled')
        for key in ('rounds', 'patience', 'unlock_round'):
            value = config.get(key, _DEFAULTS[key])
            if type(value) is not int or not 1 <= value <= _MAX_ROUNDS:
                raise ValueError(f'{key} must be an integer from 1 to {_MAX_ROUNDS}')
        lab = config.get('lab', _DEFAULTS['lab'])
        if not isinstance(lab, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', lab):
            raise ValueError('Invalid DRSI Lab alias')
        for key in ('task_description', 'initial_instruction'):
            text = config.get(key, _DEFAULTS[key])
            if not isinstance(text, str) or not text.strip() or len(text) > 2048:
                raise ValueError(f'{key} must be nonempty text of at most 2048 characters')
            text.encode('utf-8')  # Reject unpaired surrogates before sending the text to a model.
        tokens = config.get('max_output_tokens', _DEFAULTS['max_output_tokens'])
        if type(tokens) is not int or tokens < 1:
            raise ValueError('max_output_tokens must be a positive integer')

    def required_operations(self):
        return (f'{self.lab}.evaluate', f'{self.lab}.select')

    def _seed(self):
        return {'instruction': self.initial_instruction}

    def _fields(self, row):
        return {key: row[key] for key in self._candidate_keys}

    def _identity(self, row):
        return row['instruction']

    def _proposal_fields(self, proposal):
        return {'instruction': _text(proposal)}

    def _receipt_binding(self, receipt, expected):
        return {}  # The prompt-only Lab confirms the evaluation ID alone.

    def _measurement(self, identity):
        return next((row for row in self.evaluations if self._identity(row) == identity), None)

    def _unlock(self, number):
        mode = self.config['unlock']
        if mode == 'fixed':
            return False, 'fixed keeps the current rule in both arms'
        if mode == 'always':
            return True, 'always tries a rule rewrite every round'
        if mode == 'scheduled':
            start = self.config['unlock_round']
            return number >= start, f'scheduled from round {start}, current round {number}'
        patience = self.config['patience']
        return (self.stalled_rounds >= patience,
                f'adaptive patience {patience}, preceding rounds without improvement {self.stalled_rounds}')

    def _start_round(self):
        number = len(self.rounds) + 1
        unlocked, reason = self._unlock(number)
        rule, incumbent = self.mutation_rule, self.incumbent
        history = [{key: row[key] for key in (*self._candidate_keys, 'score', 'count', 'simulated')}
                   for row in self.evaluations[-_HISTORY_LIMIT:]]
        candidate = None
        if unlocked:
            candidate = _text(self.proposer.mutation_rule(rule, incumbent, deepcopy(history)))
        control = self._proposal_fields(self.proposer.solver(rule, incumbent, deepcopy(history)))
        # An invalid rewrite still leaves a second solver attempt under the current rule.
        challenger_rule = candidate or rule
        challenger = self._proposal_fields(self.proposer.solver(challenger_rule, incumbent, deepcopy(history)))
        self.rounds.append({
            'round': number, 'unlocked': unlocked, 'unlock_reason': reason,
            'stalled_rounds_before': self.stalled_rounds, 'incumbent_before': dict(self._measurement(incumbent)),
            'rule_before': rule, 'candidate_rule': candidate,
            'control': _arm(rule, control), 'challenger': _arm(challenger_rule, challenger),
            'winner': None, 'solver_improved': None, 'rule_adopted': None,
        })
        self.phase = 'control'

    def _finish_round(self):
        current = self.rounds[-1]
        winner, best = 'incumbent', current['incumbent_before']
        better = gt if self.metric.direction == 'maximize' else lt
        for name in _ARMS:
            arm = current[name]
            if 'score' in arm and better(arm['score'], best['score']):
                winner, best = name, arm
        improved = winner != 'incumbent'
        # A measured control is necessary to attribute improvement to the new rule.
        candidate = current['candidate_rule']
        adopted = (winner == 'challenger' and 'score' in current['control']
                   and candidate is not None and candidate != self.mutation_rule)
        if adopted:
            self.mutation_rule = candidate
        self.incumbent = self._identity(best)
        self.stalled_rounds = 0 if improved else self.stalled_rounds + 1
        current.update(winner=winner, solver_improved=improved, rule_adopted=adopted)
        self.phase = 'round'

    def _advance_arm(self):
        if self.phase == 'control':
            self.phase = 'challenger'
        else:
            self._finish_round()

    def _score(self, receipt):
        data = receipt.data
        count = data.get('count')
        if (data.get('split') != 'dev' or data.get('scored') is not True
                or data.get('evaluation_call_id') != receipt.call_id
                or type(count) is not int or count < 1 or type(receipt.simulated) is not bool):
            raise ValueError(f'Expected a complete scored dev receipt for {receipt.call_id}')
        if self.evaluations and count != self.evaluations[0]['count']:
            raise ValueError('DRSI development sample count changed during search')
        score = self.metric.value(data)
        result = {'score': score, 'count': count, 'call_id': receipt.call_id, 'simulated': receipt.simulated}
        if self.metric.name == 'accuracy':
            result['accuracy'] = score
        return result

    def _consume(self, window):
        call_id = self.pending_call_id
        receipt = next((row for row in window.feedbacks if row.call_id == call_id), None)
        if receipt is None or receipt.status != ExecutionStatus.COMPLETED:
            raise RuntimeError(f'DRSI {self.phase} call {call_id} did not complete')
        if self.phase == 'select':
            winning = self._measurement(self.incumbent)
            winner_id = winning['call_id']
            if receipt.data.get('evaluation_call_id') != winner_id:
                raise ValueError('DRSI selection receipt did not confirm the winning dev evaluation')
            self.selection = {'call_id': call_id, 'evaluation_call_id': winner_id,
                              **self._receipt_binding(receipt, winning)}
            self.phase = 'finished'
        else:
            expected = self.initial_candidate if self.phase == 'baseline' else self.rounds[-1][self.phase]
            score = self._score(receipt)
            binding = self._receipt_binding(receipt, expected)
            self.evaluations.append({**self._fields(expected), **binding, **score})
            if self.phase == 'baseline':
                self.phase = 'round'
            else:
                expected.update(score, status='evaluated')
                self._advance_arm()
        self.pending_call_id = None

    def _invoke(self, name, arguments, reason):
        call = OperationCall(f'{self.lab}.{name}', deepcopy(arguments))
        self.pending_call_id = call.call_id
        if self.phase in _ARMS:
            self.rounds[-1][self.phase].update(status='pending', call_id=call.call_id)
        return Decision.invoke(call, reason=reason)

    def decide(self, window):
        if self.pending_call_id is not None:
            if self.pending_call_id in window.pending:
                return Decision('wait', reason=f'Waiting for DRSI {self.phase} call {self.pending_call_id}')
            self._consume(window)

        # Cached and invalid proposals need no Lab call. Advance them locally until
        # there is a new measurement, a selection to confirm, or a confirmed finish.
        while True:
            if self.phase == 'baseline':
                return self._invoke('evaluate', {'split': 'dev', **self.initial_candidate},
                                    'Measure the starting DRSI solver on the full dev split')
            if self.phase == 'round':
                if len(self.rounds) < self.config['rounds']:
                    self._start_round()
                else:
                    self.phase = 'select'
            elif self.phase in _ARMS:
                arm = self.rounds[-1][self.phase]
                if arm['instruction'] is not None:
                    cached = self._measurement(self._identity(arm))
                    if cached is None:
                        return self._invoke('evaluate', {'split': 'dev', **self._fields(arm)},
                                            f'Measure round {len(self.rounds)} {self.phase} on full dev')
                    arm.update(_development(cached), status='reused')
                self._advance_arm()
            elif self.phase == 'select':
                return self._invoke('select', {'evaluation_call_id': self._measurement(self.incumbent)['call_id']},
                                    'Select the winning full development evaluation')
            elif self.phase == 'finished':
                return Decision('finish', reason='The Lab confirmed the selected DRSI solver')
            else:
                raise ValueError(f'Unknown DRSI search phase {self.phase!r}')

    def state(self):
        return deepcopy({'version': self._version, 'config': self.config, 'metric': asdict(self.metric),
                         **{key: getattr(self, key) for key in _STATE_FIELDS}})

    def restore(self, state):
        fields = {'version', 'config', *_STATE_FIELDS}
        if not isinstance(state, dict) or type(state.get('version')) is not int:
            raise ValueError('Incompatible DRSI prompt search checkpoint')
        state = deepcopy(state)
        if self._version == 2 and state['version'] == 1 and state.keys() == fields:
            self._restore_v1_scores(state)
        elif (state['version'] != self._version or state.keys() != fields | {'metric'}
                or state['config'] != self.config or state['metric'] != asdict(self.metric)):
            raise ValueError('Incompatible DRSI prompt search checkpoint')
        self._restore_state(state)

    def _restore_state(self, state):
        for key in _STATE_FIELDS:
            setattr(self, key, state[key])

    def _restore_v1_scores(self, state):
        from . import AIME_TASK_DESCRIPTION, INSTRUCTION

        # v1 hard-coded the math Lab and starting solver, and stored only accuracy.
        defaults = {'lab': 'math', 'task_description': AIME_TASK_DESCRIPTION, 'initial_instruction': INSTRUCTION}
        metric = {'name': 'accuracy', 'direction': 'maximize', 'scorer': 'math-answer-exact-match/v1'}
        config = state['config']
        if (not isinstance(config, dict) or config.keys() & defaults.keys()
                or {**config, **defaults} != self.config or asdict(self.metric) != metric):
            raise ValueError('DRSI v1 checkpoint requires its original AIME configuration and accuracy scorer')
        records = list(state['evaluations'])
        seed = records[0]['instruction'] if records else state['incumbent']
        if seed != INSTRUCTION:
            raise ValueError('Invalid starting instruction in DRSI v1 checkpoint')
        for trial in state['rounds']:
            records.extend(trial[name] for name in ('incumbent_before', *_ARMS))
        for record in records:
            if 'accuracy' in record:
                record['score'] = record['accuracy']

    def _reported_solver(self):
        return {'solver_instruction': self.incumbent}

    def report(self):
        baseline = self._measurement(self._identity(self.initial_candidate))
        current = self._measurement(self.incumbent)
        return deepcopy({'mode': self.mode, 'unlock': self.config['unlock'], 'phase': self.phase,
                         'lab': self.lab, 'metric': asdict(self.metric),
                         'baseline': _development(baseline, self._development_keys),
                         'development': _development(current, self._development_keys),
                         **self._reported_solver(), 'mutation_rule': self.mutation_rule,
                         'rounds': self.rounds, 'selection': self.selection})


class InferenceSearchController(PromptSearchController):
    """Compare full solver candidates using the same two-arm search and selection."""

    mode = 'inference_search'
    _version = 3
    _proposer = InferenceProposer
    _candidate_keys = ('instruction', 'inference_settings')
    _development_keys = _candidate_keys

    def _seed(self):
        return {'instruction': self.initial_instruction,
                'inference_settings': baseline_settings(self.config['max_output_tokens'])}

    def _identity(self, row):
        return self._fields(row)

    def _reported_solver(self):
        return {'solver_instruction': self.incumbent['instruction'],
                'inference_settings': self.incumbent['inference_settings']}

    def _proposal_fields(self, proposal):
        # The proposer returns a validated complete pair or rejects the whole response.
        return proposal if proposal is not None else dict.fromkeys(self._candidate_keys)

    def _checked_fields(self, row):
        instruction = row.get('instruction') if isinstance(row, dict) else None
        if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 2048:
            raise ValueError('Expected a valid solver instruction')
        instruction.encode('utf-8')
        settings = validate_settings(row.get('inference_settings'), max_output_tokens=self.config['max_output_tokens'])
        return {'instruction': instruction, 'inference_settings': settings}

    def _receipt_binding(self, receipt, expected):
        observed = self._checked_fields(receipt.data)
        if observed != self._identity(expected):
            raise ValueError(f'DRSI receipt {receipt.call_id} did not confirm the evaluated solver candidate')
        return observed

    def _restore_state(self, state):
        # A receipt ID in a trial or selection must keep the same settings as its cached measurement.
        try:
            evaluations = state['evaluations']
            by_id = {r['call_id']: self._checked_fields(r) for r in evaluations}
            incumbent = self._checked_fields(state['incumbent'])
            if state['incumbent'] != incumbent:
                raise ValueError('Invalid incumbent candidate')
            if evaluations:
                if (self._identity(evaluations[0]) != self.initial_candidate or incumbent not in by_id.values()
                        or len(by_id) != len(evaluations)):
                    raise ValueError('Unbound baseline or incumbent')
            elif incumbent != self.initial_candidate or state['phase'] != 'baseline':
                raise ValueError('Expected an unevaluated baseline')
            for trial in state['rounds']:
                before = trial['incumbent_before']
                if self._checked_fields(before) != by_id[before['call_id']]:
                    raise ValueError('Unbound incumbent in round')
                for name in _ARMS:
                    arm = trial[name]
                    if arm['status'] == 'invalid':
                        if self._fields(arm) != dict.fromkeys(self._candidate_keys):
                            raise ValueError('Invalid arm contains a candidate')
                        continue
                    candidate = self._checked_fields(arm)
                    if arm['status'] in ('evaluated', 'reused') and candidate != by_id[arm['call_id']]:
                        raise ValueError('Unbound arm in round')
            phase, pending = state['phase'], state['pending_call_id']
            if pending is not None and phase in _ARMS:
                arm = state['rounds'][-1][phase]
                if arm['status'] != 'pending' or arm['call_id'] != pending:
                    raise ValueError('Unbound pending arm')
            selection = state['selection']
            if (phase == 'finished') != (selection is not None) or (selection is not None and pending is not None):
                raise ValueError('Expected a confirmed final selection')
            if selection is not None and (self._checked_fields(selection) != incumbent or
                                          by_id[selection['evaluation_call_id']] != incumbent):
                raise ValueError('Unbound selection')
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            raise ValueError('Invalid DRSI inference search checkpoint candidate') from exc
        super()._restore_state(state)

