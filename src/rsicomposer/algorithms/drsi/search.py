"""Compare two solver rewrites on a full development split before changing either prompt.

The Controller drives any artifact-search/v1 Lab: it registers each new candidate,
evaluates it on the whole split, and selects the winner by its candidate ID.

A candidate's score is the mean over its evaluations. By default each candidate is
evaluated once, with one answer per item, and replaces the incumbent on any strict
gain. Three options make the comparison hold up when one evaluation is noisy: trials
asks the Lab for that many answers per item in every evaluation, remeasure_incumbent
evaluates the incumbent again at the start of each round so a lucky score does not
stay as the bar, and min_gain is how far a candidate must exceed the incumbent.
Two more spend answers where a decision depends on them. incumbent_trials evaluates
each new incumbent once more, with that many answers per item, when it becomes the
bar. confirm_trials evaluates a candidate once more, with that many answers per item,
when its first evaluation beats the incumbent; the pooled score is then compared.
A candidate's score pools all its answers.

A rewritten rule is adopted when its one solver beats the round's other solver and the
incumbent. With rule_trial_rounds above 1 the rule instead proposes against the current
rule for that many rounds. A round counts when both rules proposed an instruction the
search had not measured before, and the rule is adopted when most rounds counted and the
median of its solvers' gains over the current rule's exceeds rule_min_gain.

By default the proposer sees each measured candidate and its score. The Controller
config names the Lab feedback fields it also reads, which the Lab must declare:
outcome_fields are requested with every evaluation and counted over its items;
evidence_fields are read before each round, with the Lab's read_feedback, for
evidence_items of the incumbent's lowest-scoring items, a different group each
round (with evidence_per_problem, at most one answer of each problem); overview_fields
are read before each round for every answer of the incumbent's latest evaluation and
reach the proposer grouped by problem. All reach the proposer as the Lab reported them.

How much of the history a proposal request carries (history_rows, history_chars), the
longest text a proposal may be (max_candidate_chars), fixed guidelines added to every
proposal request whatever the rule says (proposer_guidelines), and the agent harness
the proposer runs on (harness, a selection resolved with resolve_agent_harness; none
sends one direct model request per proposal) are options too.
"""
from rsicomposer.api import reject_unknown_options
from copy import deepcopy
from dataclasses import asdict
import json
import math
from operator import gt, lt
import re
from statistics import median

from rsicomposer.api import (Decision, ExecutionStatus, OperationCall, report_version,
                             report_version_evaluation, report_version_selection)

from .inference_settings import baseline_settings, validate_settings
from .proposer import SEED_RULE, InferenceProposer, PromptProposer


_DEFAULTS = {'rounds': 3, 'unlock': 'adaptive', 'patience': 1, 'unlock_round': 2,
             'max_output_tokens': 32768, 'lab': 'math', 'split': 'dev',
             'task_description': 'Follow the task requirements for each input.',
             'initial_instruction': 'Complete the task as instructed.',
             'outcome_fields': [], 'evidence_fields': [], 'evidence_items': 4, 'evidence_chars': 1200,
             'trials': 1, 'remeasure_incumbent': False, 'min_gain': 0.0, 'max_evaluations': 0,
             'confirm_trials': 0, 'incumbent_trials': 0,
             'rule_trial_rounds': 1, 'rule_min_gain': 0.0,
             'history_rows': 8, 'history_chars': 512, 'max_candidate_chars': 2048, 'proposer_guidelines': '',
             'overview_fields': [], 'overview_chars': 600, 'evidence_per_problem': False, 'harness': None,
             'rule_feedback': True, 'rule_history': False, 'rule_guidelines': ''}
_ARMS = ('control', 'challenger')  # Control wins a tie between improving arms.
_MAX_HISTORY_ROWS = 200
_MAX_ROUNDS = 100
_MAX_EVIDENCE_ITEMS = 16
_MAX_TRIALS = 16
_STATE_FIELDS = ('phase', 'pending_call_id', 'registered_id', 'incumbent', 'mutation_rule', 'stalled_rounds',
                 'evaluations', 'rounds', 'selection', 'item_results', 'evidence', 'remeasured_round',
                 'rule_trial', 'measuring')


def _text(proposal):
    return (proposal.strip() or None) if isinstance(proposal, str) else None


def _arm(rule, fields):
    return {'rule': rule, **fields, 'status': 'proposed' if fields['instruction'] else 'invalid',
            'candidate_id': None, 'call_id': None}


def _tally(values):
    """How many items reported each value, keyed by the value as JSON text."""
    counts = {}
    for value in values:
        key = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)
        counts[key] = counts.get(key, 0) + 1
    return counts


def _development(record, include=()):
    if record is None:
        return None
    keys = ('score', 'accuracy', 'count', 'trials', 'call_id', 'candidate_id', 'simulated', 'evaluations', *include)
    return {key: record[key] for key in keys if key in record}


class PromptSearchController:
    mode = 'prompt_search'
    _version = 12
    _empty_start = True  # The instruction runtime answers a problem with no instruction.
    _proposer = PromptProposer
    _candidate_keys = ('instruction',)
    _development_keys = ()  # Prompt search reports only the measurement here, not its instruction.

    def __init__(self, context, config, *, registry=None):
        self.validate_config(config)
        self.config = {**_DEFAULTS, **config}
        self.lab, self.split = self.config['lab'], self.config['split']
        self.task_description = self.config['task_description']
        self.initial_instruction = self.config['initial_instruction']
        self.metric = context.lab_catalog.primary_metric(self.lab)
        harness = None
        if self.config['harness'] is not None:
            from rsicomposer.harnesses.agent import resolve_agent_harness
            if registry is None:  # Constructed outside a registry: built-in agent harnesses only.
                from rsicomposer.registry import Registry
                registry = Registry()
            harness = resolve_agent_harness(registry, context, self.config['harness'])
        self.proposer = self._proposer(context, task_description=self.task_description, metric=self.metric,
                                       max_output_tokens=self.config['max_output_tokens'],
                                       history_rows=self.config['history_rows'],
                                       history_chars=self.config['history_chars'],
                                       max_text=self.config['max_candidate_chars'],
                                       guidelines=self.config['proposer_guidelines'],
                                       rule_guidelines=self.config['rule_guidelines'], harness=harness)
        self.phase = 'baseline'
        self.pending_call_id = None
        self.registered_id = None  # Candidate ID of the registered, not yet evaluated, candidate.
        self.initial_candidate = self._seed()
        self.incumbent = self._identity(self.initial_candidate)
        self.mutation_rule = SEED_RULE
        self.stalled_rounds = 0
        # Chronological even when a checkpoint's JSON object keys are sorted.
        # At most one baseline and two new measurements per round.
        self.evaluations = []
        self.rounds = []
        self.selection = None
        # Per evaluation call: its per-item scores and trace, kept to choose and read evidence.
        self.item_results = {}
        # What the Lab reported for the incumbent's lowest-scoring items, read for the coming round.
        self.evidence = None
        self.remeasured_round = 0  # The last round that began by evaluating the incumbent again.
        # A rewritten rule being compared with the current one over rule_trial_rounds rounds: its text, the
        # rounds it has proposed in and how far its solver exceeded the current rule's in each round that counted.
        self.rule_trial = None
        # The pending evaluation of an already measured candidate: 'entry' for a new incumbent, 'confirm' for a
        # candidate whose first evaluation beat the incumbent, None otherwise.
        self.measuring = None

    @classmethod
    def validate_config(cls, config):
        if not isinstance(config, dict) or config.get('mode') != cls.mode:
            raise ValueError(f'DRSI {cls.mode.replace("_", " ")} requires mode={cls.mode}')
        reject_unknown_options(config, _DEFAULTS.keys() | {'mode'}, 'the DRSI search Controller config')
        if config.get('unlock', _DEFAULTS['unlock']) not in ('adaptive', 'fixed', 'always', 'scheduled'):
            raise ValueError('unlock must be adaptive, fixed, always or scheduled')
        # With no rounds the search measures the starting solver and selects it.
        for key, least in (('rounds', 0), ('patience', 1), ('unlock_round', 1), ('rule_trial_rounds', 1)):
            value = config.get(key, _DEFAULTS[key])
            if type(value) is not int or not least <= value <= _MAX_ROUNDS:
                raise ValueError(f'{key} must be an integer from {least} to {_MAX_ROUNDS}')
        lab = config.get('lab', _DEFAULTS['lab'])
        if not isinstance(lab, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', lab):
            raise ValueError('Invalid DRSI Lab alias')
        split = config.get('split', _DEFAULTS['split'])
        if not isinstance(split, str) or not split.strip():
            raise ValueError('split must name a development split of the Lab')
        for key in ('task_description', 'initial_instruction'):
            text = config.get(key, _DEFAULTS[key])
            # An empty initial_instruction starts the search from the actor with no instruction.
            may_be_empty = key == 'initial_instruction' and cls._empty_start
            if not isinstance(text, str) or len(text) > 2048 or not (text.strip() or (may_be_empty and text == '')):
                raise ValueError(f'{key} must be {"" if may_be_empty else "nonempty "}text of at most 2048 characters')
            text.encode('utf-8')  # Reject unpaired surrogates before sending the text to a model.
        tokens = config.get('max_output_tokens', _DEFAULTS['max_output_tokens'])
        if type(tokens) is not int or tokens < 1:
            raise ValueError('max_output_tokens must be a positive integer')
        for key in ('outcome_fields', 'evidence_fields', 'overview_fields'):
            fields = config.get(key, _DEFAULTS[key])
            if (not isinstance(fields, list) or any(not isinstance(name, str) or not name.strip() for name in fields)
                    or len(set(fields)) != len(fields)):
                raise ValueError(f'{key} must list distinct Lab feedback field names')
        for key, limit in (('evidence_items', _MAX_EVIDENCE_ITEMS), ('evidence_chars', 20000), ('trials', _MAX_TRIALS),
                           ('history_rows', _MAX_HISTORY_ROWS), ('history_chars', 2048), ('overview_chars', 20000)):
            value = config.get(key, _DEFAULTS[key])
            if type(value) is not int or not 1 <= value <= limit:
                raise ValueError(f'{key} must be an integer from 1 to {limit}')
        chars = config.get('max_candidate_chars', _DEFAULTS['max_candidate_chars'])
        if type(chars) is not int or not 16 <= chars <= 2048:
            raise ValueError('max_candidate_chars must be an integer from 16 to 2048')
        for key in ('proposer_guidelines', 'rule_guidelines'):
            guidelines = config.get(key, '')
            if not isinstance(guidelines, str) or len(guidelines) > 4000:
                raise ValueError(f'{key} must be text of at most 4000 characters')
            guidelines.encode('utf-8')
        for key in ('evidence_per_problem', 'rule_feedback', 'rule_history'):
            if type(config.get(key, _DEFAULTS[key])) is not bool:
                raise ValueError(f'{key} must be true or false')
        if config.get('harness') is not None:
            from rsicomposer.harnesses.agent import validate_spec
            validate_spec(config['harness'])
        limit = config.get('max_evaluations', 0)
        if type(limit) is not int or limit < 0:
            raise ValueError('max_evaluations must be a nonnegative integer; 0 sets no limit')
        for key in ('confirm_trials', 'incumbent_trials'):
            value = config.get(key, 0)
            if type(value) is not int or not 0 <= value <= _MAX_TRIALS:
                raise ValueError(f'{key} must be an integer from 0 to {_MAX_TRIALS}; 0 turns it off')
        if type(config.get('remeasure_incumbent', False)) is not bool:
            raise ValueError('remeasure_incumbent must be true or false')
        for key in ('min_gain', 'rule_min_gain'):
            gain = config.get(key, 0.0)
            if type(gain) not in (int, float) or not math.isfinite(gain) or gain < 0:
                raise ValueError(f'{key} must be a finite number of at least 0, in units of the primary metric')

    def _reads_feedback(self):
        return bool(self.config['evidence_fields'] or self.config['overview_fields'])

    def required_operations(self):
        names = ('register', 'evaluate', 'select', *(('read_feedback',) if self._reads_feedback() else ()))
        return tuple(f'{self.lab}.{name}' for name in names)

    def required_profiles(self):
        return {self.lab: 'artifact-search/v1'}

    def required_feedback(self):
        """The Lab feedback fields this Controller reads; the Host hands over no others."""
        fields = tuple(dict.fromkeys((*self.config['outcome_fields'], *self.config['evidence_fields'],
                                      *self.config['overview_fields'])))
        return {self.lab: fields} if fields else {}

    def _seed(self):
        return {'instruction': self.initial_instruction}

    def _fields(self, row):
        return {key: row[key] for key in self._candidate_keys}

    def _identity(self, row):
        return row['instruction']

    def _proposal_fields(self, proposal):
        return {'instruction': _text(proposal)}

    def _measurement(self, identity):
        """A candidate's measurement: its one evaluation, or the mean over the answers of all of them with the
        latest's identifiers; trials is then the answers per item they pool."""
        rows = [row for row in self.evaluations if self._identity(row) == identity]
        if len(rows) < 2:
            return rows[0] if rows else None
        weights = [row['count'] * row['trials'] for row in rows]
        score = sum(row['score'] * weight for row, weight in zip(rows, weights)) / sum(weights)
        return {**rows[-1], 'score': score, **({'accuracy': score} if 'accuracy' in rows[-1] else {}),
                'evaluations': len(rows), 'trials': sum(row['trials'] for row in rows)}

    def _history(self):
        """The latest measured candidates, one row each, the most recently evaluated last."""
        latest = {}
        for position, row in enumerate(self.evaluations):
            latest[json.dumps(self._identity(row), sort_keys=True)] = position
        rows = [self._measurement(self._identity(self.evaluations[position])) for position in sorted(latest.values())]
        return [{key: row[key] for key in (*self._candidate_keys, 'score', 'count', 'simulated', 'evaluations',
                                           'outcomes') if key in row} for row in rows[-self.config['history_rows']:]]

    def _rule_history(self):
        """Every rewritten rule that has been judged, in order, with what decided it."""
        rows = []
        for current in self.rounds:
            candidate, trial = current.get('candidate_rule'), current.get('rule_trial')
            if candidate is None or current.get('rule_adopted') is None:
                continue
            if trial is not None:
                if 'median_gain' not in trial:
                    continue  # A trial is judged in its last round only.
                row = {'gains': trial['gains'], 'median_gain': trial['median_gain']}
            else:
                row = {arm + '_score': current[arm].get('score') for arm in _ARMS}
            rows.append({'rule': candidate, 'compared_with': current['rule_before'], **row,
                         'adopted': current['rule_adopted']})
        return rows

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
        rule, incumbent = self.mutation_rule, self.incumbent
        history = self._history()
        # Without evidence fields the proposer is called exactly as before, on candidates and scores alone.
        evidence = {'evidence': deepcopy(self.evidence['rows'])} if self.config['evidence_fields'] else {}
        if self.config['overview_fields']:
            evidence['overview'] = deepcopy(self.evidence['overview'])
        length = self.config['rule_trial_rounds']
        if self.rule_trial is not None:
            # The rule on trial proposes the second solver again; no new rule is asked for until it is judged.
            candidate = self.rule_trial['rule']
            unlocked, reason = True, f'rule trial round {self.rule_trial["rounds"] + 1} of {length}'
        else:
            unlocked, reason = self._unlock(number)
            candidate = None
            if unlocked:
                # A rule request carries the Lab feedback only with rule_feedback, and its rule history with rule_history.
                inputs = dict(evidence) if self.config['rule_feedback'] else {}
                if self.config['rule_history']:
                    inputs['rule_history'] = self._rule_history()
                candidate = _text(self.proposer.mutation_rule(rule, incumbent, deepcopy(history), **inputs))
            if length > 1 and candidate is not None and candidate != rule:
                self.rule_trial = {'rule': candidate, 'rounds': 0, 'gains': []}
        control = self._proposal_fields(self.proposer.solver(rule, incumbent, deepcopy(history), **evidence))
        # An invalid rewrite still leaves a second solver attempt under the current rule.
        challenger_rule = candidate or rule
        challenger = self._proposal_fields(
            self.proposer.solver(challenger_rule, incumbent, deepcopy(history), **evidence))
        self.rounds.append({
            'round': number, 'unlocked': unlocked, 'unlock_reason': reason,
            'stalled_rounds_before': self.stalled_rounds, 'incumbent_before': dict(self._measurement(incumbent)),
            'rule_before': rule, 'candidate_rule': candidate,
            'control': _arm(rule, control), 'challenger': _arm(challenger_rule, challenger),
            'winner': None, 'solver_improved': None, 'rule_adopted': None,
            **({'rule_trial': {'round': self.rule_trial['rounds'] + 1, 'rounds': length}} if self.rule_trial else {}),
            # Which items of which evaluation the proposer was shown this round.
            **({'evidence': {key: deepcopy(self.evidence[key]) for key in ('call_id', 'indices')}} if evidence else {}),
        })
        self.phase = 'control'

    def _finish_round(self):
        current = self.rounds[-1]
        winner, best = 'incumbent', current['incumbent_before']
        better = gt if self.metric.direction == 'maximize' else lt
        sign = 1 if self.metric.direction == 'maximize' else -1
        for name in _ARMS:
            arm = current[name]
            # An arm must exceed the incumbent by more than min_gain, and an arm that already did by any margin.
            bar = best['score'] + (sign * self.config['min_gain'] if winner == 'incumbent' else 0)
            if 'score' in arm and better(arm['score'], bar):
                winner, best = name, arm
        improved = winner != 'incumbent'
        candidate = current['candidate_rule']
        if self.rule_trial is not None:
            adopted = self._judge_rule(current, sign)
        else:
            # A measured control is necessary to attribute improvement to the new rule.
            adopted = (winner == 'challenger' and 'score' in current['control']
                       and candidate is not None and candidate != self.mutation_rule)
        if adopted:
            self.mutation_rule = candidate
        self.incumbent = self._identity(best)
        report_version_selection(best['candidate_id'], step=current['round'], action='applied' if improved else 'kept')
        self.stalled_rounds = 0 if improved else self.stalled_rounds + 1
        current.update(winner=winner, solver_improved=improved, rule_adopted=adopted)
        self.phase = 'round'

    def _judge_rule(self, current, sign):
        """Record this round of the rule on trial; in its last round, say whether the rule is adopted.

        Each round both rules propose from the same incumbent. A round counts when both solvers are
        instructions this search had not measured before, and its gain is how far the trial rule's solver
        exceeded the current rule's. A proposal that repeats the incumbent or an earlier instruction says
        nothing about what its rule writes next, and its known score would enter round after round. The rule
        is adopted when most rounds of the trial counted and the median gain exceeds rule_min_gain; the
        median keeps one broken proposal on either side from deciding."""
        trial, record = self.rule_trial, current['rule_trial']
        trial['rounds'] += 1
        control, challenger = (current[name] for name in _ARMS)
        counted = control['status'] == challenger['status'] == 'evaluated'
        record['gain'] = sign * (challenger['score'] - control['score']) if counted else None
        if counted:
            trial['gains'].append(record['gain'])
        length = self.config['rule_trial_rounds']
        if trial['rounds'] < length:
            return False
        self.rule_trial = None
        record['gains'] = list(trial['gains'])
        record['median_gain'] = median(trial['gains']) if trial['gains'] else None
        return 2 * len(trial['gains']) > length and record['median_gain'] > self.config['rule_min_gain']

    def _advance_arm(self):
        if self.phase == 'control':
            self.phase = 'challenger'
        else:
            self._finish_round()

    def _score(self, receipt, trials=None):
        data = receipt.data
        scores = data.get('scores')
        if (data.get('valid') is not True or data.get('scored') is not True or not isinstance(scores, list)
                or not scores or type(receipt.simulated) is not bool):
            raise ValueError(f'Expected a valid scored development receipt for {receipt.call_id}')
        count = len(scores)
        if self.evaluations and count != self.evaluations[0]['count']:
            raise ValueError('DRSI development sample count changed during search')
        score = self.metric.value(data)
        result = {'score': score, 'count': count, 'call_id': receipt.call_id, 'candidate_id': self.registered_id,
                  'simulated': receipt.simulated}
        if self.metric.name == 'accuracy':
            result['accuracy'] = score
        trials = trials or self.config['trials']
        result['trials'] = trials
        if data.get('trials', 1) != trials:
            raise ValueError(f'Expected {trials} answers per item in {receipt.call_id}')
        # One score per answer: the Lab lists them apart from the per-item scores when it repeats items.
        attempts = data.get('attempt_scores', scores)
        if not isinstance(attempts, list) or len(attempts) != count * trials:
            raise ValueError(f'Expected one score per answer in {receipt.call_id}')
        if fields := self.config['outcome_fields']:
            rows = data.get('feedback')
            if not isinstance(rows, list) or len(rows) != len(attempts):
                raise ValueError(f'Expected one feedback row per answer in {receipt.call_id}')
            result['outcomes'] = {name: _tally(row[name] for row in rows) for name in fields}
        if self._reads_feedback():
            traces = data.get('trace_refs')
            if not isinstance(traces, list) or len(traces) != count or any(ref != traces[0] for ref in traces):
                raise ValueError('DRSI evidence needs one stored trace for the whole evaluation')
            self.item_results[receipt.call_id] = {'scores': list(attempts), 'trace': traces[0], 'trials': trials}
        return result

    def _evidence_items(self, number):
        """Offsets of the incumbent's lowest-scoring answers to read for round `number`, a new group each round.

        Answers below its latest evaluation's best answer score are the pool; when all scored the same, all are.
        """
        results = self.item_results[self._measurement(self.incumbent)['call_id']]
        scores = results['scores']
        best = max(scores)
        pool = sorted((index for index, score in enumerate(scores) if score < best),
                      key=lambda index: (scores[index], index)) or list(range(len(scores)))
        if self.config['evidence_per_problem']:
            # A problem's attempts are adjacent offsets; keep each problem's lowest-scoring one.
            trials, seen = results['trials'], set()
            pool = [index for index in pool if not (index // trials in seen or seen.add(index // trials))]
        size = min(self.config['evidence_items'], len(pool))
        start = (number - 1) * size
        return [pool[(start + step) % len(pool)] for step in range(size)]

    def _read_evidence(self, number):
        """Start the round's feedback reads: the low-scoring items, then the overview of every answer."""
        measured = self._measurement(self.incumbent)
        indices = self._evidence_items(number) if self.config['evidence_fields'] else []
        self.evidence = {'round': number, 'call_id': measured['call_id'], 'indices': indices, 'rows': [],
                         'overview': None}
        if not self.config['evidence_fields']:
            return self._read_overview()
        self.phase = 'evidence'
        return self._invoke('read_feedback', {
            'split': self.split, 'evaluation': self.item_results[measured['call_id']]['trace'], 'indices': indices,
            'feedback': list(self.config['evidence_fields']), 'max_chars': self.config['evidence_chars']},
            f'Read what the Lab reported for {len(indices)} low-scoring items of the incumbent')

    def _read_overview(self):
        call_id = self.evidence['call_id']
        results = self.item_results[call_id]
        self.phase = 'overview'
        return self._invoke('read_feedback', {
            'split': self.split, 'evaluation': results['trace'], 'indices': list(range(len(results['scores']))),
            'feedback': list(self.config['overview_fields']), 'max_chars': self.config['overview_chars']},
            f'Read what the Lab reported for every answer of the incumbent\'s latest evaluation')

    def _overview(self, rows, scores, trials):
        """Every problem's attempts: fields shared by all of them once, then each attempt's score and the rest."""
        problems = []
        for start in range(0, len(rows), trials):
            group = [{'score': score, **row} for score, row in zip(scores[start:start + trials], rows[start:start + trials])]
            shared = {name: group[0][name] for name in self.config['overview_fields']
                      if all(attempt[name] == group[0][name] for attempt in group)}
            problems.append({**shared, 'attempts': [{key: value for key, value in attempt.items() if key not in shared}
                                                    for attempt in group]})
        return problems

    def _consume(self, window):
        call_id = self.pending_call_id
        receipt = next((row for row in window.feedbacks if row.call_id == call_id), None)
        if receipt is None or receipt.status != ExecutionStatus.COMPLETED:
            raise RuntimeError(f'DRSI {self.phase} call {call_id} did not complete')
        if self.phase == 'select':
            winning = self._measurement(self.incumbent)
            if receipt.data.get('candidate_id') != winning['candidate_id']:
                raise ValueError('DRSI selection receipt did not confirm the winning candidate')
            self.selection = {'call_id': call_id, 'candidate_id': winning['candidate_id'],
                              'evaluation_call_id': winning['call_id'], **self._selected_fields(winning)}
            report_version_selection(winning['candidate_id'], step=len(self.rounds), event_id=call_id)
            self.phase = 'finished'
        elif self.phase == 'incumbent':
            # Another evaluation of the incumbent: its measurement becomes the mean over all of them.
            self._record_again(self._measurement(self.incumbent), receipt)
            self.remeasured_round = len(self.rounds) + 1
            self.phase = 'round'
        elif self.measuring == 'entry':
            # The new incumbent's larger evaluation; it also stands for this round's remeasurement.
            self._record_again(self._measurement(self.incumbent), receipt)
            self.remeasured_round = len(self.rounds) + 1
        elif self.measuring == 'confirm':
            arm = self.rounds[-1][self.phase]
            self._record_again(arm, receipt)
            arm.update(_development(self._measurement(self._identity(arm))), confirmed=True)
        elif self.phase == 'evidence':
            rows, indices = receipt.data.get('feedback'), self.evidence['indices']
            if not isinstance(rows, list) or len(rows) != len(indices):
                raise ValueError(f'Expected one feedback row per requested item in {call_id}')
            scores = self.item_results[self.evidence['call_id']]['scores']
            self.evidence['rows'] = [{'score': scores[index], **row} for index, row in zip(indices, rows)]
            self.phase = 'round'
        elif self.phase == 'overview':
            results = self.item_results[self.evidence['call_id']]
            rows, scores = receipt.data.get('feedback'), results['scores']
            if not isinstance(rows, list) or len(rows) != len(scores) or len(rows) % results['trials']:
                raise ValueError(f'Expected one feedback row per answer in {call_id}')
            self.evidence['overview'] = self._overview(rows, scores, results['trials'])
            self.phase = 'round'
        elif self.registered_id is None:
            key = receipt.data.get('candidate_id')
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f'DRSI registration {call_id} returned no candidate ID')
            self.registered_id = key
            if self.phase in _ARMS:
                current = self.rounds[-1]
                current[self.phase]['candidate_id'] = key
                report_version(key, label=f"Round {current['round']} {self.phase}", round_index=current['round'],
                               parent_ids=(current['incumbent_before']['candidate_id'],))
            else:
                report_version(key, label='Baseline', round_index=0, parent_ids=())
        else:
            expected = self.initial_candidate if self.phase == 'baseline' else self.rounds[-1][self.phase]
            score = self._score(receipt)
            report_version_evaluation(score['candidate_id'], receipt.call_id)
            self.evaluations.append({**self._fields(expected), **score})
            self.registered_id = None
            if self.phase == 'baseline':
                # The measured starting solver is the first incumbent (an observation, not an adoption).
                report_version_selection(score['candidate_id'], step=0, action='kept')
                self.phase = 'round'
            else:
                # Its first score; decide() confirms it or moves on.
                expected.update(score, status='evaluated', screen_score=score['score'])
        self.pending_call_id = None
        self.measuring = None

    def _record_again(self, row, receipt):
        """Add another evaluation of the measured candidate `row` with the answers per item it asked for."""
        trials = {'entry': self.config['incumbent_trials'],
                  'confirm': self.config['confirm_trials']}.get(self.measuring, self.config['trials'])
        self.registered_id = row['candidate_id']
        score = self._score(receipt, trials)
        report_version_evaluation(score['candidate_id'], receipt.call_id)
        self.evaluations.append({**self._fields(row), **score, **({'entry': True} if self.measuring == 'entry' else {})})
        self.registered_id = None

    def _selected_fields(self, record):
        return {}  # Prompt search reports the selected instruction as solver_instruction.

    def _invoke(self, name, arguments, reason):
        call = OperationCall(f'{self.lab}.{name}', deepcopy(arguments))
        self.pending_call_id = call.call_id
        if self.phase in _ARMS:
            self.rounds[-1][self.phase].update(status='pending', call_id=call.call_id)
        return Decision.invoke(call, reason=reason)

    def _measure(self, candidate, reason, **options):
        """Register a new candidate, then evaluate it on the whole development split."""
        if self.registered_id is None:
            return self._invoke('register', {'candidate': candidate}, f'Register {reason}')
        return self._invoke('evaluate', self._evaluation(self.registered_id, **options),
                            f'Measure {reason} on the full development split')

    def _evaluation(self, candidate_id, **options):
        """Arguments of one whole-split evaluation with this Controller's trials and outcome fields."""
        if self.config['trials'] > 1:
            options['trials'] = self.config['trials']
        if self.config['outcome_fields']:
            options['feedback'] = list(self.config['outcome_fields'])
        return {'candidate_id': candidate_id, 'split': self.split, 'indices': None, **options}

    def _remeasure(self):
        self.phase = 'incumbent'
        return self._invoke('evaluate', self._evaluation(self._measurement(self.incumbent)['candidate_id']),
                            'Evaluate the incumbent again before comparing new candidates with it')

    def _evaluate_again(self, candidate_id, purpose, reason):
        """Evaluate a measured candidate once more with the answers per item that purpose takes."""
        self.measuring = purpose
        trials = self.config['incumbent_trials' if purpose == 'entry' else 'confirm_trials']
        options = self._evaluation(candidate_id)
        call = OperationCall(f'{self.lab}.evaluate', {**options, 'trials': trials} if trials > 1 else
                             {key: value for key, value in options.items() if key != 'trials'})
        self.pending_call_id = call.call_id
        return Decision.invoke(call, reason=reason)

    def _entry_measured(self):
        """Whether the incumbent had its incumbent_trials evaluation; always true when that option is off."""
        return not self.config['incumbent_trials'] or any(
            row.get('entry') for row in self.evaluations if self._identity(row) == self.incumbent)

    def _needs_confirmation(self, arm):
        """Whether the arm's first evaluation beat the incumbent and its confirming evaluation is still owed."""
        if not self.config['confirm_trials'] or 'score' not in arm or arm.get('confirmed'):
            return False
        measured = self._measurement(self._identity(arm))
        if measured['trials'] >= self.config['trials'] + self.config['confirm_trials']:
            return False  # Confirmed in an earlier round.
        better = gt if self.metric.direction == 'maximize' else lt
        return better(arm['score'], self.rounds[-1]['incumbent_before']['score'])

    def decide(self, window):
        if self.pending_call_id is not None:
            if self.pending_call_id in window.pending:
                return Decision('wait', reason=f'Waiting for DRSI {self.phase} call {self.pending_call_id}')
            self._consume(window)

        # Cached and invalid proposals need no Lab call. Advance them locally until
        # there is a new measurement, a selection to confirm, or a confirmed finish.
        while True:
            if self.phase == 'baseline':
                return self._measure(self.initial_candidate, 'the starting DRSI solver', baseline=True)
            if self.phase == 'round':
                number = len(self.rounds) + 1
                if number > self.config['rounds'] or not self._affordable(number):
                    self.phase = 'select'
                elif not self._entry_measured():
                    return self._evaluate_again(self._measurement(self.incumbent)['candidate_id'], 'entry',
                                                'Evaluate the new incumbent with more answers before it is the bar')
                elif self.config['remeasure_incumbent'] and self.remeasured_round != number:
                    return self._remeasure()
                elif self._reads_feedback() and (self.evidence is None or self.evidence['round'] != number):
                    return self._read_evidence(number)
                elif self.config['overview_fields'] and self.evidence['overview'] is None:
                    return self._read_overview()
                else:
                    self._start_round()
            elif self.phase in _ARMS:
                arm = self.rounds[-1][self.phase]
                if arm['instruction'] is not None and arm['status'] in ('proposed', 'pending'):
                    cached = self._measurement(self._identity(arm))
                    if cached is None:
                        return self._measure(self._fields(arm), f'round {len(self.rounds)} {self.phase}')
                    arm.update(_development(cached), status='reused')
                if self._needs_confirmation(arm):
                    return self._evaluate_again(arm['candidate_id'], 'confirm',
                                                f'Confirm round {len(self.rounds)} {self.phase}, whose first '
                                                'evaluation beat the incumbent, with more answers')
                self._advance_arm()
            elif self.phase == 'select':
                return self._invoke('select', {'candidate_id': self._measurement(self.incumbent)['candidate_id']},
                                    'Select the winning measured candidate')
            elif self.phase == 'finished':
                return Decision('finish', reason='The Lab confirmed the selected DRSI solver')
            else:
                raise ValueError(f'Unknown DRSI search phase {self.phase!r}')

    def state(self):
        return deepcopy({'version': self._version, 'config': self.config, 'metric': asdict(self.metric),
                         **{key: getattr(self, key) for key in _STATE_FIELDS}})

    def restore(self, state):
        if (not isinstance(state, dict) or state.get('version') != self._version
                or state.keys() != {'version', 'config', 'metric', *_STATE_FIELDS}
                or state['config'] != self.config or state['metric'] != asdict(self.metric)):
            raise ValueError('Incompatible DRSI prompt search checkpoint')
        self._restore_state(deepcopy(state))

    def _restore_state(self, state):
        for key in _STATE_FIELDS:
            setattr(self, key, state[key])

    def _affordable(self, number):
        """Whether the evaluations left cover round `number` when both its candidates are new and confirmed."""
        limit = self.config['max_evaluations']
        # The entry evaluation stands for that round's remeasurement, so at most one of them comes first.
        before = not self._entry_measured() or (self.config['remeasure_incumbent'] and self.remeasured_round != number)
        arms = len(_ARMS) * (2 if self.config['confirm_trials'] else 1)
        return not limit or len(self.evaluations) + before + arms <= limit

    def _reported_solver(self):
        return {'solver_instruction': self.incumbent}

    def _reported_budget(self):
        limit = self.config['max_evaluations']
        return {'evaluation_budget': {'used': len(self.evaluations), 'limit': limit}} if limit else {}

    def report(self):
        baseline = self._measurement(self._identity(self.initial_candidate))
        current = self._measurement(self.incumbent)
        return deepcopy({'mode': self.mode, 'unlock': self.config['unlock'], 'phase': self.phase,
                         'lab': self.lab, 'metric': asdict(self.metric),
                         'baseline': _development(baseline, self._development_keys),
                         'development': _development(current, self._development_keys),
                         **self._reported_solver(), 'mutation_rule': self.mutation_rule,
                         'rounds': self.rounds, 'selection': self.selection, **self._reported_budget()})


class InferenceSearchController(PromptSearchController):
    """Compare full solver candidates using the same two-arm search and selection."""

    mode = 'inference_search'
    _version = 13
    _empty_start = False
    _proposer = InferenceProposer
    _candidate_keys = ('instruction', 'inference_settings')
    _development_keys = _candidate_keys

    @classmethod
    def validate_config(cls, config):
        super().validate_config(config)
        for key, off in (('trials', 1), ('confirm_trials', 0), ('incumbent_trials', 0)):
            if config.get(key, off) != off:
                raise ValueError(f'inference_search makes one seeded actor call per item; {key} must be {off}')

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

    def _selected_fields(self, record):
        return self._fields(record)

    def _restore_state(self, state):
        # A receipt ID in a trial or selection must keep the same settings as its cached measurement.
        try:
            evaluations = state['evaluations']
            by_id = {r['call_id']: self._checked_fields(r) for r in evaluations}
            candidate_ids = {r['call_id']: r['candidate_id'] for r in evaluations}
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
                    if arm['status'] in ('evaluated', 'reused') and (
                            candidate != by_id[arm['call_id']] or arm['candidate_id'] != candidate_ids[arm['call_id']]):
                        raise ValueError('Unbound arm in round')
            phase, pending = state['phase'], state['pending_call_id']
            if pending is not None and phase in _ARMS:
                arm = state['rounds'][-1][phase]
                if arm['status'] != 'pending' or arm['call_id'] != pending:
                    raise ValueError('Unbound pending arm')
            selection = state['selection']
            if (phase == 'finished') != (selection is not None) or (selection is not None and pending is not None):
                raise ValueError('Expected a confirmed final selection')
            if selection is not None and (
                    self._checked_fields(selection) != incumbent or by_id[selection['evaluation_call_id']] != incumbent
                    or candidate_ids[selection['evaluation_call_id']] != selection['candidate_id']):
                raise ValueError('Unbound selection')
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            raise ValueError('Invalid DRSI inference search checkpoint candidate') from exc
        super()._restore_state(state)

