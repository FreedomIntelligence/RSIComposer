"""Continuous matched native Self-Reflection trials from one measured AIME seed."""
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path

from rsicomposer.api import (
    ArtifactRef, ControllerVersion, Decision, EvidenceScope, ExecutionStatus, JobRef,
    OperationCall, load_controller_version, report_version, report_version_evaluation,
    report_version_selection,
)

from . import AIME_TASK_DESCRIPTION, INSTRUCTION
from .proposer import SEED_RULE
from .reflection_trial import METRIC, real_proposer, validate_development
from .lab import DRSIMathLab


TRIAL = 'drsi_reflection_trial'
LAB = 'drsi_reflection_math'
OBJECTIVE = 'Use one solver proposal to improve pooled accuracy on the full AIME 2024 and 2025 dev split.'
SEED_SCOPE = {'sources': ['lab'], 'kinds': ['receipt'], 'components': ['math']}
HISTORY_FIELDS = ('instruction', 'score', 'count', 'simulated')
ROUND_SCOPE = {'sources': ['controller'], 'kinds': ['reflection_round']}
DEFAULTS = {'rounds': 1, 'initial_instruction': INSTRUCTION, 'task_description': AIME_TASK_DESCRIPTION,
            'max_output_tokens': 32768}


def validate_parent_config(config):
    if (not isinstance(config, dict) or not {'trial_lab', 'trial_budget'} <= config.keys()
            or config.keys() - DEFAULTS.keys() - {'trial_lab', 'trial_budget'}):
        raise ValueError('Reflection parent requires trial_lab and trial_budget')
    rounds = config.get('rounds', 1)
    if type(rounds) is not int or rounds < 1:
        raise ValueError('rounds must be a positive integer')
    lab = config['trial_lab']
    DRSIMathLab.validate_config(lab)
    if lab['split_roles'] != {'dev': 'dev'} or lab.get('primary_metric') != {'aggregate': 'pooled-accuracy'}:
        raise ValueError('Reflection trials use pooled accuracy on the entire dev split')
    limits = config['trial_budget']
    if (not isinstance(limits, dict) or not {'seconds', 'model_calls'} <= limits.keys()
            or limits.keys() - {'seconds', 'model_calls', 'gpu_seconds'}
            or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in limits.values())
            or type(limits['model_calls']) is not int):
        raise ValueError('Each isolated trial needs bounded wall time and model calls')
    for key in ('initial_instruction', 'task_description'):
        text = config.get(key, DEFAULTS[key])
        if not isinstance(text, str) or not text.strip() or len(text) > 2048:
            raise ValueError(f'{key} must contain 1 to 2048 characters')
        text.encode('utf-8')
    tokens = config.get('max_output_tokens', DEFAULTS['max_output_tokens'])
    if type(tokens) is not int or tokens < 1:
        raise ValueError('max_output_tokens must be a positive integer')


def _one(rows, description):
    rows = tuple(rows)
    if len(rows) != 1:
        raise ValueError(f'Expected one {description}, found {len(rows)}')
    return rows[0]


def _document(store, raw_ref, kind):
    ref = ArtifactRef(**raw_ref)
    if ref.kind != kind or not ref.digest:
        raise ValueError(f'Expected digest-pinned {kind} evidence')
    return json.loads(store.read(ref))


def _version(config):
    selection = {'name': TRIAL, 'config': config}
    raw = json.dumps(selection, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return ControllerVersion('drsi-trial-' + sha256(raw.encode()).hexdigest(), selection)


def _native_receipt(event, name, version=None):
    request, output = event['request'], event['output']
    identity = event['identity']
    if (event['source'] != ('operation' if name.startswith('host.') else 'lab') or event['kind'] != 'receipt'
            or request['name'] != name or not request['call_id'] or request['call_id'] != output['call_id']
            or identity.get('call_id') != request['call_id']
            or not identity.get('issuing_controller_version')
            or (version is not None and identity['issuing_controller_version'] != version)
            or output['status'] != 'completed' or output['simulated'] is not False):
        raise ValueError(f'Unmatched or unsuccessful native {name} receipt')
    return request, output


def _terminal(arm, receipt, requested):
    """The Host settles start before delivering it. Explicit poll and result must agree."""
    data = receipt.data
    start = arm['calls']['start']
    run_id = sha256(start.encode()).hexdigest()[:32]  # Native NestedRun.start identity.
    if (data.get('parent_call_id') != start or data.get('child_run_id') != run_id
            or data.get('candidate_ref') != arm['candidate_ref']
            or [asdict(ref) for ref in receipt.artifacts] != [arm['candidate_ref'], data.get('evidence_ref')]):
        raise ValueError('Child job, originating start call or ControllerVersion reference changed')
    terminal = data['validation']
    if (terminal.get('status') != 'finished' or terminal.get('stop_reason') != 'researcher_finished'
            or terminal.get('shutdown_complete') is not True or terminal.get('allocated_budget') != requested):
        raise ValueError('Child missed the matched budget or a clean terminal researcher finish')
    if arm.get('terminal') is not None and data != arm['terminal']:
        raise ValueError('Native start, poll and result disagree about a terminal job')
    return deepcopy(data)


def _trial_proof(store, arm, baseline, history, metric):
    """Recompute the child score from the imported Lab trace and bind its native register and select."""
    terminal = arm['terminal']
    calls = terminal['budget_used']['model_calls']
    if type(calls) is not int:
        raise ValueError('The settled child budget must contain its actual model calls')
    document = _document(store, terminal['evidence_ref'], 'nested-run-evidence')
    if (document['parent_call_id'] != arm['calls']['start']
            or document['child_run_id'] != terminal['child_run_id']):
        raise ValueError('Nested evidence belongs to another child or start call')
    events = document['events']
    labs = [e for e in events if e['source'] == 'lab' and e['kind'] == 'receipt' and e.get('request')]
    config = arm['config']
    version = _version(config)
    if version.version_id != arm['version_id'] or load_controller_version(store, arm['candidate_ref']) != version:
        raise ValueError('Published trial differs from its declared rule, seed, task or proposal horizon')
    report_event = _one((e for e in events if e['source'] == 'controller' and e['kind'] == 'reflection_trial'),
                        'terminal trial report')
    report = report_event['output']
    if (report_event['identity'].get('controller_version') != version.version_id or report['rule'] != config['rule']
            or report['baseline'] != config['baseline'] or report['metric'] != asdict(metric)
            or report['solver_history'] != history):
        raise ValueError('Child report conflicts with its native version, measured baseline or proposal history')
    proof = {'status': report['status'], 'report_event_id': report_event['event_id'],
             'solver_history': history, 'model_calls': calls}
    if report['status'] == 'invalid':
        if (labs or calls != 1 or any(report[k] is not None for k in
                ('instruction', 'candidate_id', 'evaluation_call_id', 'development', 'selection'))):
            raise ValueError('Invalid solver must have one billed proposal and zero Lab measurements')
        return {**proof, 'reason': report['reason'], 'development': None, 'selection': None}
    if report['status'] != 'evaluated':
        raise ValueError(f"Child did not complete a valid trial: {report.get('reason')}")
    if ([e['request']['name'] for e in labs] != ['math.register', 'math.evaluate', 'math.select']
            or calls != 1 + baseline['count']):
        raise ValueError('A measured trial needs one proposer, 60 actor calls and its native register and select')
    register, registered = _native_receipt(labs[0], 'math.register', version.version_id)
    request, output = _native_receipt(labs[1], 'math.evaluate', version.version_id)
    select, selected = _native_receipt(labs[2], 'math.select', version.version_id)
    candidate_id = registered['data'].get('candidate_id')
    selection = {'call_id': select['call_id'], 'candidate_id': candidate_id}
    if (register['arguments'] != {'candidate': {'instruction': report['instruction']}}
            or select['arguments'] != {'candidate_id': candidate_id}
            or selected['data'].get('candidate_id') != candidate_id):
        raise ValueError('Child registration or selection does not name the evaluated instruction')
    ref = _one(output['artifacts'], 'imported evaluation artifact')
    envelope = _document(store, ref, 'nested-run-evidence-artifact')
    if (envelope['child_run_id'] != document['child_run_id'] or envelope['source']['kind'] != 'math-evaluation'
            or not envelope['source'].get('digest') or not envelope['source'].get('child_artifact_id')):
        raise ValueError('Imported scored trace belongs to a different child or artifact kind')
    trace = envelope['content']
    if trace['binding'] != baseline['binding']:
        raise ValueError('Trial dataset, verifier, metric, runtime or actor differs from the common seed')
    point = validate_development(report['instruction'], request['arguments'], output, trace, metric=metric,
                                 evaluation_concurrency=config.get('evaluation_concurrency', 1),
                                 actor_temperature=config.get('actor_temperature', 0.0))
    if (point['candidate_id'] != candidate_id or report['candidate_id'] != candidate_id
            or report['evaluation_call_id'] != point['call_id']
            or report['selection'] != selection or report['development'] != point):
        raise ValueError('Child report conflicts with the measured solver, input history or selected score')
    return {**proof, 'development': point, 'selection': selection, 'registration_event_id': labs[0]['event_id'],
            'evaluation_event_id': labs[1]['event_id'], 'selection_event_id': labs[2]['event_id'],
            'source_trace': envelope['source']}


def _winner(seed, old, new):
    """A missing arm or a tie cannot support changing the mutation rule."""
    if old is not None and new is not None and new > seed and new > old:
        return 'new'
    return 'old' if old is not None and old > seed else 'parent_seed'


def _history_row(point):
    return {key: point[key] for key in HISTORY_FIELDS}


def _after_history(row):
    # Sequential jobs define measurement time: seed, then old and new in each round.
    measured = [_history_row(arm['development']) for key in ('old', 'new')
                if (arm := row['arms'][key])['status'] == 'evaluated']
    return (row['rule_proposal']['history'] + measured)[-8:]


def _selection(state, origin):
    if origin in ('parent_seed', 'incumbent') and state['incumbent'] is not None:
        return deepcopy(state['incumbent'])
    if origin == 'parent_seed':
        point = state['baseline']
        run_id, version, select, number = state['parent_run_id'], state['seed_version'], None, 0
    else:
        arm = state['arms'][origin]
        point = arm['development']
        run_id, version = arm['terminal']['child_run_id'], arm['version_id']
        select, number = arm['selection']['call_id'], state['round']
    return {**_history_row(point), 'origin': origin, 'round': number, 'run_id': run_id, 'controller_version': version,
            'candidate_id': point['candidate_id'], 'evaluation_call_id': point['call_id'], 'selection_call_id': select,
            'trace': deepcopy(point['trace'])}


def _comparison(s):
    incumbent = s['incumbent']['score']
    old, new = ((s['arms'][key]['development'] or {}).get('score') for key in ('old', 'new'))
    distinct = s['rule_proposal']['status'] == 'distinct'
    winner = _winner(incumbent, old, new)
    if not distinct and old is None and new is not None and new > incumbent:
        winner = 'new'  # A second measured solver from the same rule can improve the solver alone.
    if winner == 'parent_seed' and s['round'] > 1:
        winner = 'incumbent'
    return {'baseline': incumbent, 'old': old, 'new': new, 'winner': winner,
            'both_measured': old is not None and new is not None,
            'new_beats_seed': new is not None and new > incumbent,
            'new_beats_old': new is not None and old is not None and new > old,
            'strict_adoption_condition_fired': distinct and winner == 'new', 'proposal_horizon': 1,
            'expected_gain_over_best_control': None if old is None or new is None else new - max(incumbent, old)}


def _trial_config(config, s, rule):
    incumbent = s['incumbent']
    trial = {'rule': rule, 'baseline': {**_history_row(incumbent), 'call_id': incumbent['evaluation_call_id']},
             'task_description': config['task_description'], 'max_output_tokens': config['max_output_tokens']}
    width = config['trial_lab'].get('evaluation_concurrency', 1)
    if width > 1:
        # The immutable child version pins the execution protocol it will measure.
        trial['evaluation_concurrency'] = width
    temperature = config['trial_lab'].get('actor_temperature', 0.0)
    if temperature != 0.0:
        trial['actor_temperature'] = float(temperature)
    if config['rounds'] > 1:
        trial.update(round=s['round'], history=deepcopy(s['history']))
    return trial


class ReflectionParentPolicy:
    validate_config = staticmethod(validate_parent_config)

    def __init__(self, context, config):
        validate_parent_config(config)
        self.context = context
        self.config = {**DEFAULTS, **deepcopy(config)}
        self.metric = context.lab_catalog.primary_metric('math')
        if self.metric != METRIC or context.roles.get('actor') != context.roles.get('decision_maker'):
            raise ValueError('The parent comparison requires pooled accuracy and the same actor and proposer model')
        self.proposer = real_proposer(context, task_description=self.config['task_description'], metric=self.metric,
                                      max_output_tokens=self.config['max_output_tokens'])
        self.completed = []  # Report cache. Checkpoints/handoffs reference the native round journal by event ID.
        self.s = {'phase': 'seed', 'pending': None, 'round': 1, 'last_round_event_id': None,
                  'parent_run_id': None, 'parent_version': None, 'current_version': None, 'seed_version': None,
                  'seed_candidate_id': None, 'seed_receipt': None, 'baseline': None, 'inspect': None,
                  'rule_proposal': None, 'arms': {}, 'history': [], 'incumbent': None, 'comparison': None,
                  'selection': None, 'current_rule': SEED_RULE, 'reason': None, 'adoption': {'status': 'not_requested'}}

    def required_operations(self):
        # The Host checks this list against the Labs. Adoption is a separate Host capability.
        return ('math.register', 'math.evaluate', 'math.select', 'reflect.inspect', 'reflect.build_candidate',
                'reflect.start', 'reflect.poll', 'reflect.result')

    def required_profiles(self):
        return {'math': 'artifact-search/v1'}

    def state(self):
        return {'schema': 3, 'config': deepcopy(self.config), 'state': deepcopy(self.s)}

    def restore(self, state):
        if state['schema'] != 3 or state['config'] != self.config or set(state['state']) != set(self.s):
            raise ValueError('Incompatible reflection parent checkpoint')
        s = deepcopy(state['state'])
        completed = []
        ident = s['last_round_event_id']
        if ident is not None:
            events = {e.event_id: e for e in self.context.evidence_view(EvidenceScope(**ROUND_SCOPE)).events()}
            seen = set()
            while ident is not None:
                event = events.get(ident)
                if event is None or ident in seen or len(seen) >= self.config['rounds']:
                    raise ValueError('Missing or cyclic native reflection round checkpoint')
                seen.add(ident)
                row = deepcopy(event.output)
                if row['current_version'] != event.identity.get('controller_version') or row['parent_run_id'] != s['parent_run_id']:
                    raise ValueError('Round journal differs from its native run or active version')
                completed.append({**row, 'event_id': ident})
                ident = row['previous_round_event_id']
            completed.reverse()
        if ([row['round'] for row in completed] != list(range(1, len(completed) + 1))
                or s['round'] != len(completed) + int(s['phase'] != 'finished')
                or not 1 <= s['round'] <= self.config['rounds']):
            raise ValueError('Reflection checkpoint has an inconsistent round cursor')
        if completed and s['phase'] != 'finished':
            prior = completed[-1]
            if (s['parent_version'] != prior['current_version'] or s['incumbent'] != prior['selection']
                    or s['history'] != _after_history(prior)):
                raise ValueError('Reflection checkpoint lost the selected solver, version or measured history')
        self.s, self.completed = s, completed

    def _send(self, phase, name, args, *, arm=None):
        call = OperationCall(name, args)
        self.s.update(phase=phase, pending=call.call_id)
        if arm is not None:
            arm['calls'][phase] = call.call_id
        return Decision.invoke(call)

    def _inspect(self, receipt):
        s = self.s
        raw_ref = receipt.data['evidence_ref']
        if [asdict(ref) for ref in receipt.artifacts] != [raw_ref]:
            raise ValueError('Scoped inspection receipt lost its evidence reference')
        events = _document(self.context.artifacts, raw_ref, 'self-reflection-evidence')['events']
        if s['round'] == 1:
            event = self._inspect_seed(events)
            scope = SEED_SCOPE
        else:
            scope = {**ROUND_SCOPE, 'since': s['last_round_event_id']}
            prior = self.completed[-1]
            event = _one(events, 'previous scoped measured round')
            if (event['event_id'] != prior['event_id'] or event['source'] != 'controller'
                    or event['kind'] != 'reflection_round' or event['identity'].get('controller_version') != s['current_version']
                    or event['output'] != {k: v for k, v in prior.items() if k != 'event_id'}
                    or event['output']['selection'] != s['incumbent'] or _after_history(event['output']) != s['history']):
                raise ValueError('Scoped evidence differs from the previous native round or inherited measurements')
        s['inspect'] = {'scope': deepcopy(scope), 'call_id': receipt.call_id, 'evidence_ref': raw_ref,
                        'event_id': event['event_id']}
        before, incumbent, history = s['current_rule'], s['incumbent']['instruction'], deepcopy(s['history'])
        rule = self.proposer.mutation_rule(before, incumbent, history)
        status = 'invalid' if rule is None else 'identical' if rule == before else 'distinct'
        s['rule_proposal'] = {'rule_before': before, 'rule_after': rule, 'status': status, 'history': history,
                              'incumbent': incumbent, 'inspect_event_id': event['event_id']}
        for name, trial_rule in (('old', before), ('new', rule if status == 'distinct' else before)):
            config = _trial_config(self.config, s, trial_rule)
            s['arms'][name] = {'config': config, 'version_id': _version(config).version_id, 'calls': {}}
        return self._build('old')

    def _inspect_seed(self, events):
        s = self.s
        seed = s['seed_receipt']
        event = _one((e for e in events if (e.get('request') or {}).get('call_id') == seed['call_id']),
                     'inspected common seed receipt')
        request, output = _native_receipt(event, 'math.evaluate')
        if request['arguments'] != {'candidate_id': s['seed_candidate_id'], 'split': 'dev', 'indices': None}:
            raise ValueError(f'Common seed request has unexpected arguments: {sorted(request["arguments"])}')
        if output['artifacts'] != seed['artifacts']:
            raise ValueError('Inspected seed and delivered evaluation have different trace references')
        # The Host keeps input_refs as a tuple in the decision window. The scoped artifact is JSON.
        if output['data'] != json.loads(json.dumps(seed['data'], allow_nan=False)):
            raise ValueError('Inspected seed aggregates differ from the delivered math receipt')
        ref = _one(output['artifacts'], 'parent evaluation artifact')
        trace = _document(self.context.artifacts, ref, 'math-evaluation')
        if trace['binding']['actor'] != asdict(self.context.roles['actor']):
            raise ValueError('Common seed was evaluated by a different model')
        lab = self.config['trial_lab']
        point = validate_development(self.config['initial_instruction'], request['arguments'], output, trace,
                                     metric=self.metric, evaluation_concurrency=lab.get('evaluation_concurrency', 1),
                                     actor_temperature=lab.get('actor_temperature', 0.0))
        record = _one((r for r in self.context.evidence_view(EvidenceScope(**SEED_SCOPE)).records()
                       if r.record_id == event['event_id']), 'parent seed run record')
        version = event['identity']['issuing_controller_version']
        s.update(parent_run_id=record.run_id, parent_version=version, current_version=version, seed_version=version,
                 baseline={**point, 'binding': trace['binding']}, seed_receipt=None, history=[_history_row(point)])
        s['incumbent'] = s['selection'] = _selection(s, 'parent_seed')
        report_version(point['candidate_id'], label='Baseline', round_index=0, parent_ids=())
        report_version_evaluation(point['candidate_id'], point['call_id'])
        return event

    def _build(self, key):
        arm = self.s['arms'][key]
        version = _version(arm['config'])
        return self._send('build', 'reflect.build_candidate', {'version': {'version_id': version.version_id,
                                                                          'config': version.config}}, arm=arm)

    def _trial(self, phase, receipt, arm):
        data, store = receipt.data, self.context.artifacts
        if phase == 'build':
            ref = data['candidate_ref']
            if (data['version_id'] != arm['version_id'] or [asdict(r) for r in receipt.artifacts] != [ref]
                    or load_controller_version(store, ref) != _version(arm['config'])):
                raise ValueError('Built ControllerVersion differs from the proposed configuration')
            arm['candidate_ref'] = ref
            lab = deepcopy(self.config['trial_lab'])
            lab['manifest'] = str(Path(lab['manifest']).expanduser().resolve())
            return self._send('start', 'reflect.start', {'candidate_ref': ref, 'objective': OBJECTIVE,
                'budget': self.config['trial_budget'], 'labs': {'math': {'name': LAB, 'config': lab}}}, arm=arm)
        arm['terminal'] = _terminal(arm, receipt, self.config['trial_budget'])
        if phase == 'start':
            arm['job'] = asdict(JobRef(arm['terminal']['child_run_id'], 'nested-run'))
            return self._send('poll', 'reflect.poll', {'job': arm['job']}, arm=arm)
        if phase == 'poll':
            return self._send('result', 'reflect.result', {'job': arm['job']}, arm=arm)
        arm.update(_trial_proof(store, arm, self.s['baseline'], self.s['rule_proposal']['history'], self.metric))
        if arm['development'] is not None:
            # The child measured this solver; its call is the evaluation the nested result reports.
            point, s = arm['development'], self.s
            rule = 'revised' if arm is s['arms'].get('new') else 'current'
            report_version(point['candidate_id'], label=f"Round {s['round']} {rule} rule", round_index=s['round'],
                           parent_ids=(s['incumbent']['candidate_id'],))
            report_version_evaluation(point['candidate_id'], point['call_id'])
        return None

    def _compare(self):
        s = self.s
        comparison = s['comparison'] = _comparison(s)
        if comparison['strict_adoption_condition_fired']:
            # Keep the actual incumbent until the Host-published activation event confirms the swap.
            arm = s['arms']['new']
            decision = self._send('adopt', 'host.adopt_controller', {'version': arm['candidate_ref']})
            s['adoption'] = {'status': 'requested', 'version_id': arm['version_id'],
                             'candidate_ref': arm['candidate_ref'], 'call_id': decision.operations[0].call_id}
            self.context.record('reflection_handoff', {**deepcopy(s), 'config': deepcopy(self.config)},
                                decision_id=decision.decision_id)
            return decision
        s['selection'] = _selection(s, comparison['winner'])
        if s['selection']['origin'] == 'parent_seed' and s['selection']['selection_call_id'] is None:
            return self._send('select_seed', 'math.select', {'candidate_id': s['baseline']['candidate_id']})
        return self._commit()

    def _commit(self):
        s = self.s
        fields = ('round', 'parent_run_id', 'parent_version', 'incumbent', 'inspect', 'rule_proposal', 'arms',
                  'comparison', 'selection', 'current_rule', 'current_version', 'adoption')
        row = {**{k: deepcopy(s[k]) for k in fields}, 'previous_round_event_id': s['last_round_event_id']}
        event = self.context.record('reflection_round', row)
        report_version_selection(s['selection']['candidate_id'], step=s['round'],
                                 action='applied' if s['selection']['origin'] in ('old', 'new') else 'kept')
        if event.identity.get('controller_version') != s['current_version']:
            raise ValueError('Host attributed the round to a different active ControllerVersion')
        self.completed.append({**row, 'event_id': event.event_id})
        s['last_round_event_id'] = event.event_id
        if s['round'] == self.config['rounds']:
            s.update(phase='finished', reason=f"Completed all {s['round']} matched reflection rounds.")
            return Decision('finish', reason=s['reason'])
        s.update(round=s['round'] + 1, history=_after_history(row), incumbent=deepcopy(s['selection']),
                 parent_version=s['current_version'], inspect=None, rule_proposal=None, arms={}, comparison=None,
                 adoption={'status': 'not_requested'})
        return self._send('inspect', 'reflect.inspect', {'scope': {**ROUND_SCOPE, 'since': event.event_id}})

    def _fail(self, reason):
        s = self.s
        s.update(phase='failed', pending=None, reason=f"Round {s['round']}: {reason}")
        if self.config['rounds'] > 1:
            self.context.record('reflection_failure', {'round': s['round'], 'reason': s['reason'],
                                                       'last_round_event_id': s['last_round_event_id']})
            raise ValueError(s['reason'])
        return Decision('finish', reason=s['reason'])

    def decide(self, window):
        s, phase = self.s, self.s['phase']
        if phase == 'seed':
            return self._send('register', 'math.register', {'candidate': {'instruction': self.config['initial_instruction']}})
        if phase in ('finished', 'failed'):
            return Decision('finish', reason=s['reason'])
        if phase == 'commit':  # First decision of the confirmed successor.
            return self._commit()
        receipt = next((r for r in window.feedbacks if r.call_id == s['pending']), None)
        if receipt is None:
            if s['pending'] in window.pending:
                return Decision('wait', reason='Awaiting the issued reflection operation')
            return self._fail(f"Missing native receipt for {phase} call {s['pending']}")
        s['pending'] = None
        try:
            if receipt.status != ExecutionStatus.COMPLETED or receipt.simulated is not False:
                raise ValueError(receipt.error or 'Expected a completed real operation')
            if phase in ('build', 'start', 'poll', 'result'):
                key = 'new' if 'build' in s['arms']['new']['calls'] else 'old'
                action = self._trial(phase, receipt, s['arms'][key])
                if action is not None:
                    return action
                return self._build('new') if key == 'old' else self._compare()
            if phase == 'register':
                s['seed_candidate_id'] = receipt.data['candidate_id']
                return self._send('baseline', 'math.evaluate',
                                  {'candidate_id': s['seed_candidate_id'], 'split': 'dev', 'indices': None})
            if phase == 'baseline':
                s['seed_receipt'] = {'call_id': receipt.call_id, 'data': deepcopy(receipt.data),
                                     'artifacts': [asdict(ref) for ref in receipt.artifacts]}
                return self._send('inspect', 'reflect.inspect', {'scope': deepcopy(SEED_SCOPE)})
            if phase == 'inspect':
                return self._inspect(receipt)
            if phase == 'select_seed':
                if receipt.data.get('candidate_id') != s['baseline']['candidate_id']:
                    raise ValueError('Parent selection mismatched its measured seed')
                s['selection']['selection_call_id'] = receipt.call_id
                return self._commit()
            if phase == 'adopt':
                raise ValueError('Host activation did not transfer control to the measured challenger')
            raise ValueError(f'Unknown reflection phase {phase}')
        except (KeyError, TypeError, ValueError, OSError) as exc:
            if phase == 'adopt':
                s['adoption']['status'] = 'failed'
            return self._fail(f'{phase} call {receipt.call_id}: {exc}')

    def report(self):
        s = self.s
        result = {k: deepcopy(v) for k, v in s.items() if k not in ('seed_receipt', 'pending')}
        result.update(mode='native_reflection', metric=asdict(self.metric), task_description=self.config['task_description'],
                      rounds=deepcopy(self.completed), rounds_completed=len(self.completed), total_rounds=self.config['rounds'],
                      requested_child_budget=deepcopy(self.config['trial_budget']), original_rule=SEED_RULE,
                      current_solver=s['selection']['instruction'] if s['selection'] else self.config['initial_instruction'])
        return result


class AdoptedReflectionPolicy:
    """Top-level continuation of the *same* artifact just evaluated by the nested worker."""
    required_operations = ReflectionParentPolicy.required_operations
    required_profiles = ReflectionParentPolicy.required_profiles

    def __init__(self, context, config):
        self.context = context
        self.version = _version(config)
        self.parent = None

    def _acknowledge(self):
        version = self.version
        scope = EvidenceScope(sources=['controller'], kinds=['reflection_handoff', 'controller_adopted'])
        events = self.context.evidence_view(scope).events()
        handoff = _one((e for e in events if e.kind == 'reflection_handoff'
                        and e.output['adoption'].get('version_id') == version.version_id), 'matching parent handoff')
        saved = deepcopy(handoff.output)
        parent = ReflectionParentPolicy(self.context, saved.pop('config'))
        parent.restore({'schema': 3, 'config': parent.config, 'state': saved})
        s, store = parent.s, self.context.artifacts
        old, new = (s['arms'][key] for key in ('old', 'new'))
        proposal, adoption = s['rule_proposal'], s['adoption']
        before = s['current_rule']
        inherited_rule = parent.completed[-1]['current_rule'] if parent.completed else SEED_RULE
        if (s['phase'] != 'adopt' or s['pending'] != adoption['call_id'] or adoption['status'] != 'requested'
                or handoff.identity.get('controller_version') != s['parent_version'] or s['current_version'] != s['parent_version']
                or before != inherited_rule or proposal['rule_before'] != before or proposal['rule_after'] in (None, before)
                or proposal['status'] != 'distinct' or proposal['history'] != s['history']
                or proposal['incumbent'] != s['incumbent']['instruction'] or s['selection'] != s['incumbent']
                or old['config'] != _trial_config(parent.config, s, before)
                or new['config'] != _trial_config(parent.config, s, proposal['rule_after'])
                or version.config['config'] != new['config'] or adoption['candidate_ref'] != new['candidate_ref']
                or load_controller_version(store, new['candidate_ref']) != version):
            raise ValueError('Challenger handoff differs from the issuing version or matched trial configurations')
        if not parent.completed and (s['current_version'] != s['seed_version'] or s['history'] != [_history_row(s['baseline'])]
                or s['incumbent'] != _selection({**s, 'incumbent': None}, 'parent_seed')):
            raise ValueError('First handoff did not start at the common measured seed')

        # Verify both measurements again from their parent Lab result receipts and imported child evidence.
        scope = EvidenceScope(sources=['lab'], kinds=['receipt'], components=['reflect'], since=s['inspect']['event_id'])
        results = self.context.evidence_view(scope).events()
        for arm in (old, new):
            event = _one((e for e in results if (e.request or {}).get('call_id') == arm['calls']['result']),
                         'matched reflect.result receipt')
            request, output = _native_receipt(asdict(event), 'reflect.result', s['parent_version'])
            terminal = arm['terminal']
            if (request['arguments'] != {'job': arm['job']} or output['data'] != terminal
                    or list(output['artifacts']) != [arm['candidate_ref'], terminal['evidence_ref']]
                    or terminal['candidate_ref'] != arm['candidate_ref']
                    or terminal['validation']['allocated_budget'] != parent.config['trial_budget']):
                raise ValueError('Handoff does not name the native result of the matched child')
            proof = _trial_proof(store, arm, s['baseline'], s['history'], parent.metric)
            if any(arm.get(key) != value for key, value in proof.items()):
                raise ValueError('Handoff differs from the measured child and its selection')
        if s['comparison'] != _comparison(s) or not s['comparison']['strict_adoption_condition_fired']:
            raise ValueError('Measured challenger did not strictly beat both incumbent and control')

        scope = EvidenceScope(sources=['operation'], kinds=['receipt'], components=['host'], since=handoff.event_id)
        request_event = _one((e for e in self.context.evidence_view(scope).events()
                              if (e.request or {}).get('call_id') == adoption['call_id']), 'Host adoption receipt')
        request, output = _native_receipt(asdict(request_event), 'host.adopt_controller', s['parent_version'])
        if (request['arguments'] != {'version': new['candidate_ref']} or output['data'] != {
                'status': 'pending', 'controller_version': version.version_id}
                or list(output['artifacts']) != [new['candidate_ref']] or request_event.decision_id != handoff.decision_id):
            raise ValueError('Host adoption receipt differs from the parent handoff')
        ack = _one((e for e in events if e.kind == 'controller_adopted'
                    and e.output.get('controller_version') == version.version_id), 'Host activation event')
        if ack.identity.get('controller_version') != version.version_id or not ack.output.get('adoption_id'):
            raise ValueError('Host did not confirm the selected ControllerVersion')
        s.update(phase='commit', pending=None, current_rule=new['config']['rule'], current_version=version.version_id,
                 selection=_selection(s, 'new'))
        adoption.update(status='adopted', adoption_id=ack.output['adoption_id'], event_id=ack.event_id,
                        request_event_id=request_event.event_id, handoff_event_id=handoff.event_id)
        return parent

    def decide(self, window):
        if self.parent is None:
            self.parent = self._acknowledge()
        return self.parent.decide(window)

    def report(self):
        return self.parent.report() if self.parent is not None else {
            'phase': 'awaiting_host_activation', 'version_id': self.version.version_id}

    def state(self):
        return {'version_id': self.version.version_id, 'finished': self.parent is not None and self.parent.s['phase'] == 'finished',
                'parent': self.parent.state() if self.parent is not None else None}

    def restore(self, state):
        if (set(state) != {'version_id', 'finished', 'parent'} or state['version_id'] != self.version.version_id
                or type(state['finished']) is not bool or (state['parent'] is None and state['finished'])):
            raise ValueError('Incompatible adopted reflection checkpoint')
        parent = None
        if state['parent'] is not None:
            parent = self._acknowledge()
            confirmed_round = parent.s['round']
            parent.restore(state['parent'])
            if (parent.s['current_version'] != self.version.version_id or parent.s['round'] < confirmed_round
                    or state['finished'] != (parent.s['phase'] == 'finished')):
                raise ValueError('Adopted checkpoint differs from the confirmed Host activation')
        self.parent = parent
