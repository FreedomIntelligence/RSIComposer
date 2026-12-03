"""Model-authored MetaRSI decisions; the Host owns scoring and activation."""
from copy import deepcopy
from dataclasses import asdict, replace
import json
from itertools import permutations
from time import monotonic

from rsicomposer.api import ArtifactRef, ExecutionStatus, GenerationRequest, ModelRef

from .controller import MetaRSIController, OPERATORS, _hash, validate_config
from .engine import POLICY_DECODE, POLICY_MAX_NEW_TOKENS, digest

NAME = 'meta_rsi_model'
# `gate_authored` reports per paper Data proposal: a draft needs at most a review, one revision and a review of
# that revision, and one more report finds every draft settled.
MAX_GATES = 4


def validate_model_config(config):
    if not isinstance(config, dict):
        raise ValueError('MetaRSI model controller requires an object')
    if type(config.get('paper_kernel', False)) is not bool:
        raise ValueError('Invalid paper kernel selection')
    validate_config({k: v for k, v in config.items() if k not in ('scheduler', 'paper_kernel', 'paired_release')})
    if config.get('paper_kernel'):
        from .aime_release import validate_release_options
        if validate_release_options(config.get('paired_release', {}))['min_gain'] < config.get('min_delta', 0.):
            raise ValueError('Fixed paired release cannot be weaker than the controller margin')
    elif 'paired_release' in config:
        raise ValueError('Only the paper kernel applies a paired release contract')
    if (not config.get('campaign') or config['campaign'].get('track', 'adaptive') != 'adaptive'
            or config.get('meta_targets') or config.get('trial') or config.get('warmup', 0) != 0
            or config.get('steps', 4) < (1 if config.get('paper_kernel') else 2)):
        raise ValueError('Model-driven MetaRSI requires an adaptive campaign with a valid proposal budget')
    _scheduler(config)


def _scheduler(config):
    from .model_policy import compile_scheduler_request, seed_scheduler
    limit = config.get('steps', 4)
    original = config.get('paper_kernel', False)
    policy = deepcopy(config.get('scheduler', seed_scheduler(config.get('order', OPERATORS),
                                                              operator_budget=limit, original=original)))
    if original:
        compile_scheduler_request(policy, max_steps=limit, original=True, incumbent_id='configuration')
    else:
        compile_scheduler_request(policy, max_steps=limit)
    if set(policy['order']) != set(OPERATORS) or not config.get('paper_kernel') and policy['operator_budget'] < 2:
        raise ValueError('Invalid model scheduler operator set or horizon')
    return policy


class ModelMetaRSIController(MetaRSIController):
    def __init__(self, context, config):
        from .model_policy import seed_operators
        validate_model_config(config)
        super().__init__(context, {k: v for k, v in config.items()
                                   if k not in ('scheduler', 'paper_kernel', 'paired_release')})
        self.paper_kernel = config.get('paper_kernel', False)
        if self.paper_kernel:
            from .aime_release import validate_release_options
            # The paired release contract this Controller applies (aime_release.compare); its Lab must declare it.
            self.release = validate_release_options(config.get('paired_release', {}))
        self.config = deepcopy(config)
        self.scheduler = _scheduler(config)
        # admitted: adapters the Host admitted and has not retired, by the Lab's model ID. released: the latest
        # release claim put to the Lab's `confirm_release` gate, and whether the Lab confirmed it (paper kernel).
        # authoring: the proposal being authored (its request, the Lab's brief, the replies so far and, for a
        # paper Harness or Model proposal, its screen and the facts gathered for it); authoring_log: one record
        # per authored model call. harness_scores and harness_origins: what the paper Harness search remembers
        # across proposals, the full-split score of each search winner and the origins of its prompt entries.
        # paired: each measured candidate's frozen validation outcome vector (paper kernel), which the release
        # rule reads and no model request does.
        self.s.update(staged=None, operator_policies=seed_operators(self.profiles), policy_log=[],
                      last_released=None, declined_route=None, rewritten=[], rewrite_operator=None,
                      program=[], program_invalidations=[], program_stop=None, vertical_directive=None,
                      capability_epoch=0, admitted={}, released=None, authoring=None, authoring_log=[],
                      harness_scores={}, harness_origins={}, paired={})

    def required_operations(self):
        return (*super().required_operations(), 'reflect.build_candidate', 'math.prepare',
                *(('math.confirm_release', 'math.gate_authored', 'math.derive')
                  if self.paper_kernel else ()))

    def required_lab_bindings(self):
        # The Math Lab must serve the exact model this Controller will call for its decisions, and (paper kernel)
        # declare the paired release contract this Controller applies.
        model = self.context.roles.get('decision_maker')
        return {'math': {'operation_mode': 'paper_kernel' if self.paper_kernel else 'model',
                         'decision_model': asdict(model) if model is not None else None,
                         **({'paired_release': self.release} if self.paper_kernel else {})}}

    def _record_candidate(self, payload):
        ident = super()._record_candidate(payload)
        model = payload.get('model')
        if 'model' not in payload or (model is not None and (not isinstance(model, str) or not model)):
            raise ValueError('Lab did not state which weights the candidate holds')
        self.s['candidate_data'][ident]['model'] = model
        return ident

    def _open_term(self, index):
        super()._open_term(index)
        self.s['term'].update(order=list(self.scheduler['order']),
                              profiles={k: v['profile'] for k, v in self.s['operator_policies'].items()},
                              policy_sha256=digest(self.scheduler))
        if self.paper_kernel:
            # H horizontal units remain intact. Each term separately funds at most H rewrites and one meta review.
            limit = self.scheduler['operator_budget']
            self.s['term']['phase_ledger'] = {axis: {'limit': cap, 'spent': 0, 'seconds': 0., 'outcomes': {}}
                for axis, cap in (('horizontal', limit), ('vertical', limit), ('meta', 1))}
        self.s.update(staged=None, rewritten=[], rewrite_operator=None, declined_route=None, program=[],
                      program_stop=None, vertical_directive=None)

    def _evidence(self, *, operator=None):
        s, term = self.s, self.s['term']
        reviewing = term['stage'] == 'cross_term'
        count = 24 if self.scheduler['evidence'] == 'ledger' else 2
        if operator is not None:
            rows = [row for row in s['attempts'][term['attempt_start']:] if row['operator'] == operator][-count:]
        else:
            rows = s['attempts'][term['attempt_start']:] if reviewing else s['attempts'][-count:]
        actions = [{**{k: row[k] for k in ('operator', 'selected', 'data_count', 'training_performed', 'profile',
                 'gain', 'search_score', 'validation_score') if k in row}, 'candidate_created': bool(row['candidate'])}
                   for row in rows]
        evidence = {'term': term['index'], 'round': s['spent'], 'steps_remaining': max(0, self._remaining()),
                    'data_count': s['candidate_data'][s['current']]['data_count'], 'attempts': actions}
        if s['current'] in s['diagnoses']:
            evidence['diagnosis'] = deepcopy(s['diagnoses'][s['current']])
        if reviewing:
            released = s['terms'][-1]
            evidence.update({k: released[k] for k in ('start_score', 'released_score', 'gain', 'operator_calls',
                             'trained_candidates', 'dev_items_scored', 'task_operation_seconds')})
        if self.paper_kernel:
            ledger = term['phase_ledger']
            evidence.update(vertical_remaining=ledger['vertical']['limit'] - ledger['vertical']['spent'],
                            vertical_calls=ledger['vertical']['spent'], vertical_seconds=ledger['vertical']['seconds'])
            for action, row in zip(actions, rows, strict=True):
                trans = row.get('transition') or {}
                screen = trans.get('candidate_screen', {}).get('candidates', [])
                action.update(round=row['round'], diagnosis=row.get('diagnosis'), typed_edges=trans.get('edges', []),
                              candidate_trials=len(screen),
                              training_trials=len(screen) if row['operator'] == 'model' else 0,
                              screening_items=sum(entry.get('count', entry.get('search_count', 0)) for entry in screen))
                if row['operator'] == 'data':
                    synthesis = trans.get('synthesis', {})
                    action.update(frontier=len(synthesis.get('admitted', ())),
                                  recovered=synthesis.get('verified_original_recoveries', 0),
                                  consolidation=len(synthesis.get('consolidation', ())),
                                  stage_disposition=row.get('stage_disposition'))
            if reviewing:
                evidence['training_trials'] = sum(action['training_trials'] for action in actions)
                evidence['screening_items'] = sum(action['screening_items'] for action in actions)
                changes = [{'round': row['round'], 'operator': p['operator'], 'diff': deepcopy(p['diff'])}
                           for row in s['policy_log'] if row['term'] == term['index'] and row['phase'] == 'model_vertical'
                           and row['outcome'].get('accepted') is True and (p := row['outcome']['proposal'])['action'] == 'rewrite_operator']
                evidence.update(vertical_rewrites=len(changes), vertical_changes=changes)
                evidence['resource_spent'] = s['spent'] - term['spent_at_start']
                release = released['term_release']
                evidence['term_release'] = release['decision']
                evidence['working_end_score'] = s['scores'][release['working_end']]
        return evidence

    def _schedule_request(self):
        from .model_policy import compile_scheduler_request
        options = {'order': tuple(permutations(OPERATORS)), 'diagnostics': None, 'evidence': ('recent', 'ledger'),
                   'operator_budget': tuple(range(1 if self.paper_kernel else 2, self.max_steps + 1)),
                   'prefer_axis': ('horizontal', 'vertical', 'balanced'),
                   'stop': ('never', 'on_solved'), 'routing': ('ordered', 'diagnostic', 'uniform')}
        if self.paper_kernel:
            options['transition_guidance'] = None
        return compile_scheduler_request(self.scheduler, max_steps=self.max_steps,
            options={k: v for k, v in options.items() if k in self.scheduler}, evidence=self._evidence(),
            **({'original': True, 'incumbent_id': self.s['last_released']} if self.paper_kernel else {}))

    def _remaining(self):
        s = self.s
        return self.scheduler['operator_budget'] - (s['spent'] - s['term']['spent_at_start'])

    @staticmethod
    def _release_claim(candidate, request):
        """What a scheduler review says about the term release; the Lab confirms it or the review is refused."""
        return {'term': request['evidence'].get('term'), 'candidate': candidate,
                'decision': request['evidence'].get('term_release'), 'incumbent': request['contract']['incumbent_id']}

    def _actor(self, phase, args):
        """The candidate whose weights author this decision, or None when the request must be refused."""
        s = self.s
        if not (self.paper_kernel and phase == 'model_meta'):
            return s['current']
        # The meta-review reads the released state, but its own parameters (psi) never change: the seed
        # authors it, and only once the Lab has confirmed this exact claim about its release.
        released = s['released']
        if (released is None or not released['confirmed']
                or released['claim'] != self._release_claim(args['candidate'], args['request'])):
            return None
        return s['initial']

    def _acting_model(self, candidate):
        """The weights `candidate` acts with, as `(model, None)`, or `(None, admission)` while it cannot act yet.

        The base answers for a candidate without an adapter. An adapter is admitted by
        the Host once, the first time it has to act: that request is the returned
        Decision, and the caller runs again after it.
        """
        s = self.s
        base, weights = self.context.roles['decision_maker'], s['candidate_data'][candidate]['model']
        if weights is not None and weights not in s['admitted']:
            return None, self._send('admit_model', 'host.admit_model', lab='math', model=weights, role='decision_maker')
        return (base if weights is None else ModelRef(**s['admitted'][weights])), None

    def _retirement(self):
        """At a term boundary, retire one admitted adapter that no later decision call can use, or None.

        From the release on, the scheduler review acts with the seed's weights (paper kernel) or the released
        candidate's, and the next term starts from the released candidate. Every later acting candidate is
        therefore the seed, the released candidate or a candidate derived from it, which shares its parent's
        weights or holds newly trained ones: only the seed's and the released candidate's adapters can act
        again. Should a retired adapter act after all, _acting_model admits it again. The last term retires
        nothing, since the run ends with it.
        """
        s = self.s
        if s['term']['index'] == self.campaign['terms']:
            return None
        acting = {s['candidate_data'][candidate]['model'] for candidate in (s['initial'], s['current'])}
        unused = sorted(s['admitted'].keys() - acting)
        return self._send('retire_model', 'host.retire_model', lab='math', model=unused[0]) if unused else None

    def _generate(self, model, messages, seed):
        """One call to the model under improvement with the fixed decode; returns the text and the seconds taken."""
        started = monotonic()
        text = self.context.models.generate(GenerationRequest(
            'decision_maker', model, '', messages=tuple(messages), max_output_tokens=POLICY_MAX_NEW_TOKENS,
            temperature=0., seed=seed, enable_thinking=False)).text
        return text, max(0., monotonic() - started)

    def _request_policy(self, window, phase, request):
        """Author one decision with the model under improvement and act on it.

        The acting weights are the working candidate's, as the Lab reported them
        (see _acting_model). A decide() repeated before its checkpoint repeats the
        model call; the decode is greedy and the log takes one record per request.
        """
        from .model_policy import PolicyRequest, run_policy
        s = self.s
        ledger = None
        if self.paper_kernel and phase in ('model_vertical', 'model_meta'):
            ledger = s['term']['phase_ledger']['vertical' if phase == 'model_vertical' else 'meta']
            if ledger['spent'] >= ledger['limit']:
                raise ValueError('MetaRSI policy phase budget exhausted')
        args = {'candidate': s['current'], 'round': s['spent'], 'request': request.wire()}
        audit = {'term': s['term']['index'], 'round': s['spent'], 'phase': phase, 'candidate': args['candidate']}
        outcome = {'accepted': False, 'reason': 'operation_failed'}
        actor = self._actor(phase, args)
        if actor is None:
            audit['error'] = 'Scheduler review requires the actual released candidate'
        else:
            model, admission = self._acting_model(actor)
            if admission is not None:
                return admission
            audit.update(actor_candidate_id=actor, model=asdict(model), decode=POLICY_DECODE,
                         request_sha256=digest(args))
            if any(row.get('request_sha256') == audit['request_sha256'] for row in s['policy_log']):
                raise ValueError('MetaRSI already recorded a decision for this exact request')
            checked = PolicyRequest.from_wire(args['request'])
            messages = checked.messages()
            if self.paper_kernel:
                from .kernel_evidence import operator_card
                messages[0]['content'] += '\nHost operator contracts: ' + json.dumps(
                    [operator_card(op).wire() for op in OPERATORS], sort_keys=True)
            response, elapsed = self._generate(model, messages, args['round'])
            outcome = run_policy(checked, response)
            if outcome.get('accepted') is True and run_policy(checked, json.dumps(outcome['proposal'])) != outcome:
                raise ValueError('MetaRSI decision did not survive strict policy revalidation')
            audit['response_sha256'] = digest(response)
            if self.paper_kernel:
                # The Controller's own decision calls enter the same cost ledger as the term's Lab calls.
                if ledger is not None:
                    ledger['seconds'] += elapsed
                s['term']['task_operations'].append({'operation': 'models.generate', 'phase': phase,
                    'elapsed_seconds': elapsed, 'subsplit': None, 'evaluated_items': 0,
                    'input_tokens_reported_samples': 0, 'output_tokens_reported_samples': 0,
                    'input_tokens': None, 'output_tokens': None})
        if ledger is not None:
            ledger['spent'] += 1
            if phase == 'model_meta':
                s['terms'][-1]['phase_ledger'] = deepcopy(s['term']['phase_ledger'])
        action = self._model_decision(phase, audit, outcome)
        return action if action is not None else self._advance_campaign(window)

    def _close_term(self):
        s = self.s
        if s['staged'] is not None:
            s['attempts'][s['staged']['attempt']]['stage_disposition'] = 'not_consumed_before_release'
        s['staged'] = None
        s['program'] = []
        s['program_stop'] = None
        if not self.paper_kernel:
            return self._send('term_release', 'math.select', candidate=s['current'])
        # The term verdict: the working end is released only if the release rule admits it against the term start
        # directly, however many eligible steps led to it; otherwise the start is deployed again.
        from .aime_release import deployed_candidate
        start, end, term = s['term']['start'], s['current'], s['term']['index']
        comparison = self._release_comparison(start, end) if start != end else None
        verdict = {'start': start, 'working_end': end, 'term': term, 'comparison': comparison,
                   'decision': 'released' if comparison is not None and comparison['eligible'] else 'retained'}
        return self._send('term_release', 'math.select', candidate=deployed_candidate(verdict), term_start=start,
                          term=term, verdict=verdict)

    def _record_outcomes(self, receipt, ident):
        """Keep a measured candidate's frozen validation outcome vector (paper kernel): the record the Lab froze,
        bound to the candidate and the receipt's protocol, with the receipt's accuracy."""
        paired = receipt.data.get('paired_outcomes')
        items = paired.get('items') if isinstance(paired, dict) else None
        if (not isinstance(items, dict) or not items or paired.get('candidate') != ident
                or paired.get('protocol_id') != receipt.data['protocol_id']
                or sum(items.values()) / len(items) != receipt.data['score']):
            raise ValueError('Validation receipt does not carry the outcome vector of its measured candidate')
        if self.s['paired'].setdefault(ident, deepcopy(paired)) != paired:
            raise ValueError('A frozen validation outcome vector changed')

    def _release_comparison(self, incumbent, candidate):
        """The fixed paired release rule (aime_release.compare) on two frozen validation outcome vectors.

        The reconciliation basis is the Lab's own fact: the candidate's proposal exported a reconciliation of exactly
        this incumbent (`transition.reconciles`)."""
        from .aime_release import compare
        s = self.s
        row = next(row for row in s['attempts'] if row['candidate'] == candidate)
        return compare(s['paired'][incumbent], s['paired'][candidate], self.release,
                       equivalent_reconciliation=row['transition'].get('reconciles') == incumbent)

    def _advance_campaign(self, window):
        from .model_policy import compile_operator_request, compile_route_request, program_step_invalidator
        s, term = self.s, self.s['term']
        if s['authoring'] is not None:
            # A proposal prepared before the Host admitted its parent's adapter.
            return self._screen() if s['authoring'].get('facts') is not None else self._author()
        if term['stage'] == 'cross_term':
            # Before the scheduler review, so a Controller version it adopts starts from the same admissions.
            retirement = self._retirement()
            if retirement is not None:
                return retirement
            if not term.get('meta_reviewed'):
                request = self._schedule_request()
                if self.paper_kernel:
                    claim = self._release_claim(s['current'], request.wire())
                    if s['released'] is None or s['released']['claim'] != claim:
                        return self._send('confirm_release', 'math.confirm_release', **claim)
                return self._request_policy(window, 'model_meta', request)
            if term['index'] == self.campaign['terms']:
                s['phase'] = 'done'
                return self.decide(window)
            self._open_term(term['index'] + 1)
            term = s['term']
        if (self._remaining() <= 0 or s['declined_route'] is not None or
                (self.paper_kernel and not s['program'] and s['program_stop'] == 'stop') or
                self.scheduler.get('stop') == 'on_solved' and s['scores'][s['current']] == 1.):
            return self._close_term()
        if s['rewrite_operator'] is not None:
            op = s['rewrite_operator']
            return self._request_policy(window, 'model_vertical', compile_operator_request(
                op, s['operator_policies'][op], evidence=self._evidence(operator=op if self.paper_kernel else None),
                **({'original': True, 'directive': s['vertical_directive'], 'incumbent_id': s['current']}
                   if self.paper_kernel else {})))
        parent = s['staged']['candidate'] if s['staged'] else s['current']
        permitted = s['candidate_data'][parent]['available']
        legal = [op for op in self.scheduler['order'] if op in permitted and
                 (op != 'model' or s['staged'] is not None) and
                 (self.paper_kernel or op != 'data' or self._remaining() >= 2)]
        if s['program']:
            step = s['program'][0]
            reason = program_step_invalidator(step, legal,
                **({'resource_budget': self._remaining()} if self.paper_kernel else {}))
            if reason is None:
                s['program'].pop(0)
                return self._dispatch(step['operator'], step=step if self.paper_kernel else None)
            s['program_invalidations'].append({'term': term['index'], 'round': s['spent'],
                'operator': step['operator'], 'reason': reason, 'cleared_steps': len(s['program'])})
            s['program'] = []
            s['program_stop'] = None
        if not legal:
            return self._close_term()
        rewrite = [op for op in self.scheduler['order'] if self.paper_kernel or op not in s['rewritten']]
        if self.paper_kernel and term['phase_ledger']['vertical']['spent'] >= term['phase_ledger']['vertical']['limit']:
            rewrite = []
        return self._request_policy(window, 'model_route', compile_route_request(legal, rewrite_operators=rewrite,
                                    allow_stop=True, evidence=self._evidence(),
                                    operator_policies=s['operator_policies'], scheduler=self.scheduler,
                                    program_operators=OPERATORS, max_program_steps=self._remaining(),
                                    **({'original': True, 'resource_budget': self._remaining()}
                                       if self.paper_kernel else {})))

    def _dispatch(self, operator, *, step=None):
        s = self.s
        parent = s['staged']['candidate'] if s['staged'] else s['current']
        s['spent'] += step['step_budget'] if step is not None else 1
        if self.paper_kernel:
            s['term']['phase_ledger']['horizontal']['spent'] += step['step_budget']
        s['cycle'].append(operator)
        policy = s['operator_policies'][operator]
        request = {'parent': parent, 'operator': operator, 'round': s['spent'], 'profile': policy['profile'],
                   'strategy': policy['instruction'],
                   **({'program_step': step, 'capability_epoch': s['capability_epoch'],
                       'transition_guidance': self.scheduler['transition_guidance']} if self.paper_kernel else {})}
        # The Lab prepares the proposal (its one rollout, if any) and returns the brief this Controller authors
        # the proposal's model requests from; `propose` then carries the replies. A paper Data proposal's
        # authored drafts are gated first (`gate_authored`), until their reviews and revisions are authored:
        # drafts maps each draft's spec digest to its spec, gated holds the last gate report, gates counts them.
        s['authoring'] = {'request': request, 'brief': None, 'replies': {}, 'optional': [], 'drafts': {},
                          'gated': None, 'gates': 0}
        split = 'train' if operator == 'data' else 'search' if self.paper_kernel and operator == 'harness' else None
        return self._send('prepare', 'math.prepare', **request, **({'split': split} if split else {}))

    def _author(self):
        """Author the prepared proposal's model requests with its parent's weights, then send `propose`.

        The requests are built from the Lab's brief alone (authoring.py) and run in the
        order the Lab consumes them: per paper Harness shard a diagnosis and then, if the
        diagnosis parses, a proposal; for a paper Model diagnosis then proposal; for paper
        Data see _author_paper_data; otherwise one proposal, when the Lab will ask for one.
        The Lab caps, parses and gates each reply again under its own bounds and stores it
        write-once (the first writer wins). A decide() repeated before its checkpoint
        repeats these calls.
        """
        from . import authoring
        s, job = self.s, self.s['authoring']
        brief, request = job['brief'], job['request']
        model, admission = self._acting_model(request['parent'])
        if admission is not None:
            return admission
        op, seed = request['operator'], request['round']

        def ask(kind, binding, messages, *, optional=False):
            if binding in job['replies'] or any(row['binding'] == binding for row in s['authoring_log']):
                raise ValueError('MetaRSI already recorded an authored reply for this binding')
            response, elapsed = self._generate(model, messages, seed)
            s['authoring_log'].append({
                'term': s['term']['index'], 'round': seed, 'candidate': request['parent'], 'operator': op,
                'prepare_id': brief['prepare_id'], 'binding': binding, 'kind': kind, 'model': asdict(model),
                'decode': POLICY_DECODE, 'request_sha256': digest(messages),
                'response_sha256': digest(authoring.cap_response(kind, response)), 'elapsed_seconds': elapsed})
            # The calls replace work the Lab operation's own time used to cover: charge the same ledgers.
            s['term']['task_operations'].append({'operation': 'models.generate', 'phase': 'author',
                'elapsed_seconds': elapsed, 'subsplit': None, 'evaluated_items': 0,
                'input_tokens_reported_samples': 0, 'output_tokens_reported_samples': 0,
                'input_tokens': None, 'output_tokens': None})
            if self.paper_kernel:
                s['term']['phase_ledger']['horizontal']['seconds'] += elapsed
            job['replies'][binding] = {'kind': kind, 'response': response}
            if optional:
                job['optional'].append(binding)
            return response

        if self.paper_kernel and op == 'data':
            return self._author_paper_data(ask)
        context, optional = brief['context'], False
        if op == 'data':
            wanted = brief['fresh_original_failures'] > 0 and not brief['capacity_reached']
            # The Lab first admits the verified recoveries; when they can fill the remaining capacity it asks
            # for no proposal. Author it anyway (some may still be refused), and expect it may go unused.
            recoveries = brief['fresh_blind_originals'] - brief['fresh_original_failures']
            optional = recoveries >= context['remaining_capacity']
        elif op == 'model':
            wanted = context['data_count'] > 0 and context['data_fresh']  # Otherwise the Lab declines unasked.
        else:
            wanted = True
        shards = job['search']['shards'] if self.paper_kernel and op == 'harness' else [None]
        for shard in shards if wanted else ():
            view, diagnosis = (shard['view'] if shard else None), None
            if self.paper_kernel:
                messages = authoring.diagnosis_messages(brief, request, view)
                raw = ask('diagnosis', authoring.diagnosis_binding(messages, seed), messages)
                diagnosis = authoring.diagnosis_record(brief, request, raw, view)
                if shard is not None and not diagnosis['accepted']:
                    continue  # An unaccepted shard diagnosis ends that shard: no proposal is asked for.
            gap = ({'harness_shard': view, 'removable_entries': shard['removable_entries']} if shard else
                   brief['public_gap'] if op == 'data' else None)
            messages = authoring.domain_messages(brief, request, gap=gap, diagnosis=diagnosis)
            ask('proposal', authoring.domain_binding(request, brief['train_protocol_id'], messages), messages,
                optional=optional)
        if self.paper_kernel and op in ('harness', 'model'):
            # The Lab stores the replies and reports its parse of the stored ones: the screen works on those.
            job['facts'] = {'registered': {}, 'evaluations': {}, 'derived': {}}
            if op == 'harness' and shards:
                return self._send('gate_authored', 'math.gate_authored', **request, prepare_id=brief['prepare_id'],
                                  authored=deepcopy(job['replies']), shards=self._shard_requests(job))
            if op == 'model' and wanted:
                return self._send('gate_authored', 'math.gate_authored', **request, prepare_id=brief['prepare_id'],
                                  authored=deepcopy(job['replies']))
            return self._screen()
        return self._send('propose', 'math.propose', **request, prepare_id=brief['prepare_id'],
                          authored=deepcopy(job['replies']))

    @staticmethod
    def _shard_requests(job):
        return [{key: shard[key] for key in ('cause', 'indices', 'removable_entries')}
                for shard in job['search']['shards']]

    def _screen(self):
        """Run the screen of a prepared paper Harness or Model proposal: the next Lab operation it needs, or
        `propose` with the chosen candidate and the screen once every fact is known (harness_search.py)."""
        from . import harness_search
        s, job = self.s, self.s['authoring']
        request, brief, gated = job['request'], job['brief'], job['gated']
        if request['operator'] == 'harness':
            proposals = [row['proposals'] for row in gated['shards']] if gated is not None else []
            result = harness_search.screen(job['search'], proposals, job['facts'])
        elif gated is None or gated['portfolio'] is None:
            # No portfolio to screen (no fresh data, or the Lab rejected the stored reply): the Lab declines.
            return self._send('propose', 'math.propose', **request, prepare_id=brief['prepare_id'],
                              authored=deepcopy(job['replies']))
        else:
            result = harness_search.recipe_screen(request['parent'], request, gated['portfolio'], job['facts'])
        if 'need' in result:
            operation = result['need']
            return self._send('screen', 'math.' + operation['name'], **deepcopy(operation['arguments']))
        outcome = result['outcome']
        if request['operator'] == 'harness' and outcome['chosen'] is not None:
            # The search's memory, once written for a winner, never changes (it was a write-once Lab file).
            for table, key, value in (('harness_scores', outcome['chosen'], outcome['score']),
                                      ('harness_origins', outcome['revision'], outcome['origins'])):
                if s[table].setdefault(key, deepcopy(value)) != value:
                    raise ValueError('MetaRSI Harness search memory does not match the replayed search')
        extras = {'shards': self._shard_requests(job)} if request['operator'] == 'harness' else {}
        return self._send('propose', 'math.propose', **request, prepare_id=brief['prepare_id'],
                          authored=deepcopy(job['replies']), **extras, chosen=outcome['chosen'],
                          screen=deepcopy(outcome['screen']))

    def _screened(self, pending, receipt):
        """Record the fact one screening operation established, then continue the screen."""
        from . import harness_search
        s, job = self.s, self.s['authoring']
        if receipt.status != ExecutionStatus.COMPLETED:
            s['authoring'] = None
            self._operator_failed(job['request'])
            return None
        name, args, data = pending['name'], pending['args'], receipt.data
        facts = job['facts']
        if name == 'math.register':
            if data.get('parent') != args['candidate']['parent'] or not isinstance(data.get('candidate_id'), str):
                raise ValueError('MetaRSI register receipt does not describe the requested child')
            facts['registered'][digest(args['candidate']['harness'])] = {
                key: deepcopy(data[key]) for key in ('candidate_id', 'valid', 'size', 'revision')}
        elif name == 'math.derive':
            if data.get('parent') != args['parent'] or data.get('recipe_sha256') != digest(args['change']['recipe']):
                raise ValueError('MetaRSI derive receipt does not describe the requested fit')
            facts['derived'][digest(args['change']['recipe'])] = {
                key: data[key] for key in ('candidate_id', 'checkpoint')}
        else:
            if data.get('candidate_id') != args['candidate_id'] or data.get('indices') != args['indices']:
                raise ValueError('MetaRSI screening receipt does not describe the requested evaluation')
            facts['evaluations'][harness_search._key(args['candidate_id'], args['indices'])] = (
                harness_search.observations(data['scores'], data['feedback']))
            if args['indices'] is None:
                # Measured on the whole search split: a chosen candidate needs no second search evaluation.
                s['screened'][args['candidate_id']] = self._point(receipt, args['candidate_id'])
        s['phase'] = 'advance'
        return self._screen()

    def _author_paper_data(self, ask):
        """Author one step of a paper Data proposal, then send `gate_authored` or `propose`.

        First pass, in the Lab's admission order: one semantic review per review item; then,
        when the Lab will ask for them (authoring.data_proposal_requested, from the brief and
        the review verdicts), the diagnosis and, when the diagnosis yields a train directive,
        the proposal. If the proposal holds authored drafts, the Lab gates them
        (`gate_authored`) and reports each draft's stage; each later pass authors what the
        report asks for (a review of a `needs_review` draft, a revision of a `needs_revision`
        one) and gates again. A draft needs at most a review, one revision and a review of
        the revision, so the Lab must settle every draft by the MAX_GATES-th report; a Lab
        that asks for more stops the run.
        """
        from . import authoring
        job = self.s['authoring']
        brief, request = job['brief'], job['request']
        seed = request['round']

        def review(entry):
            item = json.loads(self.context.artifacts.read(ArtifactRef(**entry['ref'])))
            if digest(item) != entry['item_sha256']:
                raise ValueError('MetaRSI review item does not match the digest the Lab reported')
            messages = authoring.quality_messages(item)
            return ask('quality', authoring.quality_pin(brief['candidate_id'], seed, messages), messages)

        if job['gated'] is None:
            approved = [authoring.review_approved(review(entry)) for entry in brief['review_items']]
            if authoring.data_proposal_requested(brief, approved):
                messages = authoring.diagnosis_messages(brief, request)
                diagnosis = authoring.diagnosis_record(
                    brief, request, ask('diagnosis', authoring.diagnosis_binding(messages, seed), messages))
                # The Lab recomputes this directive from its own rollout: it is part of the proposal's binding.
                directive = authoring.compose_directive(brief['evidence']['train'], brief['experience_sha256'],
                                                        brief['train_protocol_id'], diagnosis)
                if directive is not None:
                    messages = authoring.domain_messages(brief, request, gap=brief['public_gap'], diagnosis=diagnosis,
                                                         directive=directive)
                    raw = ask('proposal', authoring.domain_binding(request, brief['train_protocol_id'], messages),
                              messages)
                    try:
                        job['drafts'] = authoring.authored_drafts(authoring.paper_data_proposal(
                            brief['bounds'], authoring.cap_response('proposal', raw)))
                    except ValueError:
                        pass  # The Lab rejects this proposal too: it gates no draft.
            pending = bool(job['drafts'])
        else:
            wanted = [entry for entry in job['gated'] if entry['stage'] in ('needs_review', 'needs_revision')]
            if wanted and job['gates'] >= MAX_GATES:
                raise ValueError(f'gate_authored did not settle the authored drafts within {MAX_GATES} reports')
            for entry in wanted:
                if entry['stage'] == 'needs_review':
                    review(entry['review_item'])
                elif entry['spec_sha256'] in job['drafts']:
                    messages = authoring.revision_messages(job['drafts'][entry['spec_sha256']])
                    ask('revision', authoring.revision_binding(brief['candidate_id'], messages, seed), messages)
                else:
                    raise ValueError('gate_authored asked to revise a draft this proposal does not hold')
            pending = bool(wanted)
        if pending:
            job['gates'] += 1
            return self._send('gate_authored', 'math.gate_authored', **request, prepare_id=brief['prepare_id'],
                              authored=deepcopy(job['replies']))
        return self._send('propose', 'math.propose', **request, prepare_id=brief['prepare_id'],
                          authored=deepcopy(job['replies']))

    def _settle_authoring(self, receipt):
        """Reconcile the authoring log with the replies the Lab stored for the proposal just made.

        A reply the Lab already held for a binding wins (`authored_superseded`): the record adopts
        the Lab's digest and keeps this call's as `superseded_response_sha256`. A reply the Lab
        did not ask for (`authored_unused`) is recorded as not stored; that is expected only for
        a reply authored as optional, or after a superseded reply changed the Lab's flow, and
        otherwise Controller and Lab disagree about the proposal, so the run stops.
        """
        s, job = self.s, self.s['authoring']
        s['authoring'] = None
        if receipt.status != ExecutionStatus.COMPLETED:
            return
        data, replies = receipt.data, job['replies']
        stored, superseded, unused = (data.get(key) for key in (
            'authored_sha256', 'authored_superseded', 'authored_unused'))
        if (data.get('prepare_id') != job['brief']['prepare_id'] or not isinstance(stored, dict)
                or stored.keys() | set(unused) != replies.keys() or stored.keys() & set(unused)
                or not set(superseded) <= stored.keys()):
            raise ValueError('MetaRSI propose receipt does not account for the authored replies it was sent')
        for row in s['authoring_log']:
            binding = row['binding']
            if row['prepare_id'] != job['brief']['prepare_id'] or binding not in replies or 'stored' in row:
                continue
            row['stored'] = binding in stored
            if not row['stored']:
                if binding not in job['optional'] and not superseded:
                    raise ValueError('The Lab did not use an authored reply it requires: Controller and Lab '
                                     'disagree about this proposal')
            elif binding in superseded:
                row.update(superseded_response_sha256=row['response_sha256'], response_sha256=stored[binding])
            elif stored[binding] != row['response_sha256']:
                raise ValueError('The Lab stored a different authored reply than the Controller sent')

    def _operator_failed(self, args):
        s = self.s
        s['attempts'].append({'operator': args['operator'], 'profile': args['profile'], 'parent': args['parent'],
            'candidate': None, 'data_count': 0, 'training_performed': False, 'selected': False,
            'term': s['term']['index'], 'round': args['round'], 'reason': 'operator_failed'})
        s['declined_route'] = 'operator_failed'
        s['phase'] = 'advance'

    def _model_decision(self, phase, audit, outcome):
        s = self.s
        audit['outcome'] = deepcopy(outcome)
        s['policy_log'].append(audit)
        proposal = outcome.get('proposal') if outcome.get('accepted') is True else None
        if self.paper_kernel and phase in ('model_vertical', 'model_meta'):
            ledger = s['term']['phase_ledger']['vertical' if phase == 'model_vertical' else 'meta']
            disposition = ('rejected' if proposal is None else 'kept' if proposal['action'] == 'keep' else
                           'installed' if phase == 'model_vertical' else 'adoption_requested')
            ledger['outcomes'][disposition] = 1 + ledger['outcomes'].get(disposition, 0)
            if phase == 'model_meta':
                s['terms'][-1]['phase_ledger'] = deepcopy(s['term']['phase_ledger'])
        s['phase'] = 'advance'
        if phase == 'model_route':
            if proposal is None or proposal['action'] == 'stop':
                s['declined_route'] = outcome.get('reason', 'model_requested_stop')
                return None
            if proposal['action'] == 'program':
                s['program'] = deepcopy(proposal['steps'])
                s['program_stop'] = proposal.get('stop_intent')
                return None  # Recheck exact current candidate at the dispatch boundary, even for the first step.
            op = proposal['operator']
            if proposal['action'] == 'update_operator':
                s['rewrite_operator'] = op
                s['vertical_directive'] = deepcopy(proposal) if self.paper_kernel else None
                return None
            return self._dispatch(op)
        if phase == 'model_vertical':
            op = s['rewrite_operator']
            s['rewrite_operator'] = None
            s['vertical_directive'] = None
            s['rewritten'].append(op)
            if proposal is not None and proposal['action'] != 'keep':
                s['operator_policies'][op].update(proposal['patch'])
            return None
        term = s['term']
        entry = {'term': term['index'], 'stage': 'cross_term', 'target': 'schedule', 'decision': 'kept'}
        s['meta'].append(entry)
        term['meta_reviewed'] = True
        if proposal is None or proposal['action'] == 'keep':
            entry['reason'] = outcome.get('reason', 'model_kept_schedule')
            return None
        policy = {**self.scheduler, **proposal['patch']}
        config = {**self.config, 'scheduler': policy}
        validate_model_config(config)
        ident = _hash('meta-model-adopt-', [term['index'], policy, audit['response_sha256']])
        entry.update(decision='adoption_requested', version_id=ident, policy_diff=deepcopy(proposal['diff']))
        handoff = self.state()
        handoff['active_version'] = ident
        handoff['meta'][-1]['decision'] = 'adopted'
        return self._send('build_adoption', 'reflect.build_candidate', version={
            'version_id': ident, 'config': {'name': NAME, 'config': config}, 'policy_state': handoff})

    @staticmethod
    def _record_kernel_selection(row, *, accepted, decision):
        from .kernel_evidence import complete_kernel_evidence
        if 'kernel_execution' not in row.get('transition', {}):
            return
        execution = row['transition']['kernel_execution']
        state = execution['stages'][4 if accepted else 0]['state']
        row['kernel_evidence'] = complete_kernel_evidence(execution, selected=state, selection=decision)

    def _consume(self, pending, receipt):
        phase, args, s = pending['phase'], pending['args'], self.s
        if self.paper_kernel and s['term'] and 'issued_at' in pending:
            # All in-term Lab calls, including paired selection, use one cost ledger.
            pending = dict(pending)
            elapsed = max(0., monotonic() - pending.pop('issued_at'))
            axis = 'meta' if phase == 'confirm_release' else 'horizontal' if phase in (
                'prepare', 'gate_authored', 'screen', 'propose', 'search', 'validation', 'diagnose') else None
            if axis is not None:
                s['term']['phase_ledger'][axis]['seconds'] += elapsed
            metrics = receipt.data.get('execution_metrics', {})
            s['term']['task_operations'].append({'operation': pending['name'], 'phase': phase, 'elapsed_seconds': elapsed,
                'subsplit': args.get('split'), 'evaluated_items': receipt.data.get('count', 0) if
                phase in ('search', 'validation', 'screen') and receipt.status == ExecutionStatus.COMPLETED else 0,
                **{key: metrics.get(key, 0 if key.endswith('_samples') else None) for key in
                   ('input_tokens_reported_samples', 'output_tokens_reported_samples', 'input_tokens', 'output_tokens')}})
        if phase == 'confirm_release':
            # A failed receipt is the Lab's refusal: the review is then recorded as rejected and no model is called.
            confirmed = receipt.status == ExecutionStatus.COMPLETED
            if confirmed and (receipt.data.get('candidate_id') != args['candidate']
                              or receipt.data.get('actor_candidate_id') != s['initial']):
                raise ValueError('MetaRSI release confirmation did not match the request or the seed model')
            s['released'] = {'claim': deepcopy(args), 'confirmed': confirmed}
            s['phase'] = 'advance'
            return None
        if phase == 'admit_model' and receipt.status == ExecutionStatus.COMPLETED:
            base, granted = self.context.roles['decision_maker'], receipt.data
            if granted['role'] != 'decision_maker' or granted['model'] != asdict(replace(base, revision=args['model'])):
                raise ValueError('Host admitted a different model than the adapter the Lab reported')
            s['admitted'][args['model']] = deepcopy(granted['model'])
            s['phase'] = 'advance'
            return None
        if phase == 'retire_model':
            if receipt.status != ExecutionStatus.COMPLETED or receipt.data['model'] != s['admitted'][args['model']]:
                raise ValueError('Host did not retire the adapter this Controller admitted: '
                                 f'{receipt.error or receipt.data}')
            del s['admitted'][args['model']]
            s['phase'] = 'advance'
            return None
        if phase == 'prepare':
            if 'issued_at' in pending:  # Without the paper kernel: the same entry a Lab operation gets.
                metrics = receipt.data.get('execution_metrics', {})
                s['term']['task_operations'].append({'operation': pending['name'], 'phase': phase,
                    'elapsed_seconds': max(0., monotonic() - pending['issued_at']), 'subsplit': args.get('split'),
                    'evaluated_items': 0, **{key: metrics.get(key, 0 if key.endswith('_samples') else None) for key in
                        ('input_tokens_reported_samples', 'output_tokens_reported_samples', 'input_tokens',
                         'output_tokens')}})
            if receipt.status != ExecutionStatus.COMPLETED:
                s['authoring'] = None
                self._operator_failed(args)
                return None
            brief = receipt.data
            if s['simulated'] is None:
                s['simulated'] = receipt.simulated
            elif s['simulated'] != receipt.simulated:
                raise ValueError('Unexpected real/simulated Math Lab transition')
            if (brief.get('candidate_id') != args['parent']
                    or brief.get('actor_model') != s['candidate_data'][args['parent']]['model']):
                raise ValueError('MetaRSI prepare brief does not describe the requested parent and its weights')
            s['authoring']['brief'] = deepcopy(brief)
            if self.paper_kernel and args['operator'] == 'harness':
                from .harness_search import plan
                # This Controller forms the shards from the parent's search feedback and its own search memory.
                s['authoring']['search'] = plan(brief, s['authoring']['request'], scores=s['harness_scores'],
                                                origins=s['harness_origins'])
            s['phase'] = 'advance'
            return self._author()
        if phase == 'gate_authored':
            if receipt.status != ExecutionStatus.COMPLETED:
                s['authoring'] = None
                self._operator_failed(args)
                return None
            job = s['authoring']
            if receipt.data.get('prepare_id') != job['brief']['prepare_id']:
                raise ValueError('MetaRSI gate_authored receipt does not report the prepared proposal')
            s['phase'] = 'advance'
            if args['operator'] == 'harness':
                gated = receipt.data.get('shards')
                if (not isinstance(gated, list) or [row.get('cause') for row in gated] !=
                        [shard['cause'] for shard in job['search']['shards']]):
                    raise ValueError('MetaRSI gate_authored receipt does not report the requested shards')
                job['gated'] = deepcopy(receipt.data)
                return self._screen()
            if args['operator'] == 'model':
                if 'portfolio' not in receipt.data:
                    raise ValueError('MetaRSI gate_authored receipt does not report the Model portfolio')
                job['gated'] = deepcopy(receipt.data)
                return self._screen()
            gated = receipt.data.get('authored_specs')
            if not isinstance(gated, list):
                raise ValueError('MetaRSI gate_authored receipt does not report the prepared proposal')
            job['gated'] = deepcopy(gated)
            return self._author()
        if phase == 'screen':
            return self._screened(pending, receipt)
        if phase == 'propose' and s['authoring'] is not None:
            self._settle_authoring(receipt)
        if phase == 'propose' and receipt.status != ExecutionStatus.COMPLETED:
            self._operator_failed(args)
            return None
        if phase == 'propose' and args['operator'] == 'data':
            data = receipt.data
            ident = data['candidate_id']
            transition = deepcopy(data['transition'])
            row = {'operator': 'data', 'profile': args['profile'], 'parent': args['parent'], 'candidate': ident,
                   'data_count': data['data_count'], 'training_performed': False, 'selected': False,
                   'term': s['term']['index'], 'round': args['round'], 'data_fresh': data['data_fresh'],
                   'reason': data.get('reason'), 'transition': transition}
            s['attempts'].append(row)
            if self.paper_kernel:
                self._record_kernel_selection(row, accepted=ident is not None,
                    decision={'scope': 'verified_data_export_not_deployed', 'staged': ident is not None})
            if ident is not None:
                proof = transition.get('refresh_proof', {})
                if (not row['data_fresh'] or proof.get('candidate_id') != ident or
                        proof.get('source_candidate_id') != args['parent'] or
                        proof.get('previous_count') != s['candidate_data'][args['parent']]['data_count'] or
                        row['data_count'] <= proof['previous_count']):
                    raise ValueError('Cannot stage a Data proposal without an exact verified refresh proof')
                self._record_candidate(data)
                if s['staged']:
                    s['attempts'][s['staged']['attempt']]['stage_disposition'] = 'continued_with_data'
                row['stage_disposition'] = 'staged'
                s['staged'] = {'candidate': ident, 'origin': s['current'], 'attempt': len(s['attempts']) - 1,
                               'proof_sha256': digest(proof)}
            s['phase'] = 'advance'
            return None
        if phase == 'propose' and s['staged'] is not None:
            if s['staged']['origin'] != s['current'] or args['parent'] != s['staged']['candidate']:
                raise ValueError('Staged handoff changed the scored incumbent or exact source')
            if args['operator'] == 'model' and receipt.data['candidate_id'] is not None and digest(
                    receipt.data['transition']['refresh_proof']) != s['staged']['proof_sha256']:
                raise ValueError('Model did not train from the staged dataset proof')
            s['attempts'][s['staged']['attempt']]['stage_disposition'] = (
                'consumed_by_' + args['operator'] if receipt.data['candidate_id'] else 'consumer_produced_no_candidate')
            s['staged'] = None
        if self.paper_kernel and phase == 'baseline' and receipt.status == ExecutionStatus.COMPLETED:
            self._record_outcomes(receipt, s['current'])
        if self.paper_kernel and phase == 'validation' and receipt.status == ExecutionStatus.COMPLETED:
            # The in-term step: the working candidate advances only on this Controller's own eligible comparison.
            row = s['attempts'][-1]
            key = row['candidate']
            s['scores'].setdefault(key, self._point(receipt, key))
            self._record_outcomes(receipt, key)
            comparison = self._release_comparison(s['current'], key)
            row.update(validation_score=s['scores'][key], gain=comparison['delta'],
                       paired_selection=deepcopy(comparison), selected=comparison['eligible'])
            self._record_kernel_selection(row, accepted=row['selected'], decision=comparison)
            if row['selected']:
                s['capability_epoch'] += 1
                s.update(current=key, available=s['candidate_data'][key]['available'])
                return self._send('diagnose', 'math.diagnose', candidate=key, split='validation')
            s['phase'] = 'advance'
            return None
        if phase == 'term_release' and receipt.status == ExecutionStatus.COMPLETED:
            if self.paper_kernel:
                verdict, released = args['verdict'], args['candidate']
                if receipt.data['term_release'] != verdict or receipt.data['candidate_id'] != released:
                    raise ValueError('The Lab did not deploy the term verdict it was sent')
                if released != s['current']:
                    s['capability_epoch'] += 1
                    s.update(current=released, available=s['candidate_data'][released]['available'])
            elif receipt.data['candidate_id'] != s['current']:
                raise ValueError('Host release must match the measured incumbent')
            self._record_term()
            if self.paper_kernel:
                s['terms'][-1].update(term_release=deepcopy(verdict), operator_budget=self.scheduler['operator_budget'],
                                      resource_spent=s['spent'] - s['term']['spent_at_start'],
                                      phase_ledger=deepcopy(s['term']['phase_ledger']))
            s['terms'][-1]['policy_sha256'] = s['term']['policy_sha256']
            s['last_released'] = s['current']
            s['phase'] = 'advance'
            return None
        action = super()._consume(pending, receipt)
        if (self.paper_kernel and phase == 'propose' and receipt.status == ExecutionStatus.COMPLETED and
                receipt.data['candidate_id'] is None):
            self._record_kernel_selection(s['attempts'][-1], accepted=False,
                                          decision={'scope': 'no_candidate'})
        return action

    def report(self):
        return {**super().report(), 'last_released': self.s['last_released'],
                'policy_decisions': deepcopy(self.s['policy_log']), 'authored_calls': deepcopy(self.s['authoring_log']),
                'admitted_models': sorted(self.s['admitted']),
                'scheduler': deepcopy(self.scheduler),
                'program_invalidations': deepcopy(self.s['program_invalidations']),
                'operator_policies': deepcopy(self.s['operator_policies'])}
