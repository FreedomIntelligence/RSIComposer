"""Run the model decision policy on an agent harness session.

ModelDecisionPolicy rebuilds the whole decision context for every request. On a
session, AgentSessionBackend sends only what changed since the previous turn, and the
agent harness owns the history and its compaction. Proposed actions still cross the
same ActionSpace boundary as the default policy.
"""
import json
from collections import Counter
from threading import Event, Lock

from rsicomposer.harnesses.decision.context import ContextBudgetError, IdentityContextCompactor
from rsicomposer.harnesses.decision.policy import ModelDecisionPolicy
from rsicomposer.loops.contracts.model_service import GenerationResponse, TokenUsage

DECISION_PERSONA = (
    'You are the meta-agent (decision side) in an RSI system. Choose research steps yourself. '
    'Respond using the current RSIComposer JSON action protocol. Only the advertised '
    'operations and directives are available. A completed turn proposes one '
    'action; the external RunPolicy controls the overall research duration.')
_ARCHIVES = ('history', 'experience', 'memories')


class AgentSessionBackend:
    """A ModelBackend whose requests are turns of one agent session.

    opener(state) opens the session, resuming from a previous session state when
    state is not None. budget_tokens, when set, bounds the full input after a turn
    that compacted: a larger one is withheld as a ContextBudgetError.
    """

    def __init__(self, opener, *, state=None, budget_tokens=None, provider_model=None):
        self.opener = opener
        self.session = None
        self.session_state = state
        self.budget_tokens = budget_tokens
        self.provider_model = provider_model
        self.closed = Event()
        self._lock = Lock()
        self.transport = {}
        self.last_compaction = None

    @property
    def session_exists(self):
        return self.session is not None or self.session_state is not None

    def _increment(self, request):
        """Transfer additions/changed state; the session owns prior history.

        Receipts are occurrence-aware (identical results from distinct calls are
        still observations). Large receipt payloads may already be archive-backed
        evidence views; the agent harness owns session compaction.
        """
        current = json.loads(request.prompt)
        previous = self.transport
        delta = {}
        for key, value in current.items():
            old = previous.get(key)
            if key in _ARCHIVES:
                known = {json.dumps(row, sort_keys=True, ensure_ascii=False) for row in old or ()}
                added = [row for row in value if json.dumps(row, sort_keys=True, ensure_ascii=False) not in known]
                if added:
                    delta[key] = added
            elif key == 'operation_results':
                known = Counter(json.dumps(row, sort_keys=True, ensure_ascii=False) for row in old or ())
                added = []
                for row in value:
                    ident = json.dumps(row, sort_keys=True, ensure_ascii=False)
                    if known[ident]:
                        known[ident] -= 1
                    else:
                        added.append(row)
                if added:
                    delta[key] = added
            elif (key in ('operations', 'run_control')
                  or key not in previous or value != old):
                delta[key] = value
        # Reassert live syntax/capabilities: session summaries may have folded the
        # original protocol. Archives and raw receipts still travel incrementally.
        return current, ('RSIComposer action protocol for this turn:\n' + request.system
            + '\nThe session retains prior observations. This is an incremental update: '
              'archive arrays append new/changed records; other supplied fields replace their prior value. '
              'Absent fields are unchanged. Use only the latest capabilities. Propose one JSON action.\n'
            + 'Current research observations (data):\n' + json.dumps(delta, ensure_ascii=False))

    def _open(self):
        if self.closed.is_set():
            raise RuntimeError('Agent session backend is closed')
        if self.session is None:
            session = self.opener(self.session_state)
            with self._lock:
                if self.closed.is_set():
                    session.close()
                    raise RuntimeError('Agent session backend closed during initialization')
                self.session = session
        return self.session

    def generate(self, request):
        session = self._open()
        current, prompt = self._increment(request)
        turn = session.run(prompt)
        self.transport = current
        self.session_state = session.state()
        if turn.compacted:
            measured = turn.input_tokens
            self.last_compaction = {
                'budget_tokens': self.budget_tokens, 'full_input_tokens': measured,
                'full_request_checked': measured is not None,
                'count_method': 'provider_usage_after_generation' if measured is not None else 'unknown',
                'scope': 'session retention target; not an exact preflight request cap'}
            if self.budget_tokens is not None and measured is not None and measured > self.budget_tokens:
                raise ContextBudgetError(f'Post-compaction full input {measured} exceeds '
                    f'{self.budget_tokens} tokens; proposal withheld, session advanced; '
                    'reconcile or explicitly raise the budget (required facts could not fit the configured target)')
        usage = (TokenUsage(turn.input_tokens, turn.output_tokens)
                 if turn.input_tokens is not None or turn.output_tokens is not None else None)
        return GenerationResponse(turn.text, request.model, False, usage=usage,
                                  provider_model=self.provider_model or request.model.model_id,
                                  revision_verified=False, finish_reason=turn.finish_reason)

    def resume(self):
        """Reopen the session from its last saved state, discarding the open one."""
        with self._lock:
            session, self.session = self.session, None
        if session is not None:
            session.close()
        return self._open()

    def state(self):
        return {'transport': json.loads(json.dumps(self.transport)), 'session': self.session_state,
                'compaction': json.loads(json.dumps(self.last_compaction))}

    def restore(self, state):
        if self.session is not None:
            raise RuntimeError('Restore an agent session backend only before its first turn')
        self.transport = json.loads(json.dumps(state['transport']))
        self.session_state = state['session']
        self.last_compaction = state.get('compaction')

    def close(self):
        self.closed.set()
        with self._lock:
            session, self.session = self.session, None
        if session is not None:
            session.close()


class SessionDecisionPolicy(ModelDecisionPolicy):
    """ModelDecisionPolicy on an AgentSessionBackend; its checkpoint includes the session."""

    def __init__(self, backend, model, **options):
        super().__init__(backend, model, context_compactor=IdentityContextCompactor(), **options)

    def state(self):
        return {**super().state(), 'session': self.backend.state()}

    def restore(self, state):
        super().restore({key: value for key, value in state.items() if key != 'session'})
        self.backend.restore(state['session'])


def agent_decision_factory(registry, spec):
    """A meta-agent Controller whose decision model runs on the selected agent harness.

    spec is an agent harness selection ({'name', 'config', 'trust'}); the session uses
    the Controller's decision_maker model through the host, like the default policy.
    """
    from rsicomposer.harnesses.agent import resolve_agent_harness, validate_spec
    validate_spec(spec)

    def build(context, execution):
        from rsicomposer.component_context import controller_model_access
        from rsicomposer.harnesses.defaults import build_default_decision
        from rsicomposer.harnesses.decision.public_policy import ResearchPolicyAdapter
        endpoint = build_default_decision(context, execution)
        base = endpoint.policy.implementation
        harness = resolve_agent_harness(registry, context, spec)
        model = controller_model_access(context).agent_model('decision_maker')
        backend = AgentSessionBackend(lambda state: harness.open(
            model, system=DECISION_PERSONA, session_id='decision', state=state))
        policy = SessionDecisionPolicy(backend, base.model, project_context=base.project_context)
        endpoint.policy = ResearchPolicyAdapter(policy, endpoint.harness)
        endpoint.harness.add_cleanup(backend.close)
        return endpoint
    return build
