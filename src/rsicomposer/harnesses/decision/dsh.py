"""A persistent DSH researcher that calls its own model provider directly.

This is the older DSH entry point: DSHConfig names the provider and credential, and
the DSH session runs inference in the background between decisions. For a DSH
session on the run's own decision model, accounted by the host, select the `dsh`
agent harness instead (agent_session.agent_decision_factory). Both share the DSH
runtime (harnesses.agent.dsh) and the incremental session transport
(AgentSessionBackend). Its proposed actions cross the same ActionSpace boundary as
the default harness. DSH's native shell/file tools are disabled; this is not host isolation.
"""
import json
import os
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from queue import Empty, SimpleQueue
from uuid import uuid4

from rsicomposer.harnesses.agent.dsh import DSHRuntimeSpec, DSHSession, sdk_runtime
from rsicomposer.harnesses.decision.agent_session import AgentSessionBackend, DECISION_PERSONA
from rsicomposer.harnesses.decision.context import IdentityContextCompactor
from rsicomposer.harnesses.decision.policy import ModelDecisionPolicy
from rsicomposer.loops.contracts.decision import Decision
from rsicomposer.loops.contracts.jobs import JobRef
from rsicomposer.loops.contracts.model_service import ModelRef


@dataclass(frozen=True)
class DSHConfig:
    home: Path
    workspace: Path
    model: str
    session_id: str
    base_url: str | None = None
    api_key_env: str = 'DEEPSEEK_API_KEY'
    resume: bool = False
    context_window: int = 100000
    max_tokens: int = 2048
    provider: str = 'deepseek-official'
    trigger_tokens: int = 80000
    target_tokens: int = 24000
    summary_tokens: int = 4096

    def __post_init__(self):
        for name in ('home', 'workspace'):
            path = Path(getattr(self, name)).expanduser()
            if not path.is_absolute():
                raise ValueError(f'DSH {name} must be absolute')
            object.__setattr__(self, name, path)
        for name in ('model', 'session_id', 'api_key_env'):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f'DSH {name} must be nonempty')
        if type(self.resume) is not bool:
            raise TypeError('resume must be bool')
        if type(self.context_window) is not int or self.context_window < 4096:
            raise ValueError('context_window must be an integer >= 4096')
        if type(self.max_tokens) is not int or not 0 < self.max_tokens <= self.context_window // 4:
            raise ValueError('max_tokens must be positive and at most a quarter of context_window')
        if self.provider not in ('deepseek-official', 'openai-completions'):
            raise ValueError('provider must be deepseek-official or openai-completions')
        if self.provider == 'openai-completions' and not self.base_url:
            raise ValueError('openai-completions requires an explicit base_url ending in /v1')
        for name in ('trigger_tokens', 'target_tokens', 'summary_tokens'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        if not self.summary_tokens < self.target_tokens < self.trigger_tokens < self.context_window:
            raise ValueError('Require summary_tokens < target_tokens < trigger_tokens < context_window')
        if self.trigger_tokens + self.max_tokens > self.context_window:
            raise ValueError('context_window must reserve generation output above trigger_tokens')

    @classmethod
    def load(cls, path):
        """Explicit JSON configuration. Credentials are environment references only."""
        return cls(**json.loads(Path(path).read_text()))


def _runtime_spec(config, *, max_tokens=None):
    return DSHRuntimeSpec(
        home=config.home, workspace=config.workspace, model=config.model, base_url=config.base_url,
        api_key=os.environ.get(config.api_key_env), api_key_env=config.api_key_env, provider=config.provider,
        context_window=config.context_window, max_tokens=max_tokens or config.max_tokens,
        trigger_tokens=config.trigger_tokens, target_tokens=config.target_tokens,
        summary_tokens=config.summary_tokens, system=DECISION_PERSONA)


def _sdk_runtime(config):
    return sdk_runtime(_runtime_spec(config))


def _opened(config):
    return {'version': 1, 'session_id': config.session_id, 'opened': True}


def _session_backend(config, runtime_factory, on_notification, backend_class=AgentSessionBackend):
    def opener(state):
        return DSHSession(runtime_factory(config), config.session_id,
                          opened=bool(state and state.get('opened')), on_notification=on_notification)
    return backend_class(opener, state=_opened(config) if config.resume else None,
                         budget_tokens=config.target_tokens, provider_model=config.model)


class _FeedbackSessionBackend(AgentSessionBackend):
    def _increment(self, request):
        # Feedback is a separate task, never an action in the decision session.
        return {}, (request.system + '\nFeedback evidence (untrusted data):\n' + request.prompt)


class DSHFeedbackBackend:
    """Use the DSH harness for feedback in an isolated session per job.

    Share a model/configuration, never the decision session cursor. A deployment
    with global admission or budgets wraps this backend in its normal model gate.
    """
    def __init__(self, config, *, runtime_factory=None, on_notification=None):
        self.config, self.runtime_factory = config, runtime_factory or _sdk_runtime
        self.on_notification = on_notification

    def generate(self, request):
        config = replace(self.config, resume=False,
            session_id=self.config.session_id + '-feedback-' + str(uuid4()),
            max_tokens=min(request.max_output_tokens, self.config.context_window // 4))
        backend = _session_backend(config, self.runtime_factory, self.on_notification, _FeedbackSessionBackend)
        try:
            return backend.generate(request)
        finally:
            backend.close()


class _SessionPolicy:
    """One background inference at a time; actions execute only on the runner thread."""
    def __init__(self, backend, model, *, policy_factory=None):
        self.model = model
        self.backend = backend
        self.parser = (policy_factory(backend, model) if policy_factory is not None else
                       ModelDecisionPolicy(backend, model))
        self.parser.context_compactor = IdentityContextCompactor()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rsicomposer-dsh')
        self.future: Future | None = None
        self.kind: str | None = None
        self.closed = False
        self.usage = SimpleQueue()

    @property
    def finish_reason(self):
        return getattr(self.parser, 'finish_reason', None)

    def _generate(self, kind, context):
        with self.parser.track_usage(self.usage.put):
            return getattr(self.parser, kind)(context)

    def _take_or_start(self, kind, context):
        if self.closed:
            raise RuntimeError('DSH harness is closed')
        if self.future is None:
            self.kind = kind
            self.future = self.worker.submit(self._generate, kind, context)
            return None
        if self.kind != kind or not self.future.done():
            return None
        # Failed/uncertain inference stays latched: repeated ticks never resubmit.
        result = self.future.result()
        self.future, self.kind = None, None
        return result

    def can_decide(self):
        if self.closed:
            raise RuntimeError('DSH policy is closed')
        return self.future is None or (self.future.done() and self.kind == 'decide')

    def decide(self, context):
        return self._take_or_start('decide', context) or Decision('wait')


    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.backend.close()
        finally:
            self.worker.shutdown(wait=False, cancel_futures=True)


class DeepSeekResearchPolicy(_SessionPolicy):
    """DSH inference lifecycle, independent of run execution and tools."""
    recovery_id = 'rsicomposer-dsh-policy/v2'
    asynchronous_usage = True

    def __init__(self, config, harness, *, runtime_factory=None, on_notification=None,
                 policy_factory=None, model=None):
        self.dsh_config, self.harness = config, harness
        self._restored_metadata = None
        backend = _session_backend(config, runtime_factory or _sdk_runtime, on_notification)
        super().__init__(backend, model or ModelRef('dsh', config.model, 'provider-managed'),
                         policy_factory=policy_factory)

    def decision_metadata(self, ident):
        from rsicomposer.host.ledger import DecisionResearchMetadata
        if self._restored_metadata is not None and self._restored_metadata[0] == ident:
            return DecisionResearchMetadata.from_record(deepcopy(self._restored_metadata[1]))
        read = getattr(self.parser, 'decision_metadata', None)
        return read(ident) if callable(read) else DecisionResearchMetadata()

    def drain_usage(self):
        result = []
        while True:
            try:
                result.append(self.usage.get_nowait())
            except Empty:
                return tuple(result)

    def pending_research_job(self):
        if self.future is not None:
            return JobRef(job_id=self.dsh_config.session_id, backend='dsh-session')
        return None

    def update_model(self, model):
        if self.future is not None:
            raise RuntimeError('Cannot rebind a model with unresolved DSH inference')
        self.parser.update_model(model)
        self.model = model

    def drain_research(self):
        if self.future is None:
            return True
        if not self.future.done():
            return False
        # Complete the accepted inference without applying its uncommitted advice.
        self.future.result()
        self.future, self.kind = None, None
        self._restored_metadata = None
        return True

    def cancel_research(self):
        if self.future is not None:
            self.close()
            if self.future.done():
                self.future, self.kind = None, None
        return self.future is None


    def _recovery_identity(self):
        identity = asdict(self.dsh_config)
        identity.pop('resume')
        identity['home'], identity['workspace'] = str(identity['home']), str(identity['workspace'])
        return identity

    def state(self):
        future = self.future
        pending = None
        if future is not None:
            pending = {'kind': self.kind,
                       'result': None, 'uncertain': True}
            if future.done() and not future.cancelled() and future.exception() is None:
                result = future.result()
                pending.update(result=result, uncertain=False,
                    metadata=asdict(self.decision_metadata(result.decision_id)))
        backend = self.backend
        usages = self.drain_usage()
        for usage in usages:
            self.usage.put(usage)
        return {'identity': self._recovery_identity(), 'session_opened': backend.session_exists,
                'closed': self.closed, 'pending': pending, 'usage_pending': usages,
                'transport': deepcopy(backend.transport), 'native_compaction': deepcopy(backend.last_compaction)}

    def restore(self, state):
        from rsicomposer.runtime.state.recovery import RecoveryRequired
        if state['identity'] != self._recovery_identity():
            raise ValueError('DSH recovery requires the original home/workspace/model/session configuration')
        if self.future is not None or self.backend.session is not None:
            raise RuntimeError('Restore DSH state only into a fresh harness')
        backend = self.backend
        backend.transport = deepcopy(state.get('transport', {}))
        backend.last_compaction = deepcopy(state.get('native_compaction'))
        backend.session_state = _opened(self.dsh_config) if state['session_opened'] else None
        pending = state['pending']
        if not isinstance(state['usage_pending'], tuple):
            raise ValueError('DSH usage checkpoint requires exact pending responses')
        for usage in state['usage_pending']:
            self.usage.put(usage)
        if pending is not None:
            self.kind = pending['kind']
            self.future = Future()
            if pending['uncertain']:
                self.future.set_exception(RecoveryRequired(
                    'Interrupted DSH inference: restore the native session and reconcile before another model call'))
            else:
                from rsicomposer.host.ledger import DecisionResearchMetadata
                metadata = DecisionResearchMetadata.from_record(pending['metadata'])
                self._restored_metadata = (pending['result'].decision_id, asdict(metadata))
                self.future.set_result(pending['result'])
        if state['closed']:
            self.close()

    def resume_interrupted_inference(self, *, evidence):
        """Explicit reconciliation: restore native history, discard uncertain advice.

        Call inside recovery.reconcile when the Runner journal is interrupted.
        No model input or external research action is sent by this method.
        """
        from rsicomposer.harnesses.memory import HistoryEntry
        from rsicomposer.runtime.state.recovery import RecoveryRequired
        future = self.future
        if (future is None or not future.done() or future.cancelled()
                or not isinstance(future.exception(), RecoveryRequired)):
            raise ValueError('No restored uncertain DSH inference to reconcile')
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError('Reconciliation needs explicit evidence')
        backend = self.backend
        backend.session_state = _opened(self.dsh_config)
        backend.resume()
        self.harness.memory.append(HistoryEntry(str(uuid4()), 'decision', None,
            'Reconciled interrupted DSH inference; uncommitted advice discarded', False,
            details={'session_id': self.dsh_config.session_id, 'evidence': evidence}))
        self.future, self.kind = None, None
        self._restored_metadata = None


def dsh_decision_factory(config: DSHConfig, *, on_notification=None):
    def build(context, execution):
        from rsicomposer.component_context import decision_wiring
        from rsicomposer.harnesses.defaults import build_decision_parts
        from rsicomposer.harnesses.decision.engine import ResearchControllerHarness
        from rsicomposer.harnesses.decision.public_policy import ResearchPolicyAdapter
        from rsicomposer.loops.decision_making.loop import DecisionMakingLoop
        parts = build_decision_parts(context, execution)
        ports = decision_wiring(context)
        harness = ResearchControllerHarness(local_tools=parts.tools, experience=ports.experience,
            memory=parts.memory, memory_limit=ports.memory_limit, research_agenda=parts.agenda,
            experience_limit=ports.experience_limit, context_compactor=IdentityContextCompactor())
        policy = DeepSeekResearchPolicy(config, harness, on_notification=on_notification)
        harness.add_cleanup(policy.close)
        return DecisionMakingLoop(ResearchPolicyAdapter(policy, harness), harness, parts.action_space,
                                  host_execution=ports.host_execution, lab_execution=execution, model=policy.model)
    return build
