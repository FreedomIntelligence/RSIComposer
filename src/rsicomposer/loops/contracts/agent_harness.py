"""Agent harness port: how a model-backed agent runs, independent of what it decides.

An agent harness owns one agent's conversation: its session history, context
management (such as compaction) and any tools of its own. It reaches its model
only through the AgentModel the host hands it, so every model call is admitted
and accounted by the host. What the agent sees and may do in the RSI system
(the decision protocol, Lab operations) stays with the component that opens
the session: a Controller's ControllerHarness, or a method's own code.

tool_trust declares the most a harness's own tools can reach:
  none       no tools; the agent only reads and writes text
  sandboxed  tools confined by an isolation provider
  host       tools with host access (for example reading any file)
A component accepts a harness only when its configuration trusts that level;
`none` is always accepted.
"""
from dataclasses import dataclass
from typing import Protocol

from .model_service import GenerationRequest, GenerationResponse, ModelRef

TOOL_TRUST = ('none', 'sandboxed', 'host')


@dataclass(frozen=True)
class AgentTurn:
    """One completed turn: the agent's reply and what the turn cost.

    finish_reason is 'stop' for a complete reply and 'length' when the reply hit
    its output limit; a harness raises instead of returning a failed turn.
    input_tokens and output_tokens describe the turn's last model call when the
    provider reported them. compacted is True when the harness compacted the
    session history during this turn.
    """
    text: str
    finish_reason: str = 'stop'
    input_tokens: int | None = None
    output_tokens: int | None = None
    compacted: bool = False

    def __post_init__(self):
        if not isinstance(self.text, str):
            raise TypeError('An agent turn needs reply text')
        if self.finish_reason not in ('stop', 'length'):
            raise ValueError("finish_reason must be 'stop' or 'length'")
        for value in (self.input_tokens, self.output_tokens):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError('Token counts must be nonnegative integers or unknown')
        if type(self.compacted) is not bool:
            raise TypeError('compacted must be a boolean')


class AgentModel(Protocol):
    """The one model a host lets an agent harness use.

    In-process harnesses call generate(); a harness that runs in another process
    calls endpoint() for an OpenAI-compatible Chat Completions address
    ({'base_url', 'api_key', 'model'}). Both paths are admitted and accounted by
    the host; endpoint values are ephemeral credentials and must not be stored.
    """
    role: str
    ref: ModelRef

    def generate(self, request: GenerationRequest) -> GenerationResponse: ...
    def endpoint(self) -> dict: ...


class AgentSession(Protocol):
    def run(self, message: str) -> AgentTurn: ...
    def state(self) -> dict: ...
    def close(self) -> None: ...


class AgentHarness(Protocol):
    """A registered `agent_harness` component; factories receive (context, config).

    open() starts a session, or resumes one from a previous session's state();
    state() is native JSON, so a durable component checkpoints it with its own state.
    """
    tool_trust: str

    def open(self, model: AgentModel, *, system: str, session_id: str,
             state: dict | None = None) -> AgentSession: ...
