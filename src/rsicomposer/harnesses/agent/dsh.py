"""DeepSeek Harness (DSH) as an agent harness: a native DSH session with DSH's own compaction.

Requires the optional dependency `pip install ".[dsh]"`. The session runs in the DSH
SDK runtime process and reaches its model through the AgentModel endpoint, so the
host admits and accounts each request. DSH's shell and file tools are disabled
(dsh.patch.yml): they can read any file on the host, so this harness declares
tool_trust "none". Session files live under the run's data directory, which lets a
resumed run continue the same DSH session.
"""
import json
import tempfile
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from rsicomposer.loops.contracts.agent_harness import AgentTurn
from rsicomposer.loops.contracts.options import reject_unknown_options

_STATE_VERSION = 1
_KEY_ENV = 'RSICOMPOSER_DSH_API_KEY'


@dataclass(frozen=True)
class DSHRuntimeSpec:
    """Everything one DSH SDK runtime needs; credentials travel as values, never in files."""
    home: Path
    workspace: Path
    model: str
    base_url: str | None
    api_key: str | None
    api_key_env: str
    provider: str  # 'openai-completions' (any OpenAI-compatible endpoint) or 'deepseek-official'
    context_window: int
    max_tokens: int
    trigger_tokens: int
    target_tokens: int
    summary_tokens: int
    system: str | None = None


def runtime_patch(spec):
    """Write the per-runtime DSH patch (routing, compaction, persona); return (route, path).

    A row patch replaces its entire config. The exact routed model is declared so the
    adapter's advisory catalog cannot silently override the context window.
    """
    route = 'rsicomposer-local' if spec.provider == 'openai-completions' else spec.provider
    rows = [{'id': 'compaction-basic', 'config': {
        'thresholdRatio': spec.trigger_tokens / spec.context_window,
        'headroomTokens': 0, 'retainTokens': spec.target_tokens - spec.summary_tokens,
        'maxTokens': spec.summary_tokens,
    }}]
    if spec.system is not None:
        rows.append({'id': 'system-prompt', 'config': {'personaPrefix': spec.system}})
    if spec.provider == 'openai-completions':
        rows += [{'id': 'llm-deepseek', 'disabled': True}, {'insert': [{
            'id': 'rsicomposer-llm-pi-ai', 'name': '@deepseek-ai/dsh-llm-pi-ai',
            'config': {'providers': {route: {
                'api': 'openai-completions', 'baseURL': spec.base_url,
                'apiKeyEnv': spec.api_key_env,
                'models': [{'id': spec.model, 'contextWindow': spec.context_window,
                            'maxTokens': spec.max_tokens}],
                'compat': {'maxTokensField': 'max_tokens'},
                'retryPolicy': {'mode': 'normal', 'maxRetries': 0},
            }}},
        }]}]
    else:
        rows.append({'id': 'llm-deepseek', 'config': {
            'apiKeyEnv': spec.api_key_env, 'defaultContextWindow': spec.context_window,
            'models': [{'id': spec.model, 'contextWindow': spec.context_window}],
        }})
    from rsicomposer.runtime.storage.files import atomic_write
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()
    path = spec.home / 'rsicomposer' / (sha256(payload).hexdigest() + '.patch.yml')
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, payload)
    return route, str(path)


def sdk_runtime(spec):
    """Start one DSH SDK runtime (sdk-minimal profile, tools disabled)."""
    try:
        from deepseek_harness import DeepSeekHarness
    except ImportError as exc:
        raise ImportError('Install RSIComposer with the optional dependency: pip install ".[dsh]"') from exc
    route, patch = runtime_patch(spec)
    env = {'DSH_CONTEXT_WINDOW': str(spec.context_window)}
    if spec.api_key is not None:
        env[spec.api_key_env] = spec.api_key
    return DeepSeekHarness(
        dsh_home=str(spec.home), cwd=str(spec.workspace), profile='sdk-minimal',
        provider=route, model=spec.model, base_url=spec.base_url,
        api_key=spec.api_key, max_tokens=spec.max_tokens,
        patches=(str(Path(__file__).with_name('dsh.patch.yml')), patch),
        env=env, request_timeout_seconds=30, initialize_timeout_seconds=30,
        shutdown_timeout_seconds=2,
    )


def turn_from_result(result):
    """An AgentTurn from a completed DSH run result; raise on anything else."""
    if result.finish_reason != 'completed':
        raise RuntimeError(f'DSH turn did not complete: {result.finish_reason!r}')
    events = getattr(result, 'events', ())
    messages = [event for event in events if event.get('type') == 'assistant/message']
    usage = messages[-1].get('data', {}).get('usage', {}) if messages else {}
    total, output = usage.get('totalTokens'), usage.get('outputTokens')
    measured = (total - output if type(total) is int and type(output) is int and total >= output >= 0 else None)
    compacted = any(event.get('type') == 'compaction/summary' for event in events)
    return AgentTurn(result.final_response or '', 'stop', measured,
                     output if type(output) is int and output >= 0 else None, compacted)


def validate_config(config):
    """DSH harness options; returns them with defaults filled in."""
    reject_unknown_options(config, {'context_window', 'max_output_tokens', 'compact_tokens', 'retain_tokens',
                                    'summary_tokens'}, 'the dsh agent harness config')
    values = {}
    for key, default in (('context_window', 131072), ('max_output_tokens', 8192)):
        values[key] = config.get(key, default)
        if type(values[key]) is not int or values[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    window, output = values['context_window'], values['max_output_tokens']
    if window < 4096 or output > window // 4:
        raise ValueError('context_window must be at least 4096 and max_output_tokens at most a quarter of it')
    compact = config.get('compact_tokens', int(0.75 * (window - output)))
    summary = config.get('summary_tokens', 4096)
    retain = config.get('retain_tokens', compact // 3)
    for key, value in (('compact_tokens', compact), ('summary_tokens', summary), ('retain_tokens', retain)):
        if type(value) is not int or value < 1:
            raise ValueError(f'{key} must be a positive integer')
    if compact + output > window:
        raise ValueError('compact_tokens must leave room for max_output_tokens in context_window')
    if not summary + retain < compact:
        raise ValueError('summary_tokens plus retain_tokens must be less than compact_tokens')
    return {'context_window': window, 'max_output_tokens': output, 'compact_tokens': compact,
            'retain_tokens': retain, 'summary_tokens': summary}


class DSHAgentHarness:
    tool_trust = 'none'

    def __init__(self, context, config, *, runtime_factory=None):
        self.config = validate_config(config)
        root = getattr(context, 'data_dir', None)
        self.root = (Path(root) / 'agent_harness' / 'dsh' if root is not None
                     else Path(tempfile.mkdtemp(prefix='rsicomposer-dsh-')))
        self.durable = root is not None
        self.runtime_factory = runtime_factory or sdk_runtime

    def open(self, model, *, system, session_id, state=None):
        if not isinstance(system, str) or not isinstance(session_id, str) or not session_id:
            raise ValueError('A session needs system text and a session_id')
        if state is not None and (not isinstance(state, dict) or state.get('version') != _STATE_VERSION
                                  or state.get('session_id') != session_id):
            raise ValueError('DSH session state does not belong to this session')
        if state is not None and state['opened'] and not self.durable:
            raise ValueError('A DSH session without a run data directory cannot be resumed')
        endpoint = model.endpoint()
        home = self.root / sha256(session_id.encode()).hexdigest()[:32]
        (home / 'workspace').mkdir(parents=True, exist_ok=True)
        config = self.config
        spec = DSHRuntimeSpec(home=home, workspace=home / 'workspace', model=endpoint['model'],
                              base_url=endpoint['base_url'], api_key=endpoint['api_key'], api_key_env=_KEY_ENV,
                              provider='openai-completions', context_window=config['context_window'],
                              max_tokens=config['max_output_tokens'], trigger_tokens=config['compact_tokens'],
                              target_tokens=config['retain_tokens'] + config['summary_tokens'],
                              summary_tokens=config['summary_tokens'], system=system)
        return DSHSession(self.runtime_factory(spec), session_id, opened=bool(state and state['opened']))


class DSHSession:
    """One DSH session, started or resumed on construction; the runtime owns its history."""

    def __init__(self, runtime, session_id, *, opened=False, on_notification=None):
        self.runtime, self.session_id, self.on_notification = runtime, session_id, on_notification
        try:
            self._session = (runtime.resume_session if opened else runtime.start_session)(session_id)
        except BaseException:
            runtime.close()
            raise

    def run(self, message):
        if not isinstance(message, str) or not message:
            raise ValueError('An agent turn needs a nonempty message')
        return turn_from_result(self._session.run(message, on_notification=self.on_notification))

    def state(self):
        return {'version': _STATE_VERSION, 'session_id': self.session_id, 'opened': True}

    def close(self):
        self.runtime.close()
