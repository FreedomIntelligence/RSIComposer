"""The built-in agent harness: an in-process conversation with summary compaction.

The session keeps its messages in its own state and sends the whole history with
every turn through AgentModel.generate, so each call is an ordinary host model call.
When the next request would exceed compact_tokens, the earlier turns are replaced by
a summary the same model writes (one more accounted call); the most recent
keep_turns turns stay verbatim. It has no tools.
"""
import json
import math

from rsicomposer.loops.contracts.agent_harness import AgentTurn
from rsicomposer.loops.contracts.model_service import GenerationRequest
from rsicomposer.loops.contracts.options import reject_unknown_options

_STATE_VERSION = 1
_SUMMARY_TASK = (
    'Summarize the conversation below for your own later use. Keep every fact, number, '
    'decision, result and open question needed to continue the work; drop repetition and '
    'pleasantries. Write plain text.')


def _positive(config, key, default):
    value = config.get(key, default)
    if type(value) is not int or value < 1:
        raise ValueError(f'{key} must be a positive integer')
    return value


def validate_config(config):
    """Native harness options; returns them with defaults filled in."""
    reject_unknown_options(config, {'context_window', 'max_output_tokens', 'temperature', 'compact_tokens',
                                    'keep_turns', 'summary_tokens'}, 'the native agent harness config')
    window = _positive(config, 'context_window', 131072)
    output = _positive(config, 'max_output_tokens', 8192)
    if output > window // 2:
        raise ValueError('max_output_tokens must be at most half of context_window')
    compact = _positive(config, 'compact_tokens', int(0.75 * (window - output)))
    if compact > window - output:
        raise ValueError('compact_tokens must leave room for max_output_tokens in context_window')
    summary = _positive(config, 'summary_tokens', 4096)
    if summary >= compact // 2:
        raise ValueError('summary_tokens must be less than half of compact_tokens')
    keep = config.get('keep_turns', 2)
    if type(keep) is not int or keep < 0:
        raise ValueError('keep_turns must be a nonnegative integer')
    temperature = config.get('temperature')
    if temperature is not None and (type(temperature) not in (int, float) or not math.isfinite(temperature)
                                    or not 0 <= temperature <= 2):
        raise ValueError('temperature must be a number from 0 through 2')
    return {'context_window': window, 'max_output_tokens': output, 'compact_tokens': compact,
            'summary_tokens': summary, 'keep_turns': keep, 'temperature': temperature}


def _estimate(text):
    # Conservative without a tokenizer: at least one token per three UTF-8 bytes.
    return -(-len(text.encode('utf-8')) // 3)


class NativeAgentHarness:
    tool_trust = 'none'

    def __init__(self, context, config):
        self.config = validate_config(config)

    def open(self, model, *, system, session_id, state=None):
        if not isinstance(system, str) or not isinstance(session_id, str) or not session_id:
            raise ValueError('A session needs system text and a session_id')
        return _NativeSession(self.config, model, system, session_id, state)


class _NativeSession:
    def __init__(self, config, model, system, session_id, state):
        self.config, self.model, self.system = config, model, system
        if state is None:
            state = {'version': _STATE_VERSION, 'session_id': session_id, 'summary': None,
                     'messages': [], 'known_tokens': None}
        elif (not isinstance(state, dict) or state.get('version') != _STATE_VERSION
              or state.get('session_id') != session_id):
            raise ValueError('Native session state does not belong to this session')
        self._state = json.loads(json.dumps(state, allow_nan=False))

    def state(self):
        return json.loads(json.dumps(self._state, allow_nan=False))

    def close(self):
        pass

    def _system(self):
        summary = self._state['summary']
        if summary is None:
            return self.system
        return f'{self.system}\n\n<earlier_conversation_summary>\n{summary}\n</earlier_conversation_summary>'

    def _size(self, messages):
        """Input tokens of a request: provider counts for the known prefix, estimates for the rest."""
        known = self._state['known_tokens']
        if known is not None and messages[:len(self._state['messages'])] == self._state['messages']:
            extra = messages[len(self._state['messages']):]
            return known + sum(_estimate(m['content']) for m in extra)
        return _estimate(self._system()) + sum(_estimate(m['content']) for m in messages)

    def _call(self, system, messages, max_output_tokens):
        request = GenerationRequest(self.model.role, self.model.ref, '',
                                    messages=tuple([{'role': 'system', 'content': system}, *messages]),
                                    max_output_tokens=max_output_tokens, temperature=self.config['temperature'])
        return self.model.generate(request)

    def _compact(self):
        """Replace all but the last keep_turns turns with a summary; False when nothing is older."""
        keep = 2 * self.config['keep_turns']
        messages = self._state['messages']
        older, recent = (messages[:-keep], messages[-keep:]) if keep else (messages, [])
        if not older:
            return False
        transcript = '\n\n'.join(f'[{m["role"]}]\n{m["content"]}' for m in older)
        if self._state['summary'] is not None:
            transcript = f'[earlier summary]\n{self._state["summary"]}\n\n{transcript}'
        response = self._call(_SUMMARY_TASK, [{'role': 'user', 'content': transcript}],
                              self.config['summary_tokens'])
        if not response.text.strip():
            raise RuntimeError('The model wrote an empty conversation summary')
        self._state.update(summary=response.text.strip(), messages=recent, known_tokens=None)
        return True

    def run(self, message):
        if not isinstance(message, str) or not message:
            raise ValueError('An agent turn needs a nonempty message')
        pending = [*self._state['messages'], {'role': 'user', 'content': message}]
        compacted = False
        if self._size(pending) > self.config['compact_tokens']:
            compacted = self._compact()
            pending = [*self._state['messages'], {'role': 'user', 'content': message}]
        if self._size(pending) + self.config['max_output_tokens'] > self.config['context_window']:
            raise ValueError('The message does not fit the context window even after compaction')
        response = self._call(self._system(), pending, self.config['max_output_tokens'])
        usage = response.usage
        reply = {'role': 'assistant', 'content': response.text}
        known = (usage.input_tokens + usage.output_tokens if usage is not None
                 and usage.input_tokens is not None and usage.output_tokens is not None else None)
        self._state.update(messages=[*pending, reply], known_tokens=known)
        return AgentTurn(response.text, 'length' if response.finish_reason == 'length' else 'stop',
                         usage.input_tokens if usage else None, usage.output_tokens if usage else None, compacted)
