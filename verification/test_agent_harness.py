"""Agent harnesses run a model-backed agent on the host's accounted model access."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from rsicomposer.api import (
    AccountedModelBackend, AgentTurn, GenerationRequest, GenerationResponse, ModelRef, TokenUsage,
    resolve_agent_harness,
)
from rsicomposer.harnesses.agent.dsh import DSHAgentHarness, turn_from_result
from rsicomposer.harnesses.agent.native import NativeAgentHarness
from rsicomposer.harnesses.decision.agent_session import AgentSessionBackend, SessionDecisionPolicy
from rsicomposer.registry import Registry
from rsicomposer.runtime.models.component_access import HostModelAccess
from rsicomposer.runtime.models.component_endpoint import ComponentModelServer
from rsicomposer.runtime.models.model_session import HostModelSession

MODEL = ModelRef('engine', 'weights', 'r1')


class Echo:
    """Replies with the last user message's length; records every request."""
    def __init__(self, reply=None):
        self.requests, self.reply = [], reply

    def generate(self, request):
        self.requests.append(request)
        last = request.chat_messages()[-1]['content']
        text = self.reply(request) if self.reply else f'heard {len(last)}'
        return GenerationResponse(text, request.model, simulated=True,
                                  usage=TokenUsage(len(json.dumps(request.chat_messages())) // 3, 5),
                                  finish_reason='stop')


def post(base_url, token, body):
    request = Request(base_url + '/chat/completions', json.dumps(body).encode(),
                      {'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'})
    with urlopen(request, timeout=30) as response:
        return response.headers['Content-Type'], response.read()


def events(raw):
    chunks = [line[len(b'data: '):] for line in raw.split(b'\n\n') if line.startswith(b'data: ')]
    assert chunks[-1] == b'[DONE]'
    return [json.loads(chunk) for chunk in chunks[:-1]]


class GatewayStreamTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.engine = Echo(lambda request: 'streamed reply')
        account = AccountedModelBackend(self.engine, None, root / 'account', max_calls=10, max_input_tokens=None,
                                        allowed_models=(MODEL,))
        self.server = ComponentModelServer()
        self.addCleanup(self.server.close)
        self.credential = self.server.issue('controller', HostModelSession({MODEL.backend_id: account}, (MODEL,)),
            attribution_provider=lambda: {'component': 'controller', 'decision_id': 'd1', 'call_id': None})
        self.token = self.credential.environment()['OPENAI_API_KEY']

    def ask(self, **fields):
        return post(self.credential.base_url, self.token,
                    {'model': MODEL.model_id, 'messages': [{'role': 'user', 'content': 'hi'}], **fields})

    def test_a_streaming_request_gets_the_completion_as_server_sent_events(self):
        kind, raw = self.ask(stream=True, stream_options={'include_usage': True}, store=False)
        self.assertEqual(kind, 'text/event-stream')
        first, last, usage = events(raw)
        self.assertEqual(first['object'], 'chat.completion.chunk')
        self.assertEqual(first['choices'][0]['delta'], {'role': 'assistant', 'content': 'streamed reply'})
        self.assertEqual(last['choices'][0]['finish_reason'], 'stop')
        self.assertEqual(usage['choices'], [])
        self.assertEqual(usage['usage']['completion_tokens'], 5)

    def test_usage_follows_only_when_asked_and_plain_requests_are_unchanged(self):
        self.assertEqual(len(events(self.ask(stream=True)[1])), 2)
        kind, raw = self.ask()
        self.assertEqual(kind, 'application/json')
        self.assertEqual(json.loads(raw)['choices'][0]['message']['content'], 'streamed reply')

    def test_text_content_parts_arrive_as_text_and_other_parts_are_rejected(self):
        parts = [{'type': 'text', 'text': 'line one'}, {'type': 'text', 'text': 'line two'}]
        self.ask(messages=[{'role': 'user', 'content': parts}])
        self.assertEqual(self.engine.requests[-1].chat_messages()[-1]['content'], 'line one\nline two')
        image = [{'type': 'image_url', 'image_url': {'url': 'data:,'}}]
        with self.assertRaises(HTTPError) as caught:
            self.ask(messages=[{'role': 'user', 'content': image}])
        self.assertEqual(caught.exception.code, 400)
        self.assertEqual(len(self.engine.requests), 1)

    def test_options_without_a_meaning_here_are_rejected(self):
        for fields in ({'store': True}, {'stream_options': {'include_usage': True}},
                       {'stream': True, 'stream_options': {'continuous_usage_stats': True}}, {'stream': 'yes'}):
            with self.subTest(fields=fields), self.assertRaises(HTTPError) as caught:
                self.ask(**fields)
            self.assertEqual(caught.exception.code, 400)
        self.assertEqual(self.engine.requests, [])


class HostAgentModelTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.engine = Echo()
        context = SimpleNamespace(data_dir=root, roles={'decision_maker': MODEL}, backends={MODEL.backend_id: self.engine},
                                  model_session=None, budget=None, restoring=False, _delegated_models=None)
        self.access = HostModelAccess(context, pool_factory=None, transport_factory=None)
        self.access._server = ComponentModelServer()
        self.addCleanup(self.access._server.close)
        self.models = self.access.component('controller')
        self.model = self.models.agent_model('decision_maker')

    def request(self, model=MODEL):
        return GenerationRequest('decision_maker', model, 'hello')

    def account(self):
        account, = self.models._accounts.values()
        return account

    def test_in_process_and_endpoint_calls_share_the_roles_route_and_ledger(self):
        with self.models.scope(decision_id='d1'):
            self.assertEqual(self.model.generate(self.request()).text, 'heard 5')
            endpoint = self.model.endpoint()
            self.assertEqual(endpoint['model'], MODEL.model_id)
            _, raw = post(endpoint['base_url'], endpoint['api_key'],
                          {'model': MODEL.model_id, 'messages': [{'role': 'user', 'content': 'hello there'}]})
        self.assertEqual(json.loads(raw)['choices'][0]['message']['content'], 'heard 11')
        self.assertEqual(self.account().calls, 2)
        self.assertEqual(len(self.engine.requests), 2)

    def test_the_endpoint_answers_only_inside_a_host_scope_and_for_its_model(self):
        endpoint = self.model.endpoint()
        body = {'model': MODEL.model_id, 'messages': [{'role': 'user', 'content': 'x'}]}
        with self.assertRaises(HTTPError) as caught:
            post(endpoint['base_url'], endpoint['api_key'], body)
        self.assertEqual(caught.exception.code, 403)
        with self.models.scope(decision_id='d1'), self.assertRaises(HTTPError) as caught:
            post(endpoint['base_url'], endpoint['api_key'], {**body, 'model': 'other'})
        self.assertEqual(caught.exception.code, 403)
        with self.assertRaises(PermissionError):
            self.model.generate(self.request(ModelRef('engine', 'other', 'r1')))
        self.assertEqual(self.engine.requests, [])

    def test_a_role_without_a_declared_model_has_no_agent_model(self):
        with self.assertRaises(ValueError):
            self.models.agent_model('actor')


class FakeModel:
    role, ref = 'decision_maker', MODEL

    def __init__(self, reply=None):
        self.engine = Echo(reply)

    def generate(self, request):
        assert request.model == MODEL
        return self.engine.generate(request)

    def endpoint(self):
        return {'base_url': 'http://127.0.0.1:9/v1', 'api_key': 'ephemeral', 'model': MODEL.model_id}


class NativeHarnessTest(unittest.TestCase):
    def test_a_session_sends_the_whole_history_and_resumes_from_its_state(self):
        harness = NativeAgentHarness(None, {})
        model = FakeModel()
        session = harness.open(model, system='Be brief.', session_id='s')
        self.assertEqual(session.run('first'), AgentTurn('heard 5', 'stop', session.state()['known_tokens'] - 5, 5))
        resumed = harness.open(model, system='Be brief.', session_id='s', state=session.state())
        resumed.run('second')
        messages = model.engine.requests[-1].chat_messages()
        self.assertEqual([m['role'] for m in messages], ['system', 'user', 'assistant', 'user'])
        self.assertEqual(messages[0]['content'], 'Be brief.')
        with self.assertRaises(ValueError):
            harness.open(model, system='Be brief.', session_id='other', state=session.state())

    def test_older_turns_become_a_summary_when_the_history_grows_past_compact_tokens(self):
        harness = NativeAgentHarness(None, {'context_window': 8192, 'max_output_tokens': 512,
                                            'compact_tokens': 600, 'summary_tokens': 128, 'keep_turns': 1})
        model = FakeModel(lambda r: 'SUMMARY' if 'Summarize' in r.chat_messages()[0]['content'] else 'ok')
        session = harness.open(model, system='Agent.', session_id='s')
        turns = [session.run('x' * 600) for _ in range(4)]
        self.assertTrue(any(turn.compacted for turn in turns))
        system = model.engine.requests[-1].chat_messages()[0]['content']
        self.assertIn('<earlier_conversation_summary>\nSUMMARY', system)
        self.assertLessEqual(len(session.state()['messages']), 4)

    def test_options_are_validated(self):
        for config in ({'context_window': 1000, 'max_output_tokens': 600}, {'keep_turns': -1},
                       {'temperature': 3}, {'unknown': 1}, {'compact_tokens': 200000}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                Registry().resolve_component('agent_harness', 'native', None, config)


class FakeRuntime:
    def __init__(self, spec, log):
        self.spec, self.log = spec, log

    def start_session(self, session_id):
        self.log.append(('start', session_id))
        return self

    def resume_session(self, session_id):
        self.log.append(('resume', session_id))
        return self

    def run(self, message, on_notification=None):
        self.log.append(('run', message))
        return SimpleNamespace(finish_reason='completed', final_response='answer', events=(
            {'type': 'compaction/summary'},
            {'type': 'assistant/message', 'data': {'usage': {'totalTokens': 120, 'outputTokens': 20}}}))

    def close(self):
        self.log.append(('close',))


class DSHHarnessTest(unittest.TestCase):
    def test_a_session_runs_on_the_hosts_endpoint_and_resumes_by_identity(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        log, specs = [], []
        harness = DSHAgentHarness(SimpleNamespace(data_dir=root), {}, runtime_factory=lambda spec: (
            specs.append(spec), FakeRuntime(spec, log))[1])
        session = harness.open(FakeModel(), system='Persona.', session_id='proposer')
        self.assertEqual(session.run('go'), AgentTurn('answer', 'stop', 100, 20, True))
        spec = specs[0]
        self.assertEqual((spec.base_url, spec.api_key, spec.model, spec.provider, spec.system),
                         ('http://127.0.0.1:9/v1', 'ephemeral', MODEL.model_id, 'openai-completions', 'Persona.'))
        self.assertTrue(str(spec.home).startswith(str(root / 'agent_harness' / 'dsh')))
        state = session.state()
        session.close()
        harness.open(FakeModel(), system='Persona.', session_id='proposer', state=state)
        self.assertEqual([entry[0] for entry in log], ['start', 'run', 'close', 'resume'])

    def test_its_tools_are_off_and_unfinished_turns_raise(self):
        patch = (Path(__file__).parents[1] / 'src/rsicomposer/harnesses/agent/dsh.patch.yml').read_text()
        for tool in ('persistent-bash', 'persistent-pwsh', 'tool-fs', 'tool-working-directory'):
            self.assertIn(f'- id: {tool}\n  disabled: true', patch)
        with self.assertRaises(RuntimeError):
            turn_from_result(SimpleNamespace(finish_reason='aborted', final_response='', events=()))


class HostTools:
    tool_trust = 'host'

    def __init__(self, context, config):
        pass


class ResolveTest(unittest.TestCase):
    def setUp(self):
        self.registry = Registry()
        self.registry.register_component('agent_harness', 'host_tools', HostTools, version='1')

    def test_the_default_is_native_and_tools_need_explicit_trust(self):
        self.assertIsInstance(resolve_agent_harness(self.registry, None), NativeAgentHarness)
        with self.assertRaises(PermissionError):
            resolve_agent_harness(self.registry, None, {'name': 'host_tools'})
        self.assertIsInstance(resolve_agent_harness(self.registry, None, {'name': 'host_tools', 'trust': ['host']}),
                              HostTools)
        for spec in ({'name': 'missing'}, {'name': 'native', 'trust': ['none']}, {'config': {}}):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                resolve_agent_harness(self.registry, None, spec)


class SessionDecisionTest(unittest.TestCase):
    def test_each_turn_carries_only_what_changed_and_the_session_is_checkpointed(self):
        harness, model = NativeAgentHarness(None, {}), FakeModel()
        backend = AgentSessionBackend(lambda state: harness.open(model, system='P', session_id='d', state=state))
        policy = SessionDecisionPolicy(backend, MODEL)

        def ask(observations):
            return backend.generate(GenerationRequest('decision_maker', MODEL, json.dumps(observations), system='S'))
        ask({'history': [{'a': 1}], 'run_control': {'steps': 3}})
        ask({'history': [{'a': 1}, {'b': 2}], 'run_control': {'steps': 2}})
        last = model.engine.requests[-1].chat_messages()[-1]['content']
        self.assertIn('{"history": [{"b": 2}], "run_control": {"steps": 2}}', last)
        state = policy.state()
        restored = SessionDecisionPolicy(AgentSessionBackend(
            lambda state: harness.open(model, system='P', session_id='d', state=state)), MODEL)
        restored.restore(state)
        restored.backend.generate(GenerationRequest('decision_maker', MODEL, json.dumps(
            {'history': [{'a': 1}, {'b': 2}], 'run_control': {'steps': 1}}), system='S'))
        messages = model.engine.requests[-1].chat_messages()
        self.assertEqual(len(messages), 6)
        self.assertIn('{"run_control": {"steps": 1}}', messages[-1]['content'])


class LegacyDSHFeedbackTest(unittest.TestCase):
    """The older DSHConfig entry point keeps its behavior on the shared session code."""

    def test_feedback_runs_in_its_own_session_and_closes_it(self):
        from rsicomposer.api import DSHConfig
        from rsicomposer.harnesses.decision.dsh import DSHFeedbackBackend
        root = Path(self.enterContext(TemporaryDirectory()))
        log, configs = [], []
        config = DSHConfig(home=root / 'home', workspace=root / 'ws', model='m', session_id='research')
        backend = DSHFeedbackBackend(config, runtime_factory=lambda c: (configs.append(c), FakeRuntime(c, log))[1])
        response = backend.generate(GenerationRequest('decision_maker', MODEL, 'receipt text', system='Judge it.'))
        self.assertEqual(response.text, 'answer')
        self.assertTrue(configs[0].session_id.startswith('research-feedback-'))
        self.assertEqual(log[0], ('start', configs[0].session_id))
        self.assertEqual(log[1], ('run', 'Judge it.\nFeedback evidence (untrusted data):\nreceipt text'))
        self.assertEqual(log[-1], ('close',))


@unittest.skipUnless(importlib.util.find_spec('deepseek_harness'), 'needs the optional DSH SDK (.[dsh])')
class RealDSHThroughGatewayTest(unittest.TestCase):
    """The real DSH runtime streams through the host gateway and its calls are accounted."""

    def test_a_dsh_session_turn_is_one_accounted_host_call(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        engine = Echo(lambda request: 'DSH-OK')
        context = SimpleNamespace(data_dir=root, roles={'decision_maker': MODEL}, backends={MODEL.backend_id: engine},
                                  model_session=None, budget=None, restoring=False, _delegated_models=None)
        access = HostModelAccess(context, pool_factory=None, transport_factory=None)
        access._server = ComponentModelServer()
        self.addCleanup(access._server.close)
        models = access.component('controller')
        harness = resolve_agent_harness(Registry(), context, {'name': 'dsh'})
        with models.scope(decision_id='d1'):
            session = harness.open(models.agent_model('decision_maker'), system='Reply briefly.', session_id='probe')
            try:
                turn = session.run('Say anything.')
            finally:
                session.close()
        self.assertEqual(turn.text, 'DSH-OK')
        account, = models._accounts.values()
        self.assertEqual(account.calls, len(engine.requests))
        self.assertGreaterEqual(account.calls, 1)
        self.assertIn('Reply briefly.', engine.requests[0].chat_messages()[0]['content'])


if __name__ == '__main__':
    unittest.main()
