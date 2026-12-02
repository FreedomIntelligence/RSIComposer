"""Inspect serialized requests at the HTTP boundary without connecting to a server."""
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from rsicomposer.api import AccountedModelBackend, BackendBinding, GenerationRequest, ModelRef, build_serving_backend


MODEL = ModelRef('chat', 'test-model', 'pinned')
URL = 'http://provider.invalid/v1'
ACTOR = GenerationRequest('actor', MODEL, 'solve', temperature=0.6, top_p=0.95, seed=0, max_output_tokens=32)
PROPOSER = GenerationRequest('decision_maker', MODEL, 'propose', temperature=0.7, max_output_tokens=64)


def backend(kind, *, thinking=None, options=None):
    binding = BackendBinding('chat', kind, URL, json_mode=False, enable_thinking=thinking,
                             engine_version='0.5.23' if kind == 'sglang' else None)
    return build_serving_backend(binding, models={MODEL: MODEL.model_id}, generation_options=options)


def reply(request, *, timeout):
    if request.full_url == URL.removesuffix('/v1') + '/server_info':
        return BytesIO(b'{"version": "0.5.23"}')
    if request.full_url == URL.removesuffix('/v1') + '/tokenize':
        return BytesIO(b'{"count": 5}')
    if request.full_url != URL + '/chat/completions':
        raise AssertionError(f'Unexpected URL {request.full_url}')
    return BytesIO(b'{"model":"test-model","choices":[{"finish_reason":"stop",'
                   b'"message":{"content":"answer","reasoning":"separate"}}],'
                   b'"usage":{"prompt_tokens":5,"completion_tokens":9}}')


class ThinkingWireTest(unittest.TestCase):
    def test_actor_true_false_then_default_proposer_share_one_adapter(self):
        requests = (replace(ACTOR, enable_thinking=True),
                    replace(ACTOR, enable_thinking=False, temperature=0, top_p=0.8, seed=19, max_output_tokens=47),
                    PROPOSER)
        base = {'model': MODEL.model_id, 'stream': False, 'messages': [{'role': 'user', 'content': 'solve'}]}
        expected = [dict(base, max_tokens=32, temperature=0.6, top_p=0.95, seed=0,
                         chat_template_kwargs={'enable_thinking': True}),
                    dict(base, max_tokens=47, temperature=0, top_p=0.8, seed=19,
                         chat_template_kwargs={'enable_thinking': False}),
                    dict(base, messages=[{'role': 'user', 'content': 'propose'}], max_tokens=64, temperature=0.7)]
        for kind in ('chat_completions', 'http', 'vllm'):
            with self.subTest(kind=kind), TemporaryDirectory() as root, patch(
                    'urllib.request.OpenerDirector.open', side_effect=reply) as send:
                account = AccountedModelBackend(backend(kind), None, root, max_calls=3, max_input_tokens=None)
                for request in requests:
                    response = account.generate(request)
                    self.assertEqual((response.text, response.usage.output_tokens), ('answer', 9))
                bodies = [json.loads(call.args[0].data) for call in send.call_args_list]
                self.assertEqual(bodies, expected)
                rows = [json.loads(line) for line in (Path(root) / 'model_requests.jsonl').read_text().splitlines()]
                self.assertEqual([row['wire_request'] for row in rows], bodies)
                self.assertEqual([row['request']['enable_thinking'] for row in rows], [True, False, None])

    def test_native_tokenizer_uses_generation_template_and_keeps_sibling_options(self):
        options = {'chat_template_kwargs': {'locale': 'en'}, 'temperature': 1, 'top_p': 1, 'seed': 88}
        for kind in ('vllm', 'sglang'):
            native = backend(kind, options=options)
            for thinking in (True, False, None):
                with self.subTest(kind=kind, thinking=thinking), patch(
                        'urllib.request.OpenerDirector.open', side_effect=reply) as send:
                    request = replace(ACTOR, enable_thinking=thinking)
                    self.assertEqual(native.count_tokens(request), 5)
                    native.generate(request)
                    tokenize, generation = (json.loads(call.args[0].data) for call in send.call_args_list[-2:])
                    expected = {'locale': 'en'} if thinking is None else {'locale': 'en', 'enable_thinking': thinking}
                    expected_tokenize = {'model': MODEL.model_id, 'messages': request.chat_messages(),
                                         'add_generation_prompt': True, 'chat_template_kwargs': expected}
                    if kind == 'vllm':
                        expected_tokenize['return_token_strs'] = False
                    self.assertEqual(tokenize, expected_tokenize)
                    self.assertEqual(generation['chat_template_kwargs'], expected)
                    self.assertEqual((generation['temperature'], generation['top_p'], generation['seed']), (0.6, 0.95, 0))
            self.assertEqual(native.generation_options, options)

    def test_opted_in_greedy_call_omits_adapter_seed(self):
        native = backend('vllm', options={'seed': 88})
        request = replace(ACTOR, temperature=0, seed=None)
        with patch('urllib.request.OpenerDirector.open', side_effect=reply) as send:
            for thinking in (True, False):
                native.generate(replace(request, enable_thinking=thinking))
                self.assertNotIn('seed', json.loads(send.call_args.args[0].data))
            native.generate(request)
            self.assertEqual(json.loads(send.call_args.args[0].data)['seed'], 88)

    def test_local_tokenizer_keeps_legacy_false_and_counts_explicit_thinking(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = {'input_ids': [1, 2]}
        with TemporaryDirectory() as root:
            account = AccountedModelBackend(backend('chat_completions'), tokenizer, root, max_calls=3)
            for thinking in (True, False, None):
                self.assertEqual(account.count_tokens(replace(ACTOR, enable_thinking=thinking)), 2)
        calls = tokenizer.apply_chat_template.call_args_list
        self.assertEqual([call.kwargs['enable_thinking'] for call in calls], [True, False, False])

    def test_native_policy_conflicts_fail_before_admission_and_http(self):
        with self.assertRaisesRegex(ValueError, 'enable_thinking'):
            backend('vllm', thinking=True, options={'chat_template_kwargs': {'enable_thinking': False}})
        for config in ({'thinking': False}, {'options': {'chat_template_kwargs': {'enable_thinking': False}}}):
            with self.subTest(config=config), TemporaryDirectory() as root, patch(
                    'urllib.request.OpenerDirector.open', side_effect=reply) as send:
                native = backend('vllm', **config)
                account = AccountedModelBackend(native, None, root, max_calls=2, max_input_tokens=None)
                request = replace(ACTOR, enable_thinking=True)
                for op in (native.count_tokens, account.generate):
                    with self.assertRaisesRegex(ValueError, 'enable_thinking'):
                        op(request)
                self.assertEqual(account.calls, 0)
                send.assert_not_called()
                for thinking in (False, None):
                    account.generate(replace(ACTOR, enable_thinking=thinking))
                    self.assertEqual(json.loads(send.call_args.args[0].data)['chat_template_kwargs'],
                                     {'enable_thinking': False})

    def test_opted_in_cap_cannot_be_silently_clipped(self):
        native = backend('vllm', options={'max_tokens': 31})
        with patch('urllib.request.OpenerDirector.open', side_effect=reply) as send:
            for thinking in (True, False):
                with self.assertRaisesRegex(ValueError, 'max_tokens'):
                    native.generate(replace(ACTOR, enable_thinking=thinking))
            send.assert_not_called()
            native.generate(ACTOR)
            self.assertEqual(json.loads(send.call_args.args[0].data)['max_tokens'], 31)

    def test_legacy_anthropic_evidence_keeps_its_own_protocol(self):
        transport = backend('anthropic_messages')
        result = {'model': MODEL.model_id, 'content': [{'type': 'text', 'text': 'answer'}],
                  'stop_reason': 'end_turn', 'usage': {'input_tokens': 5, 'output_tokens': 9}}
        with TemporaryDirectory() as root, patch.object(transport, '_post', return_value=result) as send:
            account = AccountedModelBackend(transport, None, root, max_calls=1, max_input_tokens=None)
            self.assertEqual(account.generate(PROPOSER).text, 'answer')
            send.assert_called_once_with('messages', {'model': MODEL.model_id, 'max_tokens': 64, 'temperature': 0.7,
                'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'propose'}]}]})
            row = json.loads((Path(root) / 'model_requests.jsonl').read_text())
            self.assertIsNone(row['wire_request'])

    def test_rejects_nonboolean_values_and_unsupported_hosted_protocols(self):
        for invalid in (0, 1, 'false', {}):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'enable_thinking'):
                replace(ACTOR, enable_thinking=invalid)
        with patch('urllib.request.OpenerDirector.open') as send:
            for kind in ('openai_chat_completions', 'anthropic_messages'):
                transport = backend(kind)
                for thinking in (False, True):
                    request = replace(ACTOR, enable_thinking=thinking)
                    with self.subTest(kind=kind, thinking=thinking), self.assertRaisesRegex(ValueError, 'enable_thinking'):
                        transport.generate(request)
                    if kind == 'anthropic_messages':
                        with self.assertRaisesRegex(ValueError, 'enable_thinking'):
                            transport.count_tokens(request)
            send.assert_not_called()


if __name__ == '__main__':
    unittest.main()
