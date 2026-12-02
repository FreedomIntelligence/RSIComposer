"""Offline coverage of the optional single-GPU vLLM rollout protocol."""
from contextlib import nullcontext, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from rsicomposer.backends.training.lora.hosted import HostedLoRAEngine
from rsicomposer.backends.training.lora.vllm_rollout import VLLMGraphRollout


class RolloutTests(unittest.TestCase):
    config = dict(device='cuda', model_kind='qwen3_5_moe', generation_batch_size=3,
                  max_length=8, max_new_tokens=3, report_truncated_attempts=True, enable_thinking=True)

    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.adapter = self.base / 'adapter'
        self.adapter.mkdir()
        self.messages = [{'role': 'user', 'content': 'private prompt'}]
        self.rows = [{'prompt': self.messages}, {'prompt': 'over'}, {'prompt': 'last'}]
        self.tokenizer = Mock(eos_token_id=99, eos_token='<eos>', pad_token_id=None)
        self.tokenizer.apply_chat_template.return_value = 'templated'
        self.tokenizer.encode.side_effect = dict(templated=[1, 99, 2], over=[8] * 6, last=[3] * 5).__getitem__
        encode = self.tokenizer.encode.side_effect
        self.tokenizer.encode.side_effect = lambda text, **_: encode(text)
        self.llm = Mock()
        self.receipt = 0
        self.replies = []
        self.llm.generate.side_effect = self.reply_batch
        self.llm_factory = Mock(return_value=self.llm)
        self.params = Mock(side_effect=lambda **kwargs: kwargs)
        self.lora = Mock()
        self.auto_tokenizer = Mock()
        self.auto_tokenizer.from_pretrained.return_value = self.tokenizer
        self.enterContext(patch.dict('sys.modules', {
            'transformers': SimpleNamespace(AutoConfig=SimpleNamespace(
                from_pretrained=Mock(return_value=SimpleNamespace(model_type='qwen3_5_moe'))),
                AutoTokenizer=self.auto_tokenizer),
            'vllm': SimpleNamespace(LLM=self.llm_factory, SamplingParams=self.params),
            'vllm.lora.request': SimpleNamespace(LoRARequest=self.lora),
        }))
        self.stderr = self.enterContext(redirect_stderr(StringIO()))

    def reply_batch(self, prompts, params, **kwargs):
        self.replies = []
        for prompt in prompts:
            index = self.receipt
            self.receipt += 1
            answer = SimpleNamespace(index=0, text=f'private answer {index}', token_ids=[11, 12, 13],
                                     finish_reason='length' if index == 1 else 'stop')
            self.replies.append(SimpleNamespace(request_id=f'id-{index}', finished=True,
                prompt_token_ids=prompt['prompt_token_ids'], outputs=[answer]))
        return self.replies

    def generate(self, *, rows=None, round_number=12, sample=True, **overrides):
        return VLLMGraphRollout({**self.config, **overrides}).generate(self.base,
            self.rows if rows is None else rows, count=2, round_number=round_number, sample=sample,
            adapter=self.adapter, temperature=0.65)

    def test_length_budget_exact_boundaries_and_order_for_repeated_prompts(self):
        self.assertEqual(self.generate(report_truncated_attempts=True), [
            ['private answer 0', dict(status='truncated', finish_reason='length', completion='private answer 1')],
            [dict(status='truncated', finish_reason='prompt_budget', completion=None)] * 2,
            ['private answer 2', 'private answer 3'],
        ])
        self.auto_tokenizer.from_pretrained.assert_called_once_with(self.base, local_files_only=True)
        self.tokenizer.apply_chat_template.assert_called_once_with(self.messages, tokenize=False,
            add_generation_prompt=True, enable_thinking=True)
        self.assertEqual([c.kwargs for c in self.tokenizer.encode.call_args_list], [{'add_special_tokens': False}] * 3)
        self.assertEqual((self.tokenizer.padding_side, self.tokenizer.pad_token), ('left', '<eos>'))
        self.llm_factory.assert_called_once_with(model=str(self.base), dtype='bfloat16', tensor_parallel_size=1,
            max_model_len=65536, enable_lora=True, max_lora_rank=8, gpu_memory_utilization=0.75,
            disable_log_stats=True, max_num_seqs=16, limit_mm_per_prompt={'image': 0, 'video': 0},
            compilation_config={'cudagraph_capture_sizes': [1, 2, 4, 8, 16], 'max_cudagraph_capture_size': 16},
            enable_flashinfer_autotune=False)
        self.lora.assert_called_once_with('meta-rsi', 1, str(self.adapter))
        calls = self.llm.generate.call_args_list
        self.assertEqual([[p['prompt_token_ids'] for p in c.args[0]] for c in calls],
                         [[[1, 99, 2], [1, 99, 2], [3] * 5], [[3] * 5]])
        self.assertTrue(all(c.kwargs == {'lora_request': self.lora.return_value, 'use_tqdm': False} for c in calls))
        metrics = self.stderr.getvalue()
        self.assertNotIn('private', metrics)
        report = json.loads(metrics.removeprefix('RSICOMPOSER_WORKER '))
        self.assertEqual([report[k] for k in ('total', 'generated', 'prompt_budget', 'length',
                                             'prompt_tokens', 'output_tokens')], [6, 4, 2, 1, 16, 12])

    def test_seed_uses_round_and_unfiltered_global_ordinal(self):
        def seeds(**kwargs):
            self.params.reset_mock()
            self.generate(**kwargs)
            return [call.kwargs['seed'] for call in self.params.call_args_list]
        sampled = seeds()
        self.assertEqual(len(set(sampled)), 4)
        for call in self.params.call_args_list:
            self.assertEqual({k: call.kwargs[k] for k in ('top_k', 'top_p', 'temperature', 'stop_token_ids')},
                             dict(top_k=40, top_p=1.0, temperature=0.65, stop_token_ids=[99]))
        self.assertEqual(sampled, seeds(generation_batch_size=1))
        self.assertEqual(sampled, [s for i, s in enumerate(seeds(max_length=9)) if i not in (2, 3)])
        self.assertTrue(set(sampled).isdisjoint(seeds(round_number=13)))
        self.assertEqual(seeds(sample=False), [None] * 4)
        self.assertTrue(all(c.kwargs['temperature'] == 0 for c in self.params.call_args_list))

    def test_missing_duplicate_or_mismatched_outputs_fail_the_request(self):
        for fault in ('missing', 'duplicate', 'extra', 'prompt', 'partial', 'choice'):
            with self.subTest(fault=fault):
                def bad_replies(*args, **kwargs):
                    first, second = self.reply_batch(*args, **kwargs)
                    if fault == 'missing':
                        return [first]
                    if fault == 'duplicate':
                        return [first, first]
                    if fault == 'extra':
                        return [first, second, second]
                    if fault == 'prompt':
                        second.prompt_token_ids = [42]
                    if fault == 'partial':
                        second.finished = False
                    if fault == 'choice':
                        second.outputs = []
                    return [first, second]

                self.llm.generate.side_effect = bad_replies
                with self.assertRaises(RuntimeError):
                    self.generate(rows=self.rows[:1])

    def test_all_over_budget_never_launches_or_silently_truncates_prompt(self):
        self.assertEqual(self.generate(rows=self.rows[1:2]),
                         [[dict(status='truncated', finish_reason='prompt_budget', completion=None)] * 2])
        with self.assertRaisesRegex(ValueError, 'Prompt and generation budget exceed max_length'):
            self.generate(report_truncated_attempts=False)
        self.llm_factory.assert_not_called()

    def test_length_is_never_a_gradeable_string_even_without_reporting_option(self):
        self.assertEqual(self.generate(rows=self.rows[:1], report_truncated_attempts=False)[0][1]['finish_reason'], 'length')


class HostedDispatchTests(unittest.TestCase):
    def engine(self, config, devices, executor='local'):
        engine = HostedLoRAEngine(config)
        lease = SimpleNamespace(devices=devices)
        engine.resources = SimpleNamespace(owner=SimpleNamespace(config={'executor': executor}),
                                           acquire=Mock(return_value=nullcontext(lease)))
        engine.executor = SimpleNamespace(run=Mock(side_effect=self.run_worker))
        return engine

    @staticmethod
    def run_worker(spec, lease):
        request = json.loads(Path(spec.command[-1]).read_text())
        Path(request['output']).write_text(json.dumps({'module': spec.command[2], 'mode': request['mode']}))
        return 0

    def test_graph_dispatch_uses_existing_rollout_lease_but_never_changes_training_or_cpu_default(self):
        engine = self.engine({'rollout_backend': 'vllm_graph'}, (7,))
        self.assertEqual(engine.generate('base', [], 1, 0, False),
                         {'module': 'rsicomposer.backends.training.lora.vllm_rollout', 'mode': 'generate'})
        engine.resources.acquire.assert_called_once_with('rollout')
        self.assertEqual(engine.executor.run.call_args.args[1].devices, (7,))
        self.assertEqual(engine.train('base', [], 'out', 0),
                         {'module': 'rsicomposer.backends.training.lora.hosted', 'mode': 'train'})
        engine.resources.acquire.assert_called_with('trainer')
        cpu = self.engine({'device': 'cpu'}, ())
        self.assertEqual(cpu.generate('base', [], 1, 0, False),
                         {'module': 'rsicomposer.backends.training.lora.hosted', 'mode': 'generate'})

    def test_ddp_uses_one_four_device_lease_and_keeps_generation_single_device(self):
        config = {'device': 'cuda', 'rollout_backend': 'vllm_graph', 'training_world_size': 4,
                  'training_global_batch_size': 16}
        engine = self.engine(config, (0, 1, 2, 3))
        self.assertEqual(engine.resource_roles()['trainer'].gpus, 4)
        self.assertEqual(engine.resource_roles()['rollout'].gpus, 1)
        result = engine.train('base', [{}], 'out', 0, steps=15)
        command = engine.executor.run.call_args.args[0].command
        self.assertEqual(result['module'], 'torch.distributed.run')
        self.assertIn('--nproc-per-node=4', command)
        self.assertEqual(command[-2], 'rsicomposer.backends.training.lora.wide_ddp')
        engine.resources.acquire.assert_called_once_with('trainer')
        short = self.engine(config, (1, 2, 3))
        with self.assertRaisesRegex(ValueError, 'exactly four GPU'):
            short.train('base', [], 'out', 0)
        short.executor.run.assert_not_called()

    def test_graph_rejects_non_single_or_non_local_lease(self):
        for devices in ((), (1, 2)):
            engine = self.engine({'rollout_backend': 'vllm_graph'}, devices)
            with self.assertRaisesRegex(ValueError, 'exactly one GPU'):
                engine.generate('base', [], 1, 0, False)
            engine.executor.run.assert_not_called()
        engine = self.engine({'rollout_backend': 'vllm_graph'}, (7,), executor='ray')
        with self.assertRaisesRegex(ValueError, 'local Host'):
            engine.generate('base', [], 1, 0, False)
        engine.resources.acquire.assert_not_called()


if __name__ == '__main__':
    unittest.main()
