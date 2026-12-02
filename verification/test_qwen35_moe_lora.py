"""Offline Qwen3.5 MoE coverage; the optional CPU smoke uses random tiny weights."""
from functools import wraps
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from rsicomposer.algorithms.meta_rsi.lab import validate_config
from rsicomposer.backends.training.lora.engine import LoRAEngine


class Qwen35MoeOptionsTests(unittest.TestCase):
    def test_lab_accepts_moe_and_optional_boolean_thinking(self):
        config = {'manifest': 'manifest.json', 'split_roles': dict(train='train', search='search', validation='validation'),
                  'engine': 'transformers', 'base_model': '/local/model',
                  'model_options': {'model_kind': 'qwen3_5_moe', 'device': 'cuda', 'enable_thinking': True}}
        validate_config(config)
        with self.assertRaisesRegex(ValueError, 'enable_thinking'):
            validate_config({**config, 'model_options': {**config['model_options'], 'enable_thinking': 1}})
        with self.assertRaisesRegex(ValueError, 'device'):
            validate_config({**config, 'model_options': {**config['model_options'], 'device': 'mps'}})
        tokenizer = Mock()
        prompt = [{'role': 'user', 'content': 'question'}]
        LoRAEngine(config['model_options'])._prefix(tokenizer, prompt)
        tokenizer.apply_chat_template.assert_called_once_with(
            prompt, tokenize=False, add_generation_prompt=True, enable_thinking=True)

    def test_moe_dispatch_and_single_lease_placement_leave_legacy_paths_intact(self):
        config = SimpleNamespace(model_type='qwen3_5_moe')
        hf = SimpleNamespace(AutoConfig=Mock(), AutoTokenizer=Mock(), AutoModelForCausalLM=Mock(),
                             Qwen3_5ForConditionalGeneration=Mock(), Qwen3_5MoeForConditionalGeneration=Mock())
        hf.AutoConfig.from_pretrained.return_value = config
        fake_torch = SimpleNamespace(bfloat16=object(), float32=object())
        peft = SimpleNamespace(PeftModel=Mock())
        with TemporaryDirectory() as temporary, patch.dict('sys.modules', transformers=hf, torch=fake_torch, peft=peft):
            base = Path(temporary).resolve()
            engine = LoRAEngine({'device': 'cuda', 'model_kind': 'qwen3_5_moe'})
            self.assertEqual({key: value.gpus for key, value in engine.resource_roles().items()},
                             {'rollout': 1, 'trainer': 1})
            model, _ = engine._load(base, adapter=base / 'adapter')
            moe = hf.Qwen3_5MoeForConditionalGeneration.from_pretrained
            moe.assert_called_once_with(base, local_files_only=True, dtype=fake_torch.bfloat16,
                attn_implementation='sdpa', config=config, device_map={'': 'cuda'})
            moe.return_value.to.assert_not_called()
            peft.PeftModel.from_pretrained.assert_called_once_with(moe.return_value, base / 'adapter', local_files_only=True)
            self.assertIs(model, peft.PeftModel.from_pretrained.return_value)
            hf.AutoConfig.from_pretrained.return_value = SimpleNamespace(model_type='qwen3_5')
            with self.assertRaisesRegex(ValueError, 'requires a qwen3_5_moe checkpoint'):
                engine._load(base)
            self.assertEqual(moe.call_count, 1)
            hf.AutoConfig.from_pretrained.return_value = config
            engine._load(base, train=True)
            moe.assert_called_with(base, local_files_only=True, dtype=fake_torch.bfloat16,
                attn_implementation='sdpa', config=config, experts_implementation='eager', device_map={'': 'cuda'})
            for kind, loader in (('qwen3_5', hf.Qwen3_5ForConditionalGeneration), ('causal_lm', hf.AutoModelForCausalLM)):
                LoRAEngine({'device': 'cpu', 'model_kind': kind})._load(base)
                loader.from_pretrained.assert_called_once_with(base, local_files_only=True, dtype=fake_torch.float32,
                                                               attn_implementation='sdpa')
                loader.from_pretrained.return_value.to.assert_called_once_with('cpu')


class Qwen35MoeRuntimeTests(unittest.TestCase):
    def test_tiny_hybrid_cached_generation_and_assistant_only_save_reload(self):
        try:
            import peft  # noqa: F401 - Optional runtime dependency required by LoRAEngine.
            import torch
            from tokenizers import Tokenizer
            from tokenizers.decoders import ByteLevel as ByteLevelDecoder
            from tokenizers.models import BPE
            from tokenizers.pre_tokenizers import ByteLevel
            from tokenizers.trainers import BpeTrainer
            from transformers import PreTrainedTokenizerFast, Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration
        except ImportError as error:
            self.skipTest(f'Optional Qwen3.5 MoE runtime dependencies unavailable: {error}')

        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        with TemporaryDirectory() as temporary:
            base = Path(temporary) / 'base'
            output = Path(temporary) / 'output'
            output.mkdir()
            token_backend = Tokenizer(BPE(unk_token='[UNK]'))
            token_backend.pre_tokenizer = ByteLevel(add_prefix_space=False)
            token_backend.decoder = ByteLevelDecoder()
            token_backend.train_from_iterator(['user short assistant', 'user more more short assistant',
                                               'answer', 'work result'],
                                              BpeTrainer(vocab_size=100, special_tokens=['[UNK]', '[PAD]', '[EOS]']))
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=token_backend, unk_token='[UNK]',
                pad_token='[PAD]', eos_token='[EOS]', model_input_names=['input_ids', 'attention_mask'],
                chat_template="{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}assistant")
            tokenizer.save_pretrained(base)
            # Both block types are present; a fresh checkpoint cannot depend on external weights.
            config = Qwen3_5MoeConfig(text_config=dict(vocab_size=len(tokenizer), hidden_size=32,
                num_hidden_layers=2, layer_types=['linear_attention', 'full_attention'],
                num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_experts=4,
                num_experts_per_tok=2, moe_intermediate_size=16, shared_expert_intermediate_size=16,
                linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=4, linear_value_head_dim=4,
                rope_parameters=dict(rope_type='default', rope_theta=10000., mrope_section=[2, 1, 1],
                                     partial_rotary_factor=1.),
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id),
                vision_config=dict(depth=1, hidden_size=16, num_heads=2, out_hidden_size=32,
                                   intermediate_size=32, num_position_embeddings=16))
            torch.manual_seed(73)
            tiny = Qwen3_5MoeForConditionalGeneration(config)
            tiny.generation_config.suppress_tokens = [tokenizer.eos_token_id]  # Exercise multiple cache steps.
            tiny.save_pretrained(base)
            engine = LoRAEngine({'device': 'cpu', 'model_kind': 'qwen3_5_moe', 'generation_batch_size': 2,
                                 'train_batch_size': 2, 'max_new_tokens': 3, 'max_length': 12,
                                 'report_truncated_attempts': True})
            rows = [{'prompt': [{'role': 'user', 'content': prompt}], 'completion': answer}
                    for prompt, answer in [('short', 'answer'), ('more more short', 'work result')]]
            prefixes = [tokenizer(engine._prefix(tokenizer, row['prompt']), add_special_tokens=False).input_ids
                        for row in rows]
            answers = [tokenizer(row['completion'], add_special_tokens=False).input_ids + [tokenizer.eos_token_id]
                       for row in rows]
            self.assertLess(len(prefixes[0]), len(prefixes[1]))
            self.assertTrue(all(len(answer) > 1 for answer in answers))
            width = max(len(prefix) + len(answer) for prefix, answer in zip(prefixes, answers, strict=True))
            original_load = engine._load
            observed_labels = []
            observed_generation = []

            def checked_load(ref, *, train=False, adapter=None):
                model, loaded_tokenizer = original_load(ref, train=train, adapter=adapter)
                underlying = model.get_base_model() if adapter is not None else model

                forward = underlying.forward

                @wraps(forward)
                def record_inputs(*args, **kwargs):
                    if train:
                        self.assertFalse(kwargs['use_cache'])
                        observed_labels.extend(kwargs['labels'].tolist())
                    else:
                        cache = kwargs.get('past_key_values')
                        mask = kwargs.get('attention_mask')  # HF may drop an all-ones mask.
                        observed_generation.append((mask.tolist() if mask is not None else None,
                                                    cache.get_seq_length() if cache is not None else 0))

                    return forward(*args, **kwargs)

                underlying.forward = record_inputs
                return model, loaded_tokenizer

            with patch.object(engine, '_load', side_effect=checked_load):
                engine.train(base, rows, output, round_number=0, steps=1)
                self.assertCountEqual(observed_labels, [
                    [-100] * len(prefix) + answer + [-100] * (width - len(prefix) - len(answer))
                    for prefix, answer in zip(prefixes, answers, strict=True)])
                training = json.loads((output / 'training.json').read_text())
                self.assertEqual((training['steps'], training['completion_tokens_seen']), (1, sum(map(len, answers))))
                adapter = output / 'adapter'
                from safetensors import safe_open
                with safe_open(adapter / 'adapter_model.safetensors', framework='pt') as weights:
                    self.assertEqual({key.split('.lora_')[0].split('.layers.')[1] for key in weights.keys()},
                                     {'0.linear_attn.in_proj_qkv', '0.linear_attn.out_proj',
                                      '1.self_attn.q_proj', '1.self_attn.v_proj'})
                    self.assertTrue(all(torch.isfinite(weights.get_tensor(key)).all() for key in weights.keys()))
                    self.assertTrue(any(torch.count_nonzero(weights.get_tensor(key)).item() > 0
                                        for key in weights.keys() if '.lora_B.' in key))
                for checkpoint in (None, adapter):
                    with self.subTest(checkpoint=checkpoint):
                        observed_generation.clear()
                        batch = engine.generate(base, rows, 1, round_number=0, sample=False, adapter=checkpoint)
                        self.assertEqual(observed_generation[0][0], [
                            [0] * (len(prefixes[1]) - len(prefix)) + [1] * len(prefix) for prefix in prefixes])
                        self.assertTrue(any(cached > 0 for _, cached in observed_generation[1:]))
                        single = [engine.generate(base, [row], 1, round_number=0, sample=False, adapter=checkpoint)[0]
                                  for row in rows]
                        self.assertEqual(batch, single)
                        self.assertTrue(all(group[0]['finish_reason'] == 'length' for group in batch))


if __name__ == '__main__':
    unittest.main()
