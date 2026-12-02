"""Offline Eq. 18 local recipe/worker contract; neither real data nor a GPU is needed."""
from contextlib import nullcontext
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsicomposer.algorithms.meta_rsi.aime_domain_policy import (
    paper_model_messages, paper_model_plan, paper_model_space, parse_portfolio, parse_proposal,
)
from rsicomposer.algorithms.meta_rsi.engine import TransformersEngine, digest, fit_checkpoint, read_checkpoint
from rsicomposer.backends.training.lora.engine import LoRAEngine, adapter_options
from rsicomposer.backends.training.lora.hosted import HostedLoRAEngine


OPTIONS = {'device': 'cpu', 'seed': 23, 'steps': 4, 'learning_rate': .0002, 'max_length': 32,
           'train_batch_size': 2, 'gradient_accumulation_steps': 1}
PATCH = {'learning_rate_scale': 'half', 'adapter_rank': 4, 'adapter_alpha': 8, 'attention_targets': 'value_output',
         'sequence_cap': 'half', 'exposure_cap': 'one_pass', 'batch_cap': 'one'}
ROWS = [{'prompt': 'question', 'completion': 'answer'}, {'prompt': 'question two', 'completion': 'answer two'}]


def recipe(proposal, options=OPTIONS, rows=ROWS):
    plan = paper_model_plan(proposal, options, 'compact', len(rows), wide=options.get('training_world_size') == 4)
    return {'round': 2, 'options': options, 'steps': plan['steps'], 'fit_overrides': plan['worker'],
            'operator_proposal_sha256': digest(plan['proposal']), 'training_rows_sha256': digest(rows),
            'paper_model_plan': plan}


class PaperModelContractTests(unittest.TestCase):
    def test_only_paper_offers_enumerated_dimensions_and_protected_fields_fail(self):
        space = paper_model_space(OPTIONS, 'compact', 2, wide=False)
        request = json.loads(paper_model_messages('compact', {}, space)[1]['content'])
        self.assertEqual(request['recipe_choices'], space)
        [clean] = parse_portfolio('model', json.dumps(PATCH), model_choices=space)
        self.assertEqual(clean, {**PATCH, 'training_cap': 'host'})
        for invalid in ({'optimizer': 'sgd'}, {'base_model': 'new'}, {'dataset': 'subset'}, {'seed': 1},
                        {'adapter_rank': True}, {'adapter_alpha': 64}, {'attention_targets': 'all-linear'},
                        {'max_length': 2048}, {'training_cap': 'unlimited'}, {'evaluator': None}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_portfolio('model', json.dumps({**PATCH, **invalid}), model_choices=space)
        with self.assertRaises(ValueError):
            parse_portfolio('model', '{"learning_rate_scale":"half","adapter_rank":4,"adapter_rank":8}', model_choices=space)
        with self.assertRaises(ValueError):
            parse_portfolio('model', json.dumps({'candidates': [PATCH, clean]}), model_choices=space)
        with self.assertRaises(ValueError):
            parse_proposal('model', json.dumps(PATCH))  # Non-paper public contract remains LR only.

    def test_caps_apply_to_training_only_and_wide_keeps_one_pass_batch_16(self):
        original = deepcopy(OPTIONS)
        plan = recipe(PATCH)
        self.assertEqual(plan['fit_overrides'], {'adapter_rank': 4, 'adapter_alpha': 8, 'attention_targets': 'value_output',
                         'learning_rate': .0001, 'train_batch_size': 1, 'max_length': 16})
        self.assertEqual(plan['steps'], 2)  # Exactly one exposure to both rows, not the default four updates.
        self.assertEqual(recipe({**PATCH, 'training_cap': 'one_step'})['steps'], 1)
        # Even an unlimited-looking Host budget cannot repeatedly cycle a small supervised corpus.
        huge = {**OPTIONS, 'steps': 10000, 'gradient_accumulation_steps': 2}
        for cap, maximum in [('one_pass', 2), ('two_passes', 4)]:
            self.assertEqual(paper_model_plan({'learning_rate_scale': 'base', 'exposure_cap': cap},
                huge, 'detailed', 5, wide=False)['steps'], maximum)  # ceil(5 / (2*2)) updates per epoch.
        tokenizer = lambda value, **kwargs: {'input_ids': [1] * len(value)}
        tokenizer.eos_token_id = 2
        train = LoRAEngine({**OPTIONS, **plan['fit_overrides']})
        long = {'prompt':'p' * 10, 'completion':'a' * 6}
        with self.assertRaisesRegex(ValueError, 'instead of truncating'):
            train._encode_training_row(tokenizer, long)
        self.assertEqual(len(LoRAEngine(OPTIONS)._encode_training_row(tokenizer, long)[0]), 17)
        self.assertEqual(OPTIONS, original)
        wide = {**OPTIONS, 'model_kind': 'qwen3_5_moe', 'training_world_size': 4, 'training_global_batch_size': 16,
                'train_batch_size': 1, 'training_allow_uneven_tail': True}
        wp = paper_model_plan({'learning_rate_scale': 'base', 'attention_targets': 'value_output'}, wide, 'detailed', 19, wide=True)
        self.assertEqual(wp['steps'], 2)
        self.assertEqual(wp['proposal']['exposure_cap'], 'one_pass')
        targets = adapter_options({**wide, **wp['worker']})['target_modules']
        self.assertRegex('model.language_model.layers.9.linear_attn.out_proj', re.compile(targets))
        self.assertNotRegex('model.language_model.layers.9.self_attn.q_proj', re.compile(targets))
        self.assertNotRegex('model.visual.layers.9.self_attn.v_proj', re.compile(targets))
        for change in ({'batch_cap': 'one'}, {'training_cap': 'one_step'}, {'exposure_cap': 'host'}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                paper_model_plan({'learning_rate_scale': 'base', **change}, wide, 'compact', 19, wide=True)

    def test_materialized_fit_cache_binds_rows_caps_and_saved_peft(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp); engine = TransformersEngine.__new__(TransformersEngine)
            engine.base, engine.backend = root, HostedLoRAEngine(OPTIONS)
            engine.backend.resources = engine.backend.executor = None
            calls = []
            def train(worker, base, rows, output, round_number, *, steps):
                calls.append((worker.config, base, rows, steps))
                (output / 'adapter').mkdir()
                (output / 'adapter/adapter_config.json').write_text(json.dumps(adapter_options(worker.config)))
                (output / 'adapter/adapter_model.safetensors').write_bytes(b'cpu-test')
                (output / 'training.json').write_text(json.dumps({'steps':steps, 'samples':len(rows)}))
            with patch.object(HostedLoRAEngine, 'train', train):
                r = recipe(PATCH)
                ref = fit_checkpoint(root, engine, r, ROWS)
                self.assertEqual(fit_checkpoint(root, engine, r, ROWS), ref)
                self.assertEqual(calls, [({**OPTIONS, **r['fit_overrides']}, root, ROWS, 2)])
                self.assertEqual(engine.backend.config, OPTIONS)
                with self.assertRaisesRegex(ValueError, 'rows differ'):
                    fit_checkpoint(root, engine, r, list(reversed(ROWS)))
                with self.assertRaisesRegex(ValueError, 'materialized proposal'):
                    fit_checkpoint(root, engine, {**r, 'steps': 8}, ROWS)
                self.assertNotEqual(fit_checkpoint(root, engine, recipe({**PATCH, 'adapter_rank':8}), ROWS), ref)
                path = root / ref['checkpoint']
                manifest = json.loads((path/'checkpoint.json').read_bytes())
                adapter = path/'adapter/adapter_config.json'
                adapter.write_text(json.dumps({**adapter_options(r['fit_overrides']), 'r': 8}))
                from rsicomposer.api import file_hash
                manifest['adapter_files']['adapter/adapter_config.json'] = file_hash(adapter)
                (path/'checkpoint.json').write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, 'Saved PEFT'):
                    read_checkpoint(root, ref['checkpoint'], simulated=False)

    def test_real_cpu_fit_saves_selected_peft_and_replays(self):
        try:
            import peft
            import torch
            from safetensors.torch import load_file
            from tokenizers import Tokenizer
            from tokenizers.models import WordLevel
            from tokenizers.pre_tokenizers import Whitespace
            from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
        except ImportError as error:
            self.skipTest(f'Optional offline training dependencies unavailable: {error}')
        with TemporaryDirectory() as tmp:
            root = Path(tmp); base = root/'base'; base.mkdir()
            vocab = {word:i for i, word in enumerate(['[UNK]', '[PAD]', '[EOS]', 'question', 'answer', 'two'])}
            tokens = Tokenizer(WordLevel(vocab, unk_token='[UNK]')); tokens.pre_tokenizer = Whitespace()
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokens, unk_token='[UNK]', pad_token='[PAD]', eos_token='[EOS]')
            tokenizer.save_pretrained(base)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(23)
                LlamaForCausalLM(LlamaConfig(vocab_size=len(vocab), hidden_size=16, intermediate_size=32,
                    num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32,
                    pad_token_id=1, bos_token_id=2, eos_token_id=2)).save_pretrained(base)
            calls = []
            def run(spec, lease):
                calls.append(json.loads(Path(spec.command[-1]).read_bytes()))
                return subprocess.run(spec.command, stdout=spec.stdout, stderr=subprocess.STDOUT, timeout=90,
                    env={**os.environ, 'OMP_NUM_THREADS':'1','HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'}).returncode
            ctx = SimpleNamespace(resources=SimpleNamespace(declare=lambda _:None, acquire=lambda _:nullcontext(None)),
                                  executor=SimpleNamespace(run=run))
            engine = TransformersEngine(ctx, base, OPTIONS)
            r = recipe(PATCH)
            ref = fit_checkpoint(root/'models', engine, r, ROWS)
            self.assertEqual(fit_checkpoint(root/'models', engine, r, ROWS), ref)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]['config'], {**OPTIONS, **r['fit_overrides']})
            self.assertEqual(calls[0]['options']['steps'], 2)
            path = root/'models'/ref['checkpoint']; training = json.loads((path/'training.json').read_bytes())
            self.assertEqual((training['steps'],training['microsteps'],training['completion_tokens_seen']), (2,2,5))
            weights = load_file(path/'adapter/adapter_model.safetensors')
            self.assertTrue(all('.v_proj.' in k for k in weights))
            self.assertEqual(next(t for k,t in weights.items() if 'lora_A' in k).shape[0], 4)
            self.assertTrue(any(bool(t.abs().sum()) for k,t in weights.items() if 'lora_B' in k))
            self.assertEqual(peft.PeftConfig.from_pretrained(path/'adapter').lora_alpha, 8)
