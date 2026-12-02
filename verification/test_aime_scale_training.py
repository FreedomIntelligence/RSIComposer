"""CPU-only tests for the exact supervised token budget used by the AIME scale probe."""
from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from rsicomposer.backends.training.lora.engine import LoRAEngine, _QWEN35_MOE_TARGETS


class CharacterTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def __call__(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return {'input_ids': list(map(ord, text))}


class Matrix:
    """The small subset of tensor behavior required by this engine's accounting."""

    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, key):
        row_slice, column_slice = key
        return Matrix([row[column_slice] for row in self.rows[row_slice]])

    def __ne__(self, other):
        return Matrix([[value != other for value in row] for row in self.rows])

    def sum(self):
        return sum(map(sum, self.rows))


def record(rollout_id, problem_id, prompt, completion):
    return {'id': rollout_id, 'problem_id': problem_id, 'prompt': prompt, 'completion': completion}


class AimeScaleTrainingTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)
        self.tokenizer = CharacterTokenizer()
        self.loss = MagicMock()
        self.loss.detach.return_value = 1.0
        self.param = SimpleNamespace(requires_grad=True)
        self.model = Mock(config=SimpleNamespace(), device='cpu', return_value=SimpleNamespace(loss=self.loss))
        self.model.parameters.side_effect = lambda: iter([self.param])
        self.observed = []

        def forward(*, input_ids, attention_mask, labels, use_cache):
            self.assertIs(use_cache, False)
            self.observed.append((input_ids.rows, attention_mask.rows, labels.rows))
            return SimpleNamespace(loss=self.loss)

        self.model.side_effect = forward
        self.optimizer = Mock()
        self.adamw = Mock(return_value=self.optimizer)
        self.lora_config = Mock()
        peft = SimpleNamespace(LoraConfig=self.lora_config, get_peft_model=lambda model, config: model)
        torch = SimpleNamespace(manual_seed=Mock(), optim=SimpleNamespace(AdamW=self.adamw),
            tensor=lambda rows, *, device: Matrix(rows), isfinite=lambda loss: True,
            nn=SimpleNamespace(utils=SimpleNamespace(clip_grad_norm_=Mock())),
            cuda=SimpleNamespace(is_available=lambda: False))
        self.enterContext(patch.dict('sys.modules', torch=torch, peft=peft))
        self.enterContext(patch.object(LoRAEngine, '_load', return_value=(self.model, self.tokenizer)))
        self.enterContext(redirect_stderr(StringIO()))

    def train(self, rows, steps, **config):
        engine = LoRAEngine({'model_kind': 'qwen3_5_moe', 'device': 'cpu', **config})
        engine.train(self.output, rows, self.output, round_number=0, steps=steps)
        return json.loads((self.output / 'training.json').read_text())

    def test_equal_budget_with_different_coverage_and_full_ordered_input(self):
        wide = [record('rollout-a1', 'problem-a', 'A', 'abcdef'),
                record('rollout-b1', 'problem-b', 'BB', 'wxyz'),
                record('rollout-a2', 'problem-a', 'A', 'lmno'),
                record('rollout-c1', 'problem-c', 'CCC', '1234567'),
                record('rollout-d1', 'problem-d', 'DDDD', 'uvwxyz')]
        small = [wide[0], wide[2]]
        for rows, problems, distinct_rollouts in ((small, 1, 2), (wide, 3, 4)):
            with self.subTest(problems=problems):
                self.observed.clear()
                self.optimizer.reset_mock()
                original = deepcopy(rows)
                stats = self.train(rows, steps=4, supervised_tokens_per_step=3, learning_rate=0.002)
                self.assertEqual(rows, original)
                self.assertEqual((stats['steps'], stats['microsteps'], stats['completion_tokens_seen']), (4, 4, 12))
                self.assertEqual(stats['supervised_tokens_per_step'], 3)
                self.assertEqual(stats['supervision_label_selection'], 'uniform-causal-assistant-including-eos-v1')
                self.assertEqual(self.optimizer.step.call_count, 4)
                self.assertEqual(self.adamw.call_args.kwargs, {'lr': 0.002})
                self.assertEqual(list(self.adamw.call_args.args[0]), [self.param])
                self.assertEqual(self.lora_config.call_args.kwargs['target_modules'], _QWEN35_MOE_TARGETS)
                forward_tokens = 0
                for (inputs, mask, labels), step in zip(self.observed, range(4), strict=True):
                    source = rows[step % len(rows)]
                    assistant = list(map(ord, source['completion'])) + [2]
                    self.assertEqual(inputs, [list(map(ord, source['prompt'])) + assistant])
                    self.assertEqual(mask, [[1] * len(inputs[0])])
                    self.assertEqual(labels[0][:len(source['prompt'])], [-100] * len(source['prompt']))
                    self.assertEqual([value for value in labels[0][1:] if value != -100],
                                     [assistant[0], assistant[(len(assistant) - 1) // 2], assistant[-1]])
                    forward_tokens += len(inputs[0])
                self.assertEqual(stats['coverage'], {'distinct_problem_ids_seen': problems,
                    'distinct_rollout_ids_seen': distinct_rollouts, 'distinct_rollout_ids_available': len(rows),
                    'distinct_problem_ids_available': len({row['problem_id'] for row in rows}),
                    'input_tokens_seen': forward_tokens})
                self.assertNotIn('rollout-a1', json.dumps(stats))
                self.assertNotIn('problem-a', json.dumps(stats))
                self.assertNotIn('abcdef', json.dumps(stats))

    def test_tokenizer_only_counts_causal_labels_and_checks_full_length(self):
        engine = LoRAEngine({'max_length': 6, 'enable_thinking': True})
        self.tokenizer.apply_chat_template = Mock(return_value='PP')
        messages = [{'role': 'user', 'content': 'Problem'}]
        loader = Mock(return_value=self.tokenizer)
        with patch.dict('sys.modules', transformers=SimpleNamespace(
                AutoTokenizer=SimpleNamespace(from_pretrained=loader))):
            self.assertEqual(engine.count_supervised_tokens(self.output, [
                {'prompt': messages, 'completion': 'abc'}, {'prompt': '', 'completion': 'abc'},
                {'prompt': '', 'completion': ''}]), [4, 3, 0])
            loader.assert_called_once_with(self.output.resolve(), local_files_only=True)
            self.tokenizer.apply_chat_template.assert_called_once_with(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            engine._load.assert_not_called()
            with self.assertRaisesRegex(ValueError, 'exceeds max_length'):
                engine.count_supervised_tokens(self.output, [{'prompt': 'PP', 'completion': 'abcd'}])

    def test_reject_invalid_configs_metadata_and_unvisited_under_quota_rows(self):
        row = record('rollout-a', 'problem-a', 'P', 'abcd')
        bad = [([row], 1, {'supervised_tokens_per_step': True}, 'positive integer'),
               ([row], 1, {'supervised_tokens_per_step': None}, 'positive integer'),
               ([row], 1, {'supervised_tokens_per_step': 3, 'train_batch_size': 2}, 'train_batch_size=1'),
               ([row], 1, {'supervised_tokens_per_step': 3, 'gradient_accumulation_steps': True},
                'gradient_accumulation_steps=1'),
               ([row], None, {'supervised_tokens_per_step': 3}, 'explicit steps'),
               ([], 1, {'supervised_tokens_per_step': 3}, 'nonempty ordered list'),
               ([None], 1, {'supervised_tokens_per_step': 3}, 'must be a mapping'),
               ([{**row, 'problem_id': ''}], 1, {'supervised_tokens_per_step': 3}, 'nonempty string problem_id'),
               ([{**row, 'id': ' '}], 1, {'supervised_tokens_per_step': 3}, 'nonempty string id'),
               ([row, row], 1, {'supervised_tokens_per_step': 3}, 'duplicate id'),
               ([row, record('private-rollout', 'problem-b', '', 'xy')], 1, {'supervised_tokens_per_step': 3},
                'Training row 2 has 2 causal assistant labels'),
               ([row], 1, {'supervised_tokens_per_step': 3, 'max_length': 5}, 'exceeds max_length')]
        for rows, steps, config, error in bad:
            with self.subTest(error=error):
                with self.assertRaisesRegex(ValueError, error):
                    self.train(rows, steps, **config)
                self.adamw.assert_not_called()
                self.optimizer.step.assert_not_called()
                self.model.assert_not_called()
                self.model.save_pretrained.assert_not_called()

    def test_full_labels_wide_ordered_mode_has_coverage_without_masking(self):
        rows = [record('rollout-1', 'problem-X', 'A', 'abcdefgh'),
                record('rollout-2', 'problem-Y', 'BB', 'xyz')]
        metrics = self.train(rows, steps=2, ordered_training_coverage=True)
        self.assertEqual(self.optimizer.step.call_count, 2)
        self.assertEqual(metrics['completion_tokens_seen'], 13)
        self.assertEqual(metrics['coverage']['distinct_problem_ids_seen'], 2)
        self.assertEqual(metrics['coverage']['input_tokens_seen'], 16)
        self.assertNotIn('supervised_tokens_per_step', metrics)
        self.assertEqual(metrics['supervision_label_selection'], 'full-causal-assistant-including-eos-v1')
        for observed, row in zip(self.observed, rows, strict=True):
            self.assertEqual(observed[2], [[-100] * len(row['prompt']) + list(map(ord, row['completion'])) + [2]])

    def test_standard_training_keeps_full_labels_shuffle_and_metrics_schema(self):
        rows = [{'prompt': 'P', 'completion': text} for text in ('abc', 'de', 'f', 'ghij')]
        expected = [list(map(ord, row['completion'])) + [2] for row in rows]
        Random(73).shuffle(expected)
        stats = self.train(rows, steps=1, train_batch_size=2, gradient_accumulation_steps=2)
        self.assertEqual(set(stats), {'steps', 'microsteps', 'last_loss', 'token_weighted_loss',
                                      'completion_tokens_seen', 'samples', 'elapsed_seconds'})
        observed = [[label for label in row if label != -100]
                    for _, _, labels in self.observed for row in labels]
        self.assertEqual(observed, expected)
        self.assertEqual((stats['steps'], stats['microsteps'], stats['completion_tokens_seen']),
                         (1, 2, sum(map(len, expected))))
        self.assertEqual(self.optimizer.step.call_count, 1)


if __name__ == '__main__':
    unittest.main()
