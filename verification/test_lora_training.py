"""CPU-only tests of the LoRA engine's assistant-only training loop and its metrics."""
from contextlib import redirect_stderr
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


class LoRATrainingTests(unittest.TestCase):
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

    def test_rejects_invalid_steps_and_overlength_rows_before_any_update(self):
        row = {'prompt': 'P', 'completion': 'abcd'}
        for steps, config, error in ((0, {}, 'positive integer'), (True, {}, 'positive integer'),
                                     (1, {'max_length': 5}, 'exceeds max_length')):
            with self.subTest(error=error, steps=steps):
                with self.assertRaisesRegex(ValueError, error):
                    self.train([row], steps, **config)
                self.adamw.assert_not_called()
                self.optimizer.step.assert_not_called()
                self.model.assert_not_called()
                self.model.save_pretrained.assert_not_called()

    def test_standard_training_keeps_full_labels_shuffle_and_metrics_schema(self):
        rows = [{'prompt': 'P', 'completion': text} for text in ('abc', 'de', 'f', 'ghij')]
        expected = [list(map(ord, row['completion'])) + [2] for row in rows]
        Random(73).shuffle(expected)
        stats = self.train(rows, steps=1, train_batch_size=2, gradient_accumulation_steps=2, learning_rate=0.002)
        self.assertEqual(self.adamw.call_args.kwargs, {'lr': 0.002})
        self.assertEqual(list(self.adamw.call_args.args[0]), [self.param])
        self.assertEqual(self.lora_config.call_args.kwargs['target_modules'], _QWEN35_MOE_TARGETS)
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
