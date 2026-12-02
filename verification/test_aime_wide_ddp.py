"""Offline verification of the wide-only worker's four-rank request and fit contract."""
from contextlib import contextmanager, redirect_stderr
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from rsicomposer.backends.training.lora.engine import LoRAEngine, _QWEN35_MOE_TARGETS
from rsicomposer.backends.training.lora import wide_ddp


class CharacterTokenizer:
    eos_token_id = 2

    def __call__(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return {'input_ids': list(map(ord, text))}


class Stats(list):
    def tolist(self):
        return list(self)


class Scalar:
    def __init__(self, number):
        self.number = number

    def to(self, *, dtype):
        assert dtype == 'float64'
        return self

    def __lt__(self, value):
        return self.number < value

    def masked_fill(self, mask, value):
        return Scalar(value if mask else self.number)

    def __mul__(self, scale):
        return Scalar(self.number * scale)

    def __add__(self, other):
        return Scalar(self.number + other.number)

    def item(self):
        return self.number


class Loss:
    def __init__(self, number, backward):
        self.number = number
        self.backward = backward

    def detach(self):
        return Scalar(self.number)

    def __mul__(self, scale):
        return SimpleNamespace(backward=lambda: self.backward(scale))


def _request(directory, count=8, batch_size=None, *, allow_uneven_tail=False):
    rows = [{'id': f'private-rollout-{i}', 'problem_id': f'private-problem-{i % 5}',
             'prompt': 'p' * (i + 1), 'completion': 'a' * (i % 7 + 1)} for i in range(count)]
    config = {'seed': 23, 'ordered_training_coverage': True, 'model_kind': 'qwen3_5_moe', 'device': 'cuda'}
    if batch_size is not None:
        config['training_global_batch_size'] = batch_size
    if allow_uneven_tail:
        config['training_allow_uneven_tail'] = True
    batch = batch_size or 4
    return {'mode': 'train', 'config': config, 'ref': '/already-pinned-base', 'round_number': 0,
            'options': {'output': str(directory / 'fit'), 'steps': (count + batch - 1) // batch},
            'rows': rows, 'output': str(directory / 'worker-output.json')}


class WideDDPTests(unittest.TestCase):
    def test_real_size_gets_exactly_57_contiguous_waves_without_padding(self):
        request = _request(Path('/unused'), count=228)
        self.assertEqual(wide_ddp._validate_request(request), 57)
        request['options']['steps'] = None
        self.assertEqual(wide_ddp._validate_request(request), 57)
        request['config']['training_global_batch_size'] = 16
        self.assertEqual(wide_ddp._validate_request(request), 15)
        request['options']['steps'] = 15
        self.assertEqual(wide_ddp._validate_request(request), 15)
        engine = LoRAEngine(request['config'])
        partitions = [list(wide_ddp._encode_rank_rows(engine, CharacterTokenizer(), request['rows'], rank))
                      for rank in range(4)]
        for step, wave in enumerate(zip(*partitions, strict=True)):
            self.assertEqual([entry[0] for entry in wave], list(range(4 * step, 4 * (step + 1))))
            for index, inputs, labels, count in wave:
                row = request['rows'][index]
                prefix, answer = list(map(ord, row['prompt'])), list(map(ord, row['completion'])) + [2]
                self.assertEqual(inputs, prefix + answer)
                self.assertEqual(labels, [-100] * len(prefix) + answer)
                self.assertEqual(count, len(answer))

    def test_uneven_tail_is_explicit_and_requires_global_batch16(self):
        for count in (229, 230, 231):
            request = _request(Path('/unused'), count=count, batch_size=16)
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, 'multiple of four'):
                wide_ddp.train_request(request)
            for flag in (False, 1, 'true', None):
                request['config']['training_allow_uneven_tail'] = flag
                with self.subTest(count=count, flag=flag), self.assertRaisesRegex(ValueError, 'multiple of four'):
                    wide_ddp.train_request(request)
            request['config']['training_allow_uneven_tail'] = True
            self.assertEqual(wide_ddp._validate_request(request), 15)
        request['options']['steps'] = 14
        with self.assertRaisesRegex(ValueError, 'requires steps=15'):
            wide_ddp.train_request(request)
        with self.assertRaisesRegex(ValueError, 'training_global_batch_size=16 with training_allow_uneven_tail=True'):
            wide_ddp.train_request(_request(Path('/unused'), count=5, allow_uneven_tail=True))

    def test_invalid_requests_and_nonlocal_launch_fail_before_cuda(self):
        for requested in [True, 1, 3, 8]:
            request = _request(Path('/unused'))
            request['options']['steps'] = requested
            with self.subTest(requested=requested), self.assertRaisesRegex(ValueError, 'requires steps=2'):
                wide_ddp.train_request(request)
        request = _request(Path('/unused'), count=228, batch_size=16)
        request['options']['steps'] = 57
        with self.assertRaisesRegex(ValueError, 'requires steps=15'):
            wide_ddp.train_request(request)
        for value in (True, '16', 16.0, None, 0, 8, 32):
            request = _request(Path('/unused'))
            request['config']['training_global_batch_size'] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'training_global_batch_size=4 or 16'):
                wide_ddp.train_request(request)
        self.assertEqual(wide_ddp._validate_request(_request(Path('/unused'), batch_size=4)), 2)
        for count in [1, 3, 5, 227]:
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, 'multiple of four'):
                wide_ddp.train_request(_request(Path('/unused'), count=count))
        for config, error in [({'supervised_tokens_per_step': None}, 'without a label quota'),
                              ({'ordered_training_coverage': False}, 'ordered training coverage'),
                              ({'train_batch_size': 4}, 'train_batch_size=1'),
                              ({'gradient_accumulation_steps': True}, 'gradient_accumulation_steps=1'),
                              ({'device': 'cpu'}, 'requires the CUDA')]:
            request = _request(Path('/unused'))
            request['config'].update(config)
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, error):
                wide_ddp.train_request(request)
        for key, value, error in [('id', 'private-rollout-0', 'duplicate id'),
                                  ('problem_id', '', 'nonempty string problem_id'),
                                  ('completion', ' ', 'nonempty string completion')]:
            request = _request(Path('/unused'))
            request['rows'][1][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, error):
                wide_ddp.train_request(request)
        env = {'RANK': '3', 'LOCAL_RANK': '3', 'WORLD_SIZE': '4', 'LOCAL_WORLD_SIZE': '4'}
        self.assertEqual(wide_ddp._rank(env), 3)
        for override in [{}, {**env, 'WORLD_SIZE': '8'}, {**env, 'LOCAL_WORLD_SIZE': '2'},
                         {**env, 'RANK': '1'}, {**env, 'LOCAL_RANK': 'gpu'}]:
            with self.subTest(env=override), self.assertRaisesRegex(ValueError, 'single-node torchrun'):
                wide_ddp._rank(override)

    def test_worker_refuses_to_replace_a_stale_output(self):
        env = {'RANK': '0', 'LOCAL_RANK': '0', 'WORLD_SIZE': '4', 'LOCAL_WORLD_SIZE': '4'}
        with TemporaryDirectory() as temp, patch.dict('os.environ', env):
            request = _request(Path(temp))
            output = Path(request['output'])
            output.write_text('old receipt', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'requires fresh'):
                wide_ddp.train_request(request)
            self.assertEqual(output.read_text(encoding='utf-8'), 'old receipt')

    def test_coverage_rejects_duplicate_missing_or_reordered_examples(self):
        rows = _request(Path('/unused'))['rows']
        for bad_indices in ([0], [0, 0], [4, 0], [0, 5]):
            reports = [{'indices': [rank, rank + 4]} for rank in range(4)]
            reports[0]['indices'] = bad_indices
            with self.subTest(indices=bad_indices), self.assertRaisesRegex(RuntimeError, 'exactly once'):
                wide_ddp._coverage(rows, reports, 10)

    def test_mocked_legacy_rank_fits_use_one_synchronized_wave_per_update(self):
        with TemporaryDirectory() as temp:
            request = _request(Path(temp))
            for rank in (1, 2, 3, 0):
                self._assert_mocked_rank_fit(request, rank)

    def test_mocked_batch16_fits_use_four_waves_then_one_synchronized_tail(self):
        with TemporaryDirectory() as temp:
            request = _request(Path(temp), count=228, batch_size=16)
            for rank in (1, 2, 3, 0):
                self._assert_mocked_rank_fit(request, rank)

    def test_final_wave_synchronizes_even_in_a_multiwave_tail(self):
        with TemporaryDirectory() as temp:
            self._assert_mocked_rank_fit(_request(Path(temp), count=28, batch_size=16), 0)

    def test_uneven_wave_uses_dummies_only_on_missing_ranks_and_preserves_real_counts(self):
        # Cover one to three additions to the original 228 rows, a tail with
        # four waves, and tails where some ranks have no real rows in the step.
        for count in (229, 230, 231, 31, 17, 1):
            with self.subTest(count=count), TemporaryDirectory() as temp:
                request = _request(Path(temp), count=count, batch_size=16, allow_uneven_tail=True)
                request['config']['learning_rate'] = 1e-4
                for rank in (1, 2, 3, 0):
                    self._assert_mocked_rank_fit(request, rank)

    def test_invalid_loss_aborts_every_rank_before_synchronized_backward(self):
        for index, value in ((1, float('inf')), (7, -1), (19, float('nan'))):
            with self.subTest(index=index, value=value), TemporaryDirectory() as temp:
                request = _request(Path(temp), count=20, batch_size=16)
                for rank in range(4):
                    self._assert_mocked_rank_fit(request, rank, invalid=(index, value))

    def test_invalid_real_or_dummy_loss_aborts_all_ranks_at_uneven_tail(self):
        for index, value in ((227, float('nan')), (228, float('inf')), (230, float('inf')),
                             (230, float('nan')), (230, -1)):
            with self.subTest(index=index, value=value), TemporaryDirectory() as temp:
                request = _request(Path(temp), count=229, batch_size=16, allow_uneven_tail=True)
                for rank in range(4):
                    self._assert_mocked_rank_fit(request, rank, invalid=(index, value))

    def _assert_mocked_rank_fit(self, request, rank, invalid=None):
        rows = request['rows']
        batch_size = request['config'].get('training_global_batch_size', 4)
        batches = [range(start, min(start + batch_size, len(rows))) for start in range(0, len(rows), batch_size)]
        encoded = [LoRAEngine(request['config'])._encode_training_row(CharacterTokenizer(), row) for row in rows]
        input_counts = [len(ids) for ids, _ in encoded]
        label_counts = [sum(label != -100 for label in labels[1:]) for _, labels in encoded]

        def wave_limit(batch):
            return batch.start + ((len(batch) + 3) // 4) * 4

        # Deliberately large dummy losses to detect accidental inclusion.
        numbers = [0.25 + i * 0.5 for i in range(len(rows))] + [10_000.0] * (wave_limit(batches[-1]) - len(rows))
        invalid_step = None
        if invalid is not None:
            index, value = invalid
            numbers[index] = value
            invalid_step = index // batch_size + 1
        completed = len(batches) if invalid_step is None else invalid_step - 1
        digest = sha256(b'adapter').hexdigest()
        device = f'cuda:{rank}'
        adapter_path = Path(request['options']['output']) / 'adapter'
        worker_output = Path(request['output'])
        events = []
        unsynced = False
        forwards = iter(range(rank, wave_limit(batches[-1]), 4))
        count_reductions, loss_reductions = iter(batches), iter(batches)

        def weighted(indices):
            return sum((numbers[i] if numbers[i] >= 0 else float('nan')) * label_counts[i] for i in indices)

        @contextmanager
        def no_sync():
            nonlocal unsynced
            self.assertFalse(unsynced)
            unsynced = True
            try:
                yield
            finally:
                unsynced = False

        def invoke(**kwargs):
            index = next(forwards)
            events.append(('forward', index, unsynced))
            is_real = index < len(rows)
            if is_real:
                ids, labels = encoded[index]
            else:
                eos = CharacterTokenizer.eos_token_id
                ids, labels = [eos, eos], [-100, eos]
            self.assertEqual(kwargs, dict(input_ids=[ids], attention_mask=[[1] * len(ids)],
                                          labels=[labels], use_cache=False))

            def backward(scale):
                events.append(('backward', index, unsynced))
                batch = batches[index // batch_size]
                if is_real:
                    self.assertAlmostEqual(scale, 4 * label_counts[index] / sum(label_counts[i] for i in batch))
                else:
                    self.assertEqual(scale, 0.0)
                    self.assertFalse(unsynced)

            return SimpleNamespace(loss=Loss(numbers[index], backward))

        def reduce(stats):
            self.assertFalse(unsynced)
            if isinstance(stats, Stats):
                batch = next(count_reductions)
                events.append(('reduce_counts', batch.start))
                local = batch[rank::4]
                self.assertEqual(stats, [len(local), sum(input_counts[i] for i in local),
                                         sum(label_counts[i] for i in local)])
                stats[:] = [len(batch), sum(input_counts[i] for i in batch), sum(label_counts[i] for i in batch)]
            else:
                batch = next(loss_reductions)
                events.append(('reduce_loss', batch.start))
                invalid_dummy_ranks = {i % 4 for i in range(batch.stop, wave_limit(batch))
                                       if numbers[i] < 0 or not math.isfinite(numbers[i])}
                local_sum = weighted(batch[rank::4])
                if math.isnan(local_sum) or rank in invalid_dummy_ranks:
                    self.assertTrue(math.isnan(stats.item()))
                else:
                    self.assertAlmostEqual(stats.item(), local_sum)
                stats.number = float('nan') if invalid_dummy_ranks else weighted(batch)

        def gather(reports, payload):
            self.assertEqual(payload, {'indices': list(range(rank, len(rows), 4)), 'digest': digest, 'peak': 10 + rank})
            reports[:] = [{'indices': list(range(r, len(rows), 4)), 'digest': digest, 'peak': 10 + r} for r in range(4)]

        def tensor(values, **kwargs):
            self.assertEqual(kwargs['device'], device)
            if kwargs.get('dtype') == 'int64':
                return Stats(values)
            return values

        trainable = Mock(device=device, requires_grad=True, grad=object())
        trainable.detach.return_value.float.return_value.cpu.return_value.numpy.return_value.tobytes.return_value = (
            b'adapter')
        frozen = Mock(device=device, requires_grad=False)
        base = Mock(config=SimpleNamespace(), parameters=lambda: iter((trainable, frozen)))
        base.save_pretrained.side_effect = lambda path, **kwargs: path.mkdir(parents=True)
        ddp = Mock(module=base, side_effect=invoke)
        ddp.no_sync.side_effect = no_sync
        ddp_factory = Mock(return_value=ddp)
        lora_config = Mock()
        optimizer = Mock()
        optimizer.zero_grad.side_effect = lambda **kwargs: events.append(('zero_grad', kwargs))
        optimizer.step.side_effect = lambda: events.append(('step',))
        torch = SimpleNamespace(manual_seed=Mock(), tensor=tensor, ones=lambda dims, **_: [[1] * dims[1]],
            long='long', float64='float64', int64='int64', optim=SimpleNamespace(AdamW=Mock(return_value=optimizer)),
            cuda=SimpleNamespace(max_memory_allocated=lambda d: 10 + rank), nn=SimpleNamespace(utils=SimpleNamespace(
                clip_grad_norm_=Mock(side_effect=lambda *args, **kwargs: events.append(('clip',))))))
        dist = SimpleNamespace(all_reduce=reduce, all_gather_object=Mock(side_effect=gather), broadcast=Mock())
        stderr = StringIO()
        with (patch.dict('sys.modules', {'torch.nn.parallel': SimpleNamespace(DistributedDataParallel=ddp_factory),
               'peft': SimpleNamespace(LoraConfig=lora_config, get_peft_model=lambda model, config: model)}),
              patch.object(LoRAEngine, '_load', return_value=(base, CharacterTokenizer())) as load,
              redirect_stderr(stderr)):
            if invalid_step is None:
                wide_ddp._fit(request, len(batches), rank, device, torch, dist)
            else:
                with self.assertRaisesRegex(ValueError, f'Invalid distributed training loss at step {invalid_step}'):
                    wide_ddp._fit(request, len(batches), rank, device, torch, dist)

        load.assert_called_once_with(request['ref'], train=True, cuda_index=rank)
        torch.manual_seed.assert_called_once_with(23)
        dist.broadcast.assert_called_once_with(trainable.detach.return_value, src=0)
        self.assertFalse(base.config.use_cache)
        base.gradient_checkpointing_enable.assert_called_once_with(gradient_checkpointing_kwargs={
            'use_reentrant': False})
        lora_config.assert_called_once_with(r=8, lora_alpha=16, lora_dropout=0.0,
            target_modules=_QWEN35_MOE_TARGETS, task_type='CAUSAL_LM')
        ddp_factory.assert_called_once_with(base, device_ids=[rank], output_device=rank, init_sync=False,
            broadcast_buffers=False, find_unused_parameters=False, gradient_as_bucket_view=True)
        learning_rate = request['config'].get('learning_rate', 2e-4)
        torch.optim.AdamW.assert_called_once_with([trainable], lr=learning_rate)
        self.assertEqual(optimizer.step.call_count, completed)
        self.assertEqual(torch.nn.utils.clip_grad_norm_.call_count, completed)
        if completed:
            torch.nn.utils.clip_grad_norm_.assert_called_with([trainable], 1.0, error_if_nonfinite=True)
        expected = []
        for step, batch in enumerate(batches, start=1):
            expected.extend([('reduce_counts', batch.start), ('zero_grad', {'set_to_none': True})])
            local_waves = range(batch.start + rank, wave_limit(batch), 4)
            for index in local_waves:
                unsynced = index != local_waves[-1]
                expected.append(('forward', index, unsynced))
                if not unsynced:
                    expected.append(('reduce_loss', batch.start))
                    if step == invalid_step:
                        break
                expected.append(('backward', index, unsynced))
            if step == invalid_step:
                break
            expected.extend([('clip',), ('step',)])
        self.assertEqual(events, expected)
        self.assertEqual(ddp.no_sync.call_count,
                         sum(event[0] == 'forward' and event[2] for event in expected))

        logs = [json.loads(line) for line in stderr.getvalue().splitlines()]
        if rank == 0:
            self.assertEqual([(event['step'], event['microsteps'], event['examples_seen'],
                               event['input_tokens_seen'], event['completion_tokens_seen']) for event in logs],
                             [(step, (batch.stop + 3) // 4, batch.stop, sum(input_counts[:batch.stop]),
                               sum(label_counts[:batch.stop])) for step, batch in enumerate(batches[:completed], 1)])
            for event, batch in zip(logs, batches[:completed], strict=True):
                self.assertAlmostEqual(event['loss'], weighted(batch) / sum(label_counts[i] for i in batch))
        else:
            self.assertEqual(logs, [])
        self.assertNotIn('private-', stderr.getvalue())
        if invalid_step is not None:
            dist.all_gather_object.assert_not_called()
        else:
            dist.all_gather_object.assert_called_once()
        if rank or invalid_step is not None:
            base.save_pretrained.assert_not_called()
            self.assertFalse(worker_output.exists())
            self.assertFalse(adapter_path.exists())
            self.assertFalse((adapter_path.parent / 'training.json').exists())
            return
        base.save_pretrained.assert_called_once_with(adapter_path, save_embedding_layers=False)
        self.assertIsNone(json.loads(worker_output.read_text(encoding='utf-8')))
        receipt = json.loads((adapter_path.parent / 'training.json').read_text(encoding='utf-8'))
        expected_metrics = dict(steps=len(batches), microsteps=(len(rows) + 3) // 4, microsteps_unit='global_waves',
            world_size=4, effective_batch_size=batch_size, final_batch_size=(len(rows) - 1) % batch_size + 1,
            samples=len(rows), learning_rate=learning_rate,
            examples_seen=len(rows), completion_tokens_seen=sum(label_counts), peak_allocated_bytes=13,
            loss_normalization='global_completion_tokens', supervision_label_selection=wide_ddp.LABEL_SELECTION)
        self.assertEqual({key: receipt[key] for key in expected_metrics}, expected_metrics)
        self.assertAlmostEqual(receipt['last_loss'], weighted(batches[-1]) / sum(label_counts[i] for i in batches[-1]))
        self.assertAlmostEqual(receipt['token_weighted_loss'], weighted(range(len(rows))) / sum(label_counts))
        problems = len({row['problem_id'] for row in rows})
        self.assertEqual(receipt['coverage'], {'distinct_problem_ids_seen': problems,
            'distinct_problem_ids_available': problems, 'distinct_rollout_ids_seen': len(rows),
            'distinct_rollout_ids_available': len(rows), 'input_tokens_seen': sum(input_counts)})
        self.assertNotIn('private-', json.dumps(receipt))


if __name__ == '__main__':
    unittest.main()
