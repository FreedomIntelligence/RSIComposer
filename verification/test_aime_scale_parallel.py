"""Exercise wide-only parallel scoring with CPU-only fake generation engines."""
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsicomposer.algorithms.meta_rsi import aime_scale_parallel as parallel
from rsicomposer.algorithms.meta_rsi import aime_scale_probe as probe
from rsicomposer.labs.math.verifiers import CompetitionIntegerVerifier


_ADAPTER = Path('fake-wide-checkpoint/adapter')
_CORRECT = {0, 7, 14, 15, 26, 32, 46, 59}
_OTHER_REPLIES = (
    r'\boxed{321}', 'no final box',
    {'status': 'truncated', 'finish_reason': 'length', 'completion': r'\boxed{003}'},
    {'status': 'truncated', 'finish_reason': 'prompt_budget', 'completion': None},
)


def _problems(count):
    verifier = CompetitionIntegerVerifier(maximum=999)
    return [SimpleNamespace(prompt=f'problem {i}', verifier=verifier, expected=3) for i in range(count)]


class _Engine:
    def __init__(self, barrier=None):
        self.calls = []
        self.barrier = barrier

    def generate(self, prompts, count, **settings):
        positions = [int(row['prompt'][-1]['content'].removeprefix('problem ')) for row in prompts]
        self.calls.append((positions, count, settings))
        if self.barrier is not None:
            # The fixture cannot proceed unless all four calls overlap.
            self.barrier.wait(timeout=5)
        return [[r'\boxed{003}' if i in _CORRECT else _OTHER_REPLIES[i % 4]] for i in positions]


class AimeScaleParallelTest(unittest.TestCase):
    def test_four_concurrent_requests_use_same_adapter_and_restore_input_order(self):
        problems = _problems(60)
        barrier = Barrier(4)
        engines = [_Engine(barrier) for _ in range(4)]
        # Make the collection order deterministically different from input order.
        with patch.object(parallel, 'as_completed', side_effect=lambda futures: reversed(tuple(futures))):
            result = parallel.evaluate_parallel(engines, problems, _ADAPTER)

        self.assertEqual(result, probe.evaluate(_Engine(), problems, _ADAPTER))
        self.assertEqual(result, {
            'count': 60, 'correct': 8, 'truncated': 24, 'invalid_format': 15,
            'correctness': [i in _CORRECT for i in range(60)],
        })
        for index, engine in enumerate(engines):
            (positions, count, settings), = engine.calls
            self.assertEqual(positions, list(range(index * 15, (index + 1) * 15)))
            self.assertEqual(count, 1)
            self.assertEqual(settings, dict(model={'checkpoint': _ADAPTER}, harness=None,
                                            round_number=0, sample=False, temperature=0.0))
            self.assertIs(settings['model']['checkpoint'], _ADAPTER)

    def test_uneven_shards_stay_contiguous_and_balanced(self):
        engines, problems = [_Engine() for _ in range(4)], _problems(11)
        result = parallel.evaluate_parallel(engines, problems, _ADAPTER)
        self.assertEqual([engine.calls[0][0] for engine in engines],
                         [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10]])
        self.assertEqual(result, probe.evaluate(_Engine(), problems, _ADAPTER))

    def test_reject_invalid_launch_configuration_before_generation(self):
        engines, problems = [_Engine() for _ in range(4)], _problems(4)
        for candidate, cohort, adapter, message in (
            (engines[:3], problems, _ADAPTER, 'four distinct'),
            ([engines[0]] * 4, problems, _ADAPTER, 'four distinct'),
            (engines, problems, None, 'wide adapter'),
            (engines, problems[:3], _ADAPTER, 'four nonempty'),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                parallel.evaluate_parallel(candidate, cohort, adapter)
        self.assertTrue(all(not engine.calls for engine in engines))

    def test_reject_incomplete_or_inconsistent_shard_reports(self):
        engines = [_Engine() for _ in range(4)]
        valid = dict(count=2, correct=1, truncated=0, invalid_format=0, correctness=[True, False])
        for update, message in (
            ({'extra': 0}, 'result shape'),
            ({'truncated': -1}, 'nonnegative integers'),
            ({'invalid_format': True}, 'nonnegative integers'),
            ({'count': 1}, 'one boolean per input position'),
            ({'correctness': [True]}, 'one boolean per input position'),
            ({'correctness': [1, False]}, 'one boolean per input position'),
            ({'correct': 0}, 'score accounting'),
            ({'truncated': 1, 'invalid_format': 1}, 'score accounting'),
        ):
            with self.subTest(update=update):
                def evaluate(engine, _problems, _adapter):
                    return {**valid, **update} if engine is engines[2] else valid

                with patch.object(probe, 'evaluate', evaluate), self.assertRaisesRegex(RuntimeError, message) as error:
                    parallel.evaluate_parallel(engines, _problems(8), _ADAPTER)
                self.assertIn('[4, 6)', error.exception.__notes__[0])

    def test_worker_error_is_propagated_with_its_shard(self):
        failure = TimeoutError('hosted worker failed')
        engines = [_Engine() for _ in range(4)]
        with patch.object(engines[1], 'generate', side_effect=failure):
            with self.assertRaises(TimeoutError) as error:
                parallel.evaluate_parallel(engines, _problems(8), _ADAPTER)
        self.assertIs(error.exception, failure)
        self.assertIn('[2, 4)', error.exception.__notes__[0])
        self.assertTrue(all(len(engine.calls) == 1 for index, engine in enumerate(engines) if index != 1))


if __name__ == '__main__':
    unittest.main()
