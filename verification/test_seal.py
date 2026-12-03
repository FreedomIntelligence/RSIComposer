"""SEAL: the Controller sets how many self-edits per document the Lab keeps."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from rsicomposer.algorithms.seal.controller import SEALController
from rsicomposer.algorithms.seal.lab import SEALLab, top_edits


class Engine:
    """Inner adaptation answers correctly only for self-edits whose text names the answer."""
    name, simulated = 'seal-test-engine', True

    def generate(self, model, prompts, directory, *, sample, seed_offset, temperature=None):
        return [{'completion': f'edit {index % 3}' + (' Paris' if index % 3 else '')}
                for index in range(len(prompts))]

    def adapt(self, model, episodes, directory, *, seed_offset):
        return [{'weights_changed': True, 'steps': 1, 'baseline': ['?'] * len(episode['questions']),
                 'predictions': ['Paris' if 'Paris' in episode['sequences'][0] else '?'] * len(episode['questions'])}
                for episode in episodes]

    def train(self, parent, rows, workers, checkpoint, *, algorithm, seed_offset):
        checkpoint.mkdir(parents=True)
        (checkpoint / 'adapter.safetensors').write_bytes(json.dumps(rows).encode())
        return {'weights_changed': True, 'steps': len(rows)}


def documents(prefix):
    return [{'title': f'{prefix} {index}', 'context': f'{prefix} passage {index}',
             'questions': [{'question': 'Capital?', 'answer': 'Paris'}]} for index in range(2)]


class TopEditsTest(unittest.TestCase):
    def test_keeps_each_documents_best_edits_in_generation_order_on_ties(self):
        rows = [{'doc_index': doc, 'candidate': candidate, 'adapter_mean': reward}
                for doc, candidate, reward in ((0, 0, .2), (0, 1, .9), (0, 2, .9), (1, 0, 0.), (1, 1, 0.))]
        picked = lambda k: [(row['doc_index'], row['candidate']) for row in top_edits(rows, k)]
        self.assertEqual(picked(1), [(0, 1), (1, 0)])
        self.assertEqual(picked(2), [(0, 1), (0, 2), (1, 0), (1, 1)])
        self.assertEqual(len(picked(5)), 5)


class SEALRoundTest(unittest.TestCase):
    def run_round(self, **options):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / 'base').mkdir()
            for name, rows in (('train', documents('learn')), ('heldout', documents('held'))):
                (root / f'{name}.json').write_text(json.dumps(rows))
            lab = SEALLab(SimpleNamespace(data_dir=root / 'run'), {'data_root': str(root)}, engine=Engine())
            controller = SEALController(initial_model='base', train_data='train.json', eval_data='heldout.json',
                                        iterations=1, candidates=3, **options)
            calls, feedbacks = [], ()
            while True:
                decision = controller.decide(SimpleNamespace(feedbacks=feedbacks))
                if decision.kind == 'finish':
                    break
                call, = decision.operations
                result = lab.execute(SimpleNamespace(name=call.name.split('.', 1)[1], arguments=call.arguments))
                self.assertIsNone(result.error)
                calls.append(call)
                feedbacks = (SimpleNamespace(call_id=call.call_id, status=result.status, data=result.data,
                                             simulated=result.simulated),)
            kept = json.loads(Path(next(call for call in calls if call.name == 'seal.train').arguments['dataset']).read_text())
            return controller, calls, kept

    def test_the_controller_sends_top_k_and_the_lab_applies_it(self):
        controller, calls, kept = self.run_round()
        self.assertEqual([call.name for call in calls], [
            'seal.evaluate', 'seal.generate', 'seal.adapt', 'seal.filter', 'seal.train', 'seal.evaluate'])
        self.assertEqual(calls[3].arguments['top_k'], 1)
        self.assertEqual([(row['doc_index'], row['candidate'], row['reward']) for row in kept], [(0, 1, 1.), (1, 1, 1.)])
        self.assertEqual(controller.report()['top_k'], 1)

        _, calls, kept = self.run_round(top_k=2)
        self.assertEqual(calls[3].arguments['top_k'], 2)
        self.assertEqual([(row['doc_index'], row['candidate']) for row in kept], [(0, 1), (0, 2), (1, 1), (1, 2)])

    def test_top_k_is_a_validated_controller_option(self):
        config = {'initial_model': 'base', 'train_data': 'train.json', 'eval_data': 'heldout.json'}
        SEALController.validate_config({**config, 'top_k': 2})
        for bad in (0, True, 1.0):
            with self.assertRaisesRegex(ValueError, 'top_k'):
                SEALController.validate_config({**config, 'top_k': bad})
        with self.assertRaisesRegex(ValueError, 'Unknown seal option'):
            SEALController.validate_config({**config, 'keep': 2})

    def test_the_lab_requires_top_k(self):
        with tempfile.TemporaryDirectory() as root:
            lab = SEALLab(SimpleNamespace(data_dir=Path(root) / 'run'), {'data_root': root}, engine=Engine())
            self.assertEqual(next(spec for spec in lab.describe() if spec.name == 'filter').input_schema['required'],
                             ['round', 'model', 'dataset', 'top_k'])
            self.assertNotIn('select', {spec.name for spec in lab.describe()})


if __name__ == '__main__':
    unittest.main()
