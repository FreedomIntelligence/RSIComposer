"""Built-in methods validate their Controller and Lab configs before anything is constructed."""
import inspect
import json
from pathlib import Path
import tomllib
import unittest

from rsicomposer.api import MethodDefinition
from rsicomposer.registry import Registry

ALGORITHMS = Path(__file__).resolve().parents[1] / 'src' / 'rsicomposer' / 'algorithms'
PRESETS = {'funsearch': 'funsearch/configs/evolution.json', 'gepa': 'gepa/configs/aime.toml',
           'opro': 'opro/configs/evolution.json', 'star': 'star/configs/gsm8k.json'}
# Methods without validators yet, with the reason.
UNVALIDATED = {
    'promptpg': 'its validators are added separately',
    'reflexion': 'its validators are added separately',
}


def preset(method, path=None):
    path = path or ALGORITHMS / PRESETS[method]
    raw = tomllib.loads(path.read_text()) if path.suffix == '.toml' else json.loads(path.read_text())
    return raw['framework']['method']['config']


class _Recorder(Registry):
    def __init__(self):
        self.methods = {}
        super().__init__()

    def register_method(self, name, definition):
        super().register_method(name, definition)
        self.methods[name] = definition


def bound_validators(definition):
    """[(Controller validator, {alias: Lab validator})] of each from_factories definition behind a method."""
    names = inspect.getclosurevars(definition.factory).nonlocals
    if 'definitions' in names:
        return [(names['validate_controller'],
                 {alias: lab.validate_config for alias, lab in names['definitions'].items()})]
    # A dispatching factory selects among the from_factories definitions it closes over.
    return [bound for value in names.values() if isinstance(value, MethodDefinition)
            for bound in bound_validators(value)]


class MethodValidatorTest(unittest.TestCase):
    registry = Registry()

    def build(self, method, config):
        return self.registry.build({'method': {'name': method, 'config': config}})

    def rejects(self, method, edit, message):
        config = preset(method)
        edit(config)
        with self.assertRaisesRegex(ValueError, message):
            self.build(method, config)

    def test_presets_validate(self):
        for method in PRESETS:
            for path in sorted((ALGORITHMS / method / 'configs').iterdir()):
                with self.subTest(preset=path.name, method=method):
                    self.build(method, preset(method, path))

    def test_unknown_options_are_rejected(self):
        for method in PRESETS:
            alias, = preset(method)['labs']
            with self.subTest(method=method, part='controller'):
                self.rejects(method, lambda c: c['controller'].update(bogus=1),
                             rf'Unknown option `bogus` in the {method} Controller config')
            with self.subTest(method=method, part='lab'):
                self.rejects(method, lambda c: c['labs'][alias].update(bogus=1),
                             rf'Unknown option `bogus` in the {method} Lab config')

    def test_funsearch_values(self):
        self.rejects('funsearch', lambda c: c['controller'].update(condition='mutation'),
                     'condition must be evolution or frozen_parents')
        self.rejects('funsearch', lambda c: c['controller'].update(samplers=0), 'samplers must be a positive integer')
        self.rejects('funsearch', lambda c: c['controller'].pop('seed'), r'Missing option `seed`')
        self.rejects('funsearch', lambda c: c['labs']['funsearch'].update(heldout_count='200'),
                     'heldout_count must be a positive integer')

    def test_gepa_values(self):
        self.rejects('gepa', lambda c: c['controller']['parameters'].update(minibatch_size=46),
                     'minibatch_size cannot exceed search_count')
        self.rejects('gepa', lambda c: c['controller']['parameters'].update(use_merges=True),
                     r'Unknown option `use_merges` in the gepa Controller config `parameters`\. Did you mean `use_merge`')
        self.rejects('gepa', lambda c: c['labs']['gepa']['model'].update(top_p=0), 'top_p must be in')
        self.rejects('gepa', lambda c: c['labs']['gepa'].update(manifest=''), 'manifest must be a nonempty file path')

    def test_opro_values(self):
        self.rejects('opro', lambda c: c['controller']['parameters'].update(exemplars=17),
                     'exemplars cannot exceed search_count')
        self.rejects('opro', lambda c: c['controller']['parameters'].update(condition='oprp'),
                     'condition must be opro or independent_candidates')
        self.rejects('opro', lambda c: c['labs']['opro']['parameters'].update(instruction_pos='Q_middle'),
                     'instruction_pos must be one of')
        self.rejects('opro', lambda c: c['labs']['opro'].pop('seed'), 'local_adapter qwen-instructions-v1 requires seed')

    def test_star_values(self):
        self.rejects('star', lambda c: c['controller'].update(plain_rounds=5), 'plain_rounds must be an integer')
        self.rejects('star', lambda c: c['labs']['star'].update(max_seconds=60), 'host budget.seconds')
        self.rejects('star', lambda c: c['labs']['star'].update(warmup_steps=0), 'warmup_steps must be a positive')
        self.rejects('star', lambda c: c['labs']['star'].update(engine='vllm'), 'engine must be fixture')

    def test_every_builtin_method_validates_controller_and_labs(self):
        methods = _Recorder().methods
        self.assertLessEqual(UNVALIDATED.keys(), methods.keys())
        for name, definition in methods.items():
            if name in UNVALIDATED:
                continue
            with self.subTest(method=name):
                bound = bound_validators(definition)
                self.assertTrue(bound, 'the method factory binds no from_factories definition')
                for controller, labs in bound:
                    self.assertIsNotNone(controller, 'no Controller validator')
                    self.assertEqual([alias for alias, validator in labs.items() if validator is None], [],
                                     'Labs without a validator')


if __name__ == '__main__':
    unittest.main()
