"""The pinned author checkout, shared by the Controller and the Lab: generator, data, seeds, artifacts."""

from dataclasses import asdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

from rsicomposer.api import ArtifactRef, GenerationRequest, reject_unknown_options

from ..shared.experiment import author_checkout


AUTHOR_REVISION = '218cf0ef1df84b05ce379dd4a8e47f17766733a0'
DATA_SHA256 = 'b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef'
# Each (task, attempt) phase has its own seed, so the two conditions match on
# every call they share even though only one of them reflects.
PHASES = {'tests': 0, 'implement': 1, 'reflect': 2}
# The task prompts are inputs without labels; the hidden tests are held out.
PROMPTS, HIDDEN = 'prompts', 'hidden'


def positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f'Reflexion {name} must be a positive integer')


def positive_section(config, key, fields, owner):
    reject_unknown_options(config.get(key), fields, f'{owner} {key}')
    for field in fields:
        positive(config[key].get(field), f'{key}.{field}')


def validate_common(config, allowed, owner):
    """Reject unknown options and check those both components read: checkout, seed and output cap."""
    reject_unknown_options(config, {'source_dir', 'seed', 'model', *allowed}, owner)
    if not isinstance(config.get('source_dir'), str) or not config['source_dir'].strip():
        raise ValueError(f'{owner} requires source_dir')
    if type(config.get('seed')) is not int or config['seed'] < 0:
        raise ValueError('Reflexion seed must be a nonnegative integer')
    positive_section(config, 'model', ('max_output_tokens',), owner)


def author_source(source_dir):
    """The checkout's programming_runs directory, verified clean at the pinned revision."""
    return author_checkout(source_dir, AUTHOR_REVISION, 'programming_runs') / 'programming_runs'


def author_generator(source):
    """The author's Python generator, imported from the pinned checkout only."""
    sys.path.insert(0, str(source))
    try:
        import generators
        from generators import generator_factory

        if not Path(generators.__file__).resolve().is_relative_to(source / 'generators'):
            raise RuntimeError('Reflexion generator imported outside the pinned author checkout')
        return generator_factory('py')
    finally:
        sys.path.remove(str(source))


def load_tasks(source, count):
    """The first count problems of the official HumanEval release shipped with the checkout."""
    dataset = source / 'human-eval/data/HumanEval.jsonl.gz'
    if sha256(dataset.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError('Unexpected HumanEval release digest')
    with gzip.open(dataset, 'rt', encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if len(rows) != 164 or len({row['task_id'] for row in rows}) != 164 or not 1 <= count <= len(rows):
        raise ValueError('Invalid official HumanEval cohort')
    return rows[:count]


def phase_seed(seed, task, attempt, phase):
    return (seed + task * 100 + attempt * 5 + PHASES[phase]) % 2**32


def read_value(artifacts, value, kind):
    ref = ArtifactRef(**value)
    if ref.kind != 'reflexion-' + kind:
        raise ValueError('Unexpected Reflexion artifact type')
    return json.loads(artifacts.read(ref))


def write_value(artifacts, value, kind):
    """Store a JSON value as an immutable, content-addressed artifact."""
    return artifacts.put(json.dumps(value, ensure_ascii=False, allow_nan=False).encode(), kind='reflexion-' + kind)


class AuthorModel:
    """The author generator's chat-model protocol over one accounted host model route.

    The author passes its own decode (temperature, max_tokens, stop); the run
    config caps the output length, and the seed is fixed by the caller's phase.
    """
    is_chat = True

    def __init__(self, calls, role, model, *, seed, max_output_tokens):
        self.calls, self.role, self.model = calls, role, model
        self.seed, self.max_output_tokens = seed, max_output_tokens
        self.name = model.model_id

    def _text(self, prompt, messages, temperature, max_tokens, stop):
        return self.calls.text(GenerationRequest(
            self.role, self.model, prompt, messages=messages,
            max_output_tokens=min(max_tokens, self.max_output_tokens),
            temperature=temperature, top_p=1, seed=self.seed, stop=stop))

    def generate_chat(self, messages, max_tokens=1024, temperature=.2, num_comps=1):
        values = [self._text('', tuple(asdict(m) for m in messages), temperature, max_tokens, None)
                  for _ in range(num_comps)]
        return values[0] if num_comps == 1 else values

    def generate(self, prompt, max_tokens=1024, stop_strs=None, temperature=0, num_comps=1):
        values = [self._text(prompt, None, temperature, max_tokens, stop_strs or None) for _ in range(num_comps)]
        return values[0] if num_comps == 1 else values
