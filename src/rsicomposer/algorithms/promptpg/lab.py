"""Run one PromptPG selector operation and route the frozen solver.

`train` is the visible training cohort; `test` is sealed. The Host measures the
three test arms through final_evaluations() after the Controller has selected
a selector; test question IDs and per-item results never leave the Lab.
"""

from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import random

from rsicomposer.api import (
    SEALED, TRAIN, ArtifactRef, GenerationRequest, MetricSpec, OperationCall, OperationResult, OperationSpec,
    reject_unknown_options,
)

from ..shared.experiment import ModelCalls, random_state, set_random_state
from .protocol import (
    PROMPT_OPTIONS, TEST_SIZE, TRAIN_SIZE, choice_pairs, load_author, load_cohort, score_answer,
)

ARMS = ('trained', 'random', 'nearest')
EPOCH = {'type': 'integer', 'minimum': 1}
OPERATIONS = {
    'prepare': ('Load the frozen encoder and the training cohort', {'split': {'enum': ['train']}}),
    'train_batch': ('Perform one selector gradient update on training questions', {
        'split': {'enum': ['train']}, 'ids': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1}}),
    'save': ('Persist the current selector for its epoch', {'epoch': EPOCH}),
    'select': ("Record the Controller's selected epoch for the Host's final evaluation", {'epoch': EPOCH}),
    'evaluate': ('Measure the whole test cohort under one arm', {
        'split': {'enum': ['test']}, 'arm': {'enum': list(ARMS)}}),
}
COUNTS = ('seed', 'train_count', 'candidate_count', 'test_count', 'max_output_tokens', 'max_model_calls')


def validate_config(config):
    reject_unknown_options(config, {'source_dir', 'encoder_path', 'learning_rate', *COUNTS},
                           'the PromptPG tabmwp Lab config')
    for key in ('source_dir', 'encoder_path'):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f'PromptPG requires {key}')
    for key in COUNTS:
        if type(config.get(key)) is not int or config[key] < (0 if key == 'seed' else 1):
            raise ValueError(f'PromptPG {key} must be a {"nonnegative" if key == "seed" else "positive"} integer')
    if config['candidate_count'] < 2:
        raise ValueError('PromptPG selects two in-context examples; candidate_count must be at least 2')
    if config['train_count'] + config['candidate_count'] > TRAIN_SIZE or config['test_count'] > TEST_SIZE:
        raise ValueError(f'PromptPG cohorts exceed the TabMWP release ({TRAIN_SIZE} train, {TEST_SIZE} test)')
    rate = config.get('learning_rate')
    if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
        raise ValueError('PromptPG learning_rate must be finite and positive')


class PromptPGLab:
    def __init__(self, context, config):
        self.context, self.config = context, config
        self.calls = ModelCalls(context, config['max_model_calls'])
        self.cache = {}
        self.selector = self.train_ids = self.test_ids = self.test_vectors = None
        self.best = self.selected = None
        self.rng = random.Random(config['seed'] + 10)
        # Artifacts holding the tensors: frozen encodings and initial weights (prepared),
        # the latest selector/optimizer/sampler state (training) and the saved best selector.
        self.prepared = self.training = self.best_ref = None

    def split_roles(self):
        return {'train': TRAIN, 'test': SEALED}

    def evaluation_operations(self):
        return ('evaluate',)

    def primary_metric(self):
        return MetricSpec('accuracy', 'maximize', 'promptpg-tabmwp-normalized-answer')

    def final_evaluations(self):
        if self.selected is None:
            return ()
        return tuple(OperationCall('evaluate', {'split': 'test', 'arm': arm}, call_id=f'promptpg-final-{arm}')
                     for arm in ARMS)

    def state(self):
        # Tensors live in immutable artifacts written when they change; state keeps their refs.
        return {'model_calls': self.calls.count, 'selected': self.selected,
                'cache': [[key, list(pair), passed] for (key, pair), passed in self.cache.items()],
                'rng': random_state(self.rng), 'prepared': self.prepared, 'training': self.training,
                'best': None if self.best is None else [self.best[0], self.best_ref]}

    def restore(self, state):
        if self.selector is not None or self.cache:
            raise RuntimeError('PromptPG state restores into a newly constructed Lab')
        if set(state) != {'model_calls', 'selected', 'cache', 'rng', 'prepared', 'training', 'best'}:
            raise ValueError('Unexpected PromptPG Lab state')
        self.calls.count = state['model_calls']
        self.cache = {(key, tuple(pair)): passed for key, pair, passed in state['cache']}
        set_random_state(self.rng, state['rng'])
        if state['prepared'] is None:
            if state['training'] is not None or state['best'] is not None or state['selected'] is not None:
                raise ValueError('PromptPG selector state without a prepared cohort')
            return
        prepared = self._load(state['prepared'], 'promptpg-prepared')
        train = self._load_cohort()
        if prepared['ids'] != train + self.candidates:
            raise ValueError('PromptPG cohort rebuilt from config differs from the saved encodings')
        self._initialize(prepared['ids'], prepared['encodings'], initial=prepared['initial'])
        self.prepared = state['prepared']
        training = self._load(state['training'], 'promptpg-training')
        self.selector.load_state_dict(training['selector'])
        self.optimizer.load_state_dict(training['optimizer'])
        self.generator.set_state(training['generator'])
        self.training = state['training']
        if state['best'] is not None:
            epoch, self.best_ref = state['best']
            self.best = epoch, self._load(self.best_ref, 'promptpg-selector')
        if state['selected'] is not None:
            if self.best is None or self.best[0] != state['selected']:
                raise ValueError('PromptPG selected epoch has no saved selector')
            self.selector.load_state_dict(self.best[1])
            self.selected = state['selected']

    def _persist(self, value, kind):
        import torch

        buffer = BytesIO()
        torch.save(value, buffer)
        return self.context.artifacts.put(buffer.getvalue(), kind=kind)

    def _load(self, ref, kind):
        import torch

        if not isinstance(ref, ArtifactRef) or ref.kind != kind:
            raise ValueError(f'Expected a {kind} artifact')
        content = self.context.artifacts.read(ref)
        if sha256(content).hexdigest() != ref.digest:
            raise ValueError(f'PromptPG {kind} artifact changed')
        return torch.load(BytesIO(content), weights_only=True)

    def _persist_training(self):
        self.training = self._persist({'selector': self.selector.state_dict(),
                                       'optimizer': self.optimizer.state_dict(),
                                       'generator': self.generator.get_state()}, 'promptpg-training')

    def describe(self):
        # Every operation is a deterministic function of the Lab state restored with the
        # in-flight checkpoint (selector, optimizer, sampler, RNG, cache, budget); repeating
        # one after a crash only adds new immutable artifacts and repeats uncached model calls.
        return tuple(OperationSpec(name, label, {'type': 'object', 'properties': fields, 'required': list(fields),
                                                 'additionalProperties': False}, idempotent=True)
                     for name, (label, fields) in OPERATIONS.items())

    def _admit(self, name, request):
        if name not in OPERATIONS:
            raise ValueError(f'Unknown PromptPG operation: {name}')
        fields = OPERATIONS[name][1]
        if not isinstance(request, dict) or set(request) != set(fields):
            raise ValueError(f'PromptPG {name} takes exactly {", ".join(fields)}')
        for key, schema in fields.items():
            value = request[key]
            if (('enum' in schema and value not in schema['enum'])
                    or (schema.get('type') == 'integer' and (type(value) is not int or value < 1))
                    or (schema.get('type') == 'array' and (not isinstance(value, list) or not value
                        or any(not isinstance(item, str) for item in value)))):
                raise ValueError(f'Invalid PromptPG {name} {key}')
        if name == 'prepare' and self.train_ids is not None:
            raise ValueError('PromptPG can only be prepared once')
        if name in ('train_batch', 'save') and (self.train_ids is None or self.selected is not None):
            raise ValueError(f'PromptPG {name} runs between prepare and select')
        if name == 'train_batch' and (len(set(request['ids'])) != len(request['ids'])
                                      or not set(request['ids']) <= self.train_ids):
            raise ValueError('PromptPG training batches hold distinct training question IDs')
        if name == 'select' and (self.best is None or self.best[0] != request['epoch'] or self.selected is not None):
            raise ValueError('No matching saved PromptPG selector')
        if name == 'evaluate' and self.selected is None:
            raise ValueError('PromptPG evaluates only after the Controller has selected a selector')

    def execute(self, call):
        self._admit(call.name, call.arguments)
        data, artifacts = getattr(self, call.name)(call.arguments)
        return OperationResult(f'PromptPG {call.name}', artifacts, False,
                               data={'request': call.arguments, **data})

    def _load_cohort(self):
        source, self.questions, train, self.candidates, self.test_ids = load_cohort(self.config)
        self.train_ids = set(train)
        self.author, self.scorer = (load_author(source, name) for name in ('base_prompt', 'utilities'))
        return train

    def _encode(self, ids):
        import torch
        from transformers import AutoModel, AutoTokenizer

        encoder_path = Path(self.config['encoder_path']).resolve(strict=True)
        tokenizer = AutoTokenizer.from_pretrained(encoder_path, local_files_only=True)
        encoder = AutoModel.from_pretrained(encoder_path, local_files_only=True).eval().requires_grad_(False)
        chunks = []
        with torch.inference_mode():
            for start in range(0, len(ids), 16):
                texts = [self.author.create_example_from_pid(key, self.questions, PROMPT_OPTIONS, test=True)
                         for key in ids[start:start + 16]]
                tokens = tokenizer(texts, max_length=512, truncation=True, padding=True, return_tensors='pt')
                chunks.append(encoder(**tokens).last_hidden_state[:, 0, :])
        return torch.cat(chunks)

    def _initialize(self, ids, encoded, *, initial=None):
        """Build the selector over frozen encodings; initial weights come from the seed or a save."""
        import torch

        self.encodings = dict(zip(ids, encoded, strict=True))
        self.candidate_vectors = torch.stack([self.encodings[key] for key in self.candidates])
        hidden = self.candidate_vectors.shape[1]
        self.generator = torch.Generator()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.config['seed'])
            self.selector = torch.nn.Linear(hidden, hidden)
            self.generator.set_state(torch.get_rng_state())
        if initial is None:
            self.initial = {name: value.detach().clone() for name, value in self.selector.state_dict().items()}
            self.prepared = self._persist({'ids': list(ids), 'encodings': encoded, 'initial': self.initial},
                                          'promptpg-prepared')
        else:
            self.initial = initial
            self.selector.load_state_dict(initial)
        self.optimizer = torch.optim.Adam(self.selector.parameters(), lr=self.config['learning_rate'])

    def prepare(self, request):
        train = self._load_cohort()
        ids = train + self.candidates
        self._initialize(ids, self._encode(ids))
        self._persist_training()
        ref = self.context.artifacts.put(json.dumps({'train': train, 'candidates': self.candidates}).encode(),
                                         kind='promptpg-cohorts')
        return {'train': train}, (ref,)

    def score(self, ids, pairs):
        for key, pair in zip(ids, pairs, strict=True):
            cache_key = key, tuple(pair)
            if cache_key in self.cache:
                continue
            prompt = self.author.build_prompt(self.questions, [self.candidates[i] for i in reversed(pair)],
                                              key, PROMPT_OPTIONS)
            prompt += '\nSolve the final question. End on its own line with The answer is followed by the answer.'
            model = self.context.roles['actor']
            text = self.calls.text(GenerationRequest('actor', model, prompt,
                                   temperature=0, top_p=1, max_output_tokens=self.config['max_output_tokens']))
            self.cache[cache_key] = score_answer(text, self.questions[key], self.scorer)
        return [self.cache[key, tuple(pair)] for key, pair in zip(ids, pairs, strict=True)]

    def train_batch(self, request):
        import torch

        ids = request['ids']
        x = torch.stack([self.encodings[key] for key in ids])
        scores = self.selector(x) @ self.selector(self.candidate_vectors).T
        log_probs = scores.log_softmax(dim=1)
        pairs = torch.multinomial(log_probs.detach().exp(), 2, replacement=False, generator=self.generator)
        passed = self.score(ids, pairs.tolist())
        rewards = torch.tensor([1 if item else -1 for item in passed])
        loss = -(log_probs.gather(1, pairs).sum(1) * rewards).sum()
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite PromptPG policy loss')
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self._persist_training()
        return {'correct': sum(passed), 'training_metrics': {'loss': float(loss.detach()), 'correct': sum(passed)}}, ()

    def save(self, request):
        state = {name: value.detach().clone() for name, value in self.selector.state_dict().items()}
        self.best = request['epoch'], state
        self.best_ref = self._persist(state, 'promptpg-selector')
        return {}, (self.best_ref,)

    def select(self, request):
        import torch

        if all(torch.equal(value, self.initial[name]) for name, value in self.best[1].items()):
            raise RuntimeError('The selected PromptPG weights did not change')
        self.selector.load_state_dict(self.best[1])
        self.selected = request['epoch']
        return {}, ()

    def evaluate(self, request):
        import torch

        # Encoded here, inside the Host's sealed evaluation, so that no artifact written
        # outside it holds test data; a resumed run encodes the cohort again.
        if self.test_vectors is None:
            self.test_vectors = self._encode(self.test_ids)
        x = self.test_vectors
        with torch.no_grad():
            if request['arm'] == 'trained':
                scores = self.selector(x) @ self.selector(self.candidate_vectors).T
            else:
                normalize = torch.nn.functional.normalize
                scores = normalize(x) @ normalize(self.candidate_vectors).T
        pairs = choice_pairs(scores.tolist(), request['arm'], self.rng)
        passed = self.score(self.test_ids, pairs)
        evidence = [{'id': key, 'candidate_indices': pair, 'correct': correct}
                    for key, pair, correct in zip(self.test_ids, pairs, passed, strict=True)]
        artifact = self.context.artifacts.put(json.dumps(evidence).encode(), kind='promptpg-heldout')
        return {'correct': sum(passed), 'quality_metrics': {
            'accuracy': sum(passed) / len(passed), 'examples': len(passed)}}, (artifact,)
