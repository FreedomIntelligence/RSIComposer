"""SEAL general-knowledge adaptation (Zweiger et al., 2025).

Port of the open-source top-k self-edit / TTT / outer-SFT pipeline. The
local profile uses deterministic SQuAD token F1 instead of a paid GPT grader.
Prompts and sequence construction derive from the pinned upstream below.

Source: https://github.com/Continual-Intelligence/SEAL/tree/6d9c9f9ee392c6cc618e771f399d436d190f6ca4
RSIComposer changes: registered Lab, isolated workers, local and paper profiles.

SEAL prompts, sequence construction and training recipes are adapted from
Continual-Intelligence/SEAL, commit 6d9c9f9ee392c6cc618e771f399d436d190f6ca4.

MIT License

Copyright (c) 2025 Adam Zweiger

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from rsicomposer.api import reject_unknown_options
import math
import re
import string
from collections import Counter

from rsicomposer.algorithms.shared.weight_lab import WeightTrainingLab
from rsicomposer.api import MetricSpec

from .engine import SEALReferenceEngine, validate_reference_engine

EDIT_PROMPT = ("Let's read the following passage and produce a list of implications "
               "derived directly or indirectly from the content.\n\nPassage:\n{title}\n{context}\n\nImplications:\n")
ANSWER_PROMPT = "Let's answer a question directly and concisely.\nQuestion: Topic: {title}\n{question}\nAnswer:\n"


def train_sequences(completion, context, title, *, split_newlines=False):
    marker = re.search(r'\nImplications:\s*', completion)
    if marker:
        completion = completion[marker.end():].lstrip()
    segments = [part.strip() for part in completion.split('---') if part.strip()] or [completion.strip()]
    if split_newlines:
        if re.search(r'Question\s+\d+:', completion) and re.search(r'Answer\s*:', completion):
            segments = re.split(r'\n(?=Question\s+\d+:)', completion.strip())
            if not segments[0].lstrip().startswith('Question'):
                segments[0] = 'Question 1: ' + segments[0].strip()
        else:
            segments = [line.strip() for part in segments for line in part.splitlines() if line.strip()]
            if len(segments) > 1 and segments[1].startswith('1.'):
                segments = segments[1:]
    return [title + '\n' + part for part in segments[:30] if part.strip()] + [title + '\n' + context.strip()]


def normalize_answer(text):
    text = ''.join(c for c in text.lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def squad_scores(prediction, gold):
    p, g = normalize_answer(prediction).split(), normalize_answer(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    f1 = 2 * common / (len(p) + len(g)) if p and g else float(p == g)
    return {'exact_match': float(p == g), 'f1': f1}


def top_edits(rows, top_k):
    """Each document's top_k self-edits by reward; equal rewards keep generation order."""
    documents = {}
    for row in rows:
        documents.setdefault(row['doc_index'], []).append(row)
    return [row for edits in documents.values()
            for row in sorted(edits, key=lambda edit: -edit['adapter_mean'])[:top_k]]


def validate_config(config):
    allowed = {'data_root', 'output_subdir', 'inference_python', 'training_python',
               'seed', 'max_length', 'max_tokens', 'lora_rank', 'inner_rank', 'inner_epochs',
               'outer_epochs', 'batch_size', 'inner_lr', 'outer_lr', 'gradient_checkpointing',
               'temperature', 'enforce_eager', 'gpu_memory_utilization', 'inference_cuda_home', 'training_cuda_home',
               'profile', 'split_newlines', 'adaptation_seeds', 'evaluation_seeds',
               'inner_max_length', 'outer_gradient_accumulation_steps'}
    reject_unknown_options(config, allowed, 'the SEAL Lab config')
    validate_reference_engine(config)
    if config.get('profile', 'reference') not in {'reference', 'paper'}:
        raise ValueError('SEAL profile must be reference or paper')
    if type(config.get('split_newlines', False)) is not bool:
        raise ValueError('split_newlines must be boolean')
    for key in ('adaptation_seeds', 'evaluation_seeds', 'inner_max_length', 'outer_gradient_accumulation_steps'):
        if key in config and (type(config[key]) is not int or config[key] < 1):
            raise ValueError(f'{key} must be a positive integer')
    if config.get('profile') == 'paper':
        from rsicomposer.algorithms.seal.engine import validate_paper_engine
        validate_paper_engine(config)


class SEALLab(WeightTrainingLab):
    method = 'seal'
    engine_methods = ('generate', 'adapt', 'train')
    fields = {'evaluate': {'dataset': 'string', 'split': 'string'},
              'generate': {'dataset': 'string', 'samples_per_prompt': 'integer',
                           'temperature': 'number', 'condition': 'string'},
              'adapt': {'dataset': 'string'}, 'filter': {'dataset': 'string', 'top_k': 'integer'},
              'train': {'dataset': 'string'}}

    def __init__(self, context, config, *, scorer=None, scorer_name=None, **kwargs):
        if config.get('profile') == 'paper':
            from rsicomposer.algorithms.seal.engine import PAPER_DEFAULTS, SEALTrainerEngine
            from rsicomposer.algorithms.seal.grader import SEALSemanticGrader
            config = {**PAPER_DEFAULTS, **config}
            validate_config(config)
            if scorer is None:
                scorer = SEALSemanticGrader(context)
                scorer_name = scorer.name
            if kwargs.get('engine') is None:
                kwargs['engine'] = SEALTrainerEngine(config)
        validate_config(config)
        if scorer is not None and (not callable(scorer) or not isinstance(scorer_name, str) or not scorer_name.strip()):
            raise TypeError('Custom SEAL scorer must be callable with an explicit name/version')
        self.scorer = scorer or squad_scores
        self.scorer_name = scorer_name or 'squad-em-f1-v1'
        if kwargs.get('engine') is None:
            kwargs['engine'] = SEALReferenceEngine(config)
        super().__init__(context, config, **kwargs)
        self.eval_contexts = self.eval_ref = None

    def primary_metric(self):
        if self.config.get('profile') == 'paper':
            return MetricSpec('adapted_accuracy', 'maximize', 'seal-semantic-grader'
                if self.scorer_name == 'seal-gpt-4.1-semantic-v1' else self.scorer_name)
        return MetricSpec('adapted_f1', 'maximize', 'squad-token-f1'
            if self.scorer_name == 'squad-em-f1-v1' else self.scorer_name)

    def _extra_state(self):
        # The round-0 evaluation fixes the held-out documents and data identity.
        return {'eval_contexts': None if self.eval_contexts is None else set(self.eval_contexts),
                'eval_ref': self.eval_ref}

    def _restore_extra(self, state):
        self.eval_contexts = None if state['eval_contexts'] is None else set(state['eval_contexts'])
        self.eval_ref = None if state['eval_ref'] is None else tuple(state['eval_ref'])

    def _documents(self, ref):
        rows = self.read(ref)
        if not isinstance(rows, list) or not rows or any(
                not isinstance(r, dict) or any(not isinstance(r.get(k), str) or not r[k].strip()
                for k in ('title', 'context')) or not isinstance(r.get('questions'), list) or not r['questions']
                or any(not isinstance(q, dict) or any(not isinstance(q.get(k), str) or not q[k].strip()
                for k in ('question', 'answer')) for q in r['questions']) for r in rows):
            raise ValueError('Expected nonempty SQuAD document list with questions')
        if len({r['context'].strip() for r in rows}) != len(rows):
            raise ValueError('Duplicate documents')
        return rows

    def _generate(self, args):
        docs = self._documents(args['dataset'])
        if self.eval_contexts is None or self.eval_contexts & {r['context'].strip() for r in docs}:
            raise ValueError('Missing baseline or overlapping learning/evaluation documents')
        prompts = [EDIT_PROMPT.format(**doc) for doc in docs for _ in range(args['samples_per_prompt'])]
        generated = self.engine.generate(str(self.path(args['model'])), prompts,
            self.root / f'round-{args["round"]}' / 'generation-workers', sample=True, seed_offset=args['round'], temperature=args['temperature'])
        rows = [{**doc, 'doc_index': i, 'candidate': k, 'prompt': prompts[i * args['samples_per_prompt'] + k],
                 'completion': generated[i * args['samples_per_prompt'] + k]['completion']}
                for i, doc in enumerate(docs) for k in range(args['samples_per_prompt'])]
        return self.write('generate', args['round'], rows)

    def _episodes(self, rows, repeats=1):
        return [{'index': i * repeats + repeat,
                 'seed': self.config.get('seed', 73) + i * repeats + repeat,
                 'sequences': train_sequences(r['completion'], r['context'], r['title'],
                     split_newlines=self.config.get('split_newlines', False)),
                 'questions': [{'prompt': ANSWER_PROMPT.format(title=r['title'], **q)} for q in r['questions']]}
                for i, r in enumerate(rows) for repeat in range(repeats)]

    def _score_adaptations(self, rows, responses, repeats=1):
        if len(responses) != len(rows) * repeats:
            raise ValueError('Missing or unexpected adaptation seeds')
        output = []
        for i, row in enumerate(rows):
            runs = responses[i * repeats:(i + 1) * repeats]
            measured = [self._score_one(row, response) for response in runs]
            first = measured[0]
            if repeats > 1:
                for key in ('scores', 'baseline_scores'):
                    first[key] = [{metric: sum(m[key][j][metric] for m in measured) / repeats
                                   for metric in ('f1', 'exact_match')}
                                  for j in range(len(row['questions']))]
                first['inner_runs'] = runs
                first['adapter_mean'] = sum(m['adapter_mean'] for m in measured) / repeats
            output.append(first)
        return output

    def _score_one(self, row, response):
        if not response['weights_changed'] or response['steps'] < 1:
            raise ValueError('Inner SFT did not update parameters')
        questions = row['questions']
        def score(prediction, question):
            contextual = getattr(self.scorer, 'score_question', None)
            return contextual(prediction, question, row['title']) if contextual else self.scorer(prediction, question['answer'])
        scores = [score(p, q) for p, q in zip(response['predictions'], questions, strict=True)]
        baseline = [score(p, q) for p, q in zip(response['baseline'], questions, strict=True)]
        if any(not isinstance(s, dict) or set(s) != {'f1', 'exact_match'} or any(
                type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in s.values())
                for s in scores + baseline):
            raise ValueError('SEAL scorer must return finite f1/exact_match values between zero and one')
        return {**row, 'inner': response, 'scores': scores, 'baseline_scores': baseline,
                'adapter_mean': sum(s['f1'] for s in scores) / len(scores)}

    def _adapt(self, args):
        rows = self.preceding(args['dataset'], 'generate', args['round'])
        repeats = self.config.get('adaptation_seeds', 1)
        responses = self.engine.adapt(str(self.path(args['model'])), self._episodes(rows, repeats),
            self.root / f'round-{args["round"]}' / 'adaptation-workers', seed_offset=args['round'])
        return {**self.write('adapt', args['round'], self._score_adaptations(rows, responses, repeats)), 'scorer': self.scorer_name}

    def _filter(self, args):
        rows = self.preceding(args['dataset'], 'adapt', args['round'])
        # The Controller sets top_k. The ranking is stable and keeps zero-reward ties, as upstream top-k does.
        accepted = [{'prompt': r['prompt'], 'completion': r['completion'],
                     'doc_index': r['doc_index'], 'candidate': r['candidate'], 'reward': r['adapter_mean']}
                    for r in top_edits(rows, args['top_k']) if r['completion'].strip()]
        return self.write('filter', args['round'], accepted)

    def _train(self, args):
        rows = self.preceding(args['dataset'], 'filter', args['round'])
        return self.train_checkpoint(args, rows)

    def _evaluate(self, args):
        docs = self._documents(args['dataset'])
        ref = (str(self.path(args['dataset'])), self.inputs[str(self.path(args['dataset']))])
        if args['round'] == 0:
            self.eval_contexts = {r['context'].strip() for r in docs}
            self.eval_ref = ref
        elif ref != self.eval_ref:
            raise ValueError('Independent evaluation data changed')
        prompts = [EDIT_PROMPT.format(**doc) for doc in docs]
        outputs = self.engine.generate(str(self.path(args['model'])), prompts,
            self.root / f'round-{args["round"]}' / 'eval-generation-workers', sample=True, seed_offset=10000)
        rows = [{**doc, 'completion': output['completion']} for doc, output in zip(docs, outputs, strict=True)]
        repeats = self.config.get('evaluation_seeds', 1)
        responses = self.engine.adapt(str(self.path(args['model'])), self._episodes(rows, repeats),
            self.root / f'round-{args["round"]}' / 'eval-adaptation-workers', seed_offset=10000)
        measured = self._score_adaptations(rows, responses, repeats)
        scores = [s for r in measured for s in r['scores']]
        baseline = [s for r in measured for s in r['baseline_scores']]
        evidence = self.write('evaluate', args['round'], measured)
        metrics = {'adapted_f1': sum(s['f1'] for s in scores) / len(scores),
                'adapted_em': sum(s['exact_match'] for s in scores) / len(scores),
                'no_adapt_f1': sum(s['f1'] for s in baseline) / len(baseline),
                'questions': len(scores), 'documents': len(rows)}
        if self.config.get('profile') == 'paper':
            metrics = {'adapted_accuracy': sum(sum(s['exact_match'] for s in r['scores']) / len(r['scores']) for r in measured) / len(measured),
                'no_adapt_accuracy': sum(sum(s['exact_match'] for s in r['baseline_scores']) / len(r['baseline_scores']) for r in measured) / len(measured),
                'question_micro_accuracy': metrics['adapted_em'],
                'questions': len(scores), 'documents': len(rows), 'inner_seeds': repeats}
        return {'quality_metrics': metrics, 'evidence': evidence, 'scorer': self.scorer_name}
