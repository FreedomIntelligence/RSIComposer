"""The Lab side of the paper Harness search: observed failure causes, prompt-size facts and byte budgets.

The search itself (shards, patches, accept rules, merge, winner) runs in the model-driven Controller
(harness_search.py) over the Lab's `register` and `evaluate` receipts.
"""

import json
import operator
import re


# Application-level byte budgets. The backend separately enforces its tokenizer window.
GENOME_BYTES = 2048
ACTIVE_SYSTEM_BYTES = 8192
SIGNATURES = {
    'output_protocol': ('malformed_emission', ('format',)),
    'abstention': ('missing_completion', ('format',)),
    'reasoning_answer_mismatch': ('conflicting_final_answer', ('reasoning', 'verification')),
    'arithmetic_error': ('incorrect_computation', ('reasoning', 'verification')),
    'none': ('wrong_answer_unattributed', ('reasoning', 'knowledge', 'verification')),
    'checkpoint_reconciliation': ('replay_of_prior_repair', ('retention', 'verification')),
}
_EQUALITY = re.compile(
    r'(?:^|(?<=[;\n])|(?<=\. ))\s*(-?\d{1,6})\s*([+*\-])\s*(-?\d{1,6})'
    r'\s*=\s*(-?\d{1,8})(?=\s*$|[.;](?:\s|$))'
)
_CONCLUSION = re.compile(
    r'\b(?:the (?:required |final )?(?:answer|result|value) is|therefore the result is)\s+(-?\d{1,7})[.\s]*$',
    re.I,
)


def signature(row):
    """Earliest *observed* closed-form cause; a wrong answer alone proves no mechanism."""
    if row['correct']:
        return None
    text = (row['completion'] or '').strip()
    if row['status'] == 'invalid_format' and text:
        return 'output_protocol'
    if not text or row['status'] == 'truncated':
        return 'abstention'
    derivation = text.rpartition('\\boxed{')[0].rstrip(' $\n')
    conclusion = _CONCLUSION.search(derivation)
    if conclusion and str(int(conclusion[1])) != str(row['predicted']):
        return 'reasoning_answer_mismatch'
    if any(
        {'+': operator.add, '-': operator.sub, '*': operator.mul}[op](int(a), int(b)) != int(c)
        for a, op, b, c in _EQUALITY.findall(derivation)
    ):
        return 'arithmetic_error'
    # AIME has no distractor answer metadata. Do not invent a cause from the gold label.
    return 'none'


def observe(lab, candidate, problems):
    """Greedy solves of `problems` by `candidate`, with each item's observed failure cause; no labels."""
    attempts = [batch[0] for batch in lab._generate(candidate, problems, count=1)]
    observations = []
    for p, a, v in zip(problems, attempts, lab.verify(problems, attempts), strict=True):
        row = lab.record(p, a, v)
        observations.append(
            {'cause': signature(row), **{k: row[k] for k in ('correct', 'status', 'finish_reason')}}
        )
    return observations


def size(lab, candidate, problems):
    """The prompt-size facts of a candidate's harness: its encoded bytes, the largest system prompt it renders
    over `problems` (the whole prompt for a Lab without system messages) and its exemplar count."""
    h = candidate['harness']
    encoded = json.dumps(h, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()

    def system(problem):
        prompt = lab._prompt(problem, h, candidate['data'])
        return prompt[0]['content'] if isinstance(prompt, list) else prompt

    return {
        'genome_bytes': len(encoded),
        'system_bytes': max(len(system(p).encode()) for p in problems),
        'exemplars': len(h.get('exemplars', ())),
    }


def within_budget(value):
    """The application-level byte budgets; the backend separately enforces its tokenizer window."""
    return value['system_bytes'] <= ACTIVE_SYSTEM_BYTES and value['genome_bytes'] <= GENOME_BYTES
