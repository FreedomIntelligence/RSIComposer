"""A small, proof-carrying replacement for the unreleased AIME synthesis author.

Only known train questions feed it. Construction changes what is asked and
supplies an independent numeric answer; the model never writes its labels.
"""
from dataclasses import replace
from hashlib import sha256
import json
import re
from unicodedata import normalize


KINDS = ('rollout', 'affine')
_MAX_SOURCE_LENGTH = 3500
_TAG = re.compile(r'^aime-affine-v1-([0-9a-f]{24})-([2357])-([1-9][0-9]{0,2})$')
_MULTIPLIERS = (2, 3, 5, 7)


def source_key(problem):
    return sha256(problem.id.encode()).hexdigest()[:24]


def construct(problem, mul, offset):
    if mul not in _MULTIPLIERS or not 1 <= offset <= 999 or len(problem.prompt) > _MAX_SOURCE_LENGTH:
        raise ValueError('Invalid bounded AIME synthesis parameters')
    x = problem.verifier.parse_reference(problem.answer)
    if type(x) is not int or not 0 <= x <= 999:
        raise ValueError('Only AIME-compatible integer train sources may be synthesized')
    ident = f'aime-affine-v1-{source_key(problem)}-{mul}-{offset}'
    question = (f'In the source problem below, let x be the numerical answer. '
                f'Find the remainder when {mul}x + {offset} is divided by 1000. '
                'Return the remainder, not x.\n\nSource problem:\n' + problem.prompt)
    result = (mul * x + offset) % 1000
    derived = replace(problem, id=ident, prompt=question, answer=f'{result:03d}', expected=f'{result:03d}')
    provenance = {'source_id': problem.id, 'rule': 'aime-affine-v1', 'multiplier': mul, 'offset': offset}
    return derived, provenance


def propose(problem, seed, round_number):
    reference = problem.verifier.parse_reference(problem.answer)
    if len(problem.prompt) > _MAX_SOURCE_LENGTH or type(reference) is not int or not 0 <= reference <= 999:
        return None
    payload = f'{seed}:{round_number}:{problem.id}'.encode()
    value = int.from_bytes(sha256(payload).digest()[:8], 'big')
    return construct(problem, _MULTIPLIERS[value % len(_MULTIPLIERS)], 1 + (value // 4) % 999)


def recover(ident, sources):
    match = _TAG.fullmatch(ident)
    if match is None:
        return None
    source, mul, offset = match.groups()
    if source not in sources:
        raise ValueError('Synthesized AIME record is not linked to the pinned train cohort')
    return construct(sources[source], int(mul), int(offset))


# This private, label-free index belongs to the data curator and the Lab, not the
# operator. It is not an embedding service or permission to read sealed rows.
SCREEN = 'aime-private-record-screen/v2'
_HASH = re.compile(r'[0-9a-f]{64}')
_ARITH = re.compile(r'(?:compute|evaluate|calculate|what is|find)\s+(-?\d+)\s*([+*\-])\s*(-?\d+)[?.!\s]*')
_SUBSET = re.compile(r'let s\s*=\s*\{([\d, ]+)\}\. how many (\d+)-element subsets of s have '
                     r'a sum that leaves remainder (\d+) when divided by (\d+)\?')
_WORDS = {'choose':'subset','select':'subset','selection':'subset','subsets':'subset','subcollection':'subset',
          'total':'sum','sums':'sum','mod':'remainder','modulo':'remainder','congruent':'remainder',
          'modulus':'remainder','residue':'remainder','probabilities':'probability','chance':'probability',
          'triangle':'geometry','circle':'geometry','circles':'geometry','angles':'geometry','angle':'geometry',
          'sides':'geometry','vertex':'geometry','vertices':'geometry','digits':'digit','primes':'prime',
          'integers':'integer','permutations':'arrangement','permutation':'arrangement','arrangements':'arrangement',
          'plus':'+','times':'*','minus':'-','multiplied':'*','subtract':'-','add':'+','product':'*'}
_NUMBERS = dict(zip('zero one two three four five six seven eight nine ten eleven twelve'.split(), map(str, range(13))))
_CONCEPTS = set(_WORDS.values()) | {'subset','sum','probability','geometry','prime','divisor','polynomial',
                                   'sequence','gcd','remainder','digit','factorial','factor','ratio','area',
                                   'distance','length','square','parity','equation','multiple','divisible'}


def _pin(text):
    return sha256(text.encode()).hexdigest()


def _sketch(prompt):
    if type(prompt) is not str or not 0 < len(prompt.strip()) <= 131072:
        raise ValueError('Expected a bounded nonempty exclusion prompt')
    text = ' '.join(normalize('NFKC', prompt).casefold().split()).replace('×', '*').replace('−', '-')
    tokens = re.findall(r'\d+|[^\W\d_]+|[+*/^=-]', text)
    if not tokens:
        raise ValueError('Cannot fingerprint an empty problem')
    # Hashes rather than vocabularies or term frequencies keep the actual corpus
    # out of proposals/receipts. Exact, lexical and semantic tests are independent.
    words = [_NUMBERS.get(t, _WORDS.get(t, t)) for t in tokens]
    concepts = sorted({_pin(t) for t in words if t in _CONCEPTS})
    nums = sorted({_pin(t) for t in words if t.isdecimal()})
    width = min(5, len(tokens))
    grams = sorted({_pin(' '.join(tokens[i:i + width])) for i in range(len(tokens) - width + 1)})
    semantic = None
    arithmetic = _ARITH.fullmatch(text)
    if arithmetic:
        a, op, b = arithmetic.groups(); pair = (int(a), int(b))
        semantic = _pin(repr((op, sorted(pair) if op in '+*' else list(pair))))
    subset = _SUBSET.fullmatch(text)
    if subset:
        from .aime_domain_policy import FAMILY, canonical_task
        vals, size, residue, modulus = subset.groups()
        try:
            spec = canonical_task(dict(family=FAMILY, values=[int(v) for v in vals.split(',')],
                                       size=int(size), modulus=int(modulus), residue=int(residue)))
        except ValueError:
            pass
        else:
            semantic = _pin(json.dumps(spec, sort_keys=True))
    return dict(source_sha256=_pin(prompt), exact=_pin(' '.join(tokens)), grams=grams,
                concepts=concepts, numbers=nums, semantic=semantic)


def build_exclusion_index(prompts, *, semantic_reviews=None):
    """Build offline; optional positive disjointness reviews bind *two exact prompt hashes*."""
    rows = [_sketch(prompt) for prompt in prompts]
    if not rows:
        raise ValueError('An exclusion corpus must not be empty')
    index = {'protocol': SCREEN, 'rows': rows, 'reviewed_disjoint': sorted(semantic_reviews or [])}
    validate_exclusion_index(index)
    return index


def validate_exclusion_index(index, mounted=()):
    def pin(s): return type(s) is str and bool(_HASH.fullmatch(s))
    def pins(s): return type(s) is list and all(pin(v) for v in s) and s == sorted(set(s))
    if (type(index) is not dict or index.keys() != {'protocol','rows','reviewed_disjoint'}
            or index['protocol'] != SCREEN or not pins(index['reviewed_disjoint']) or type(index['rows']) is not list
            or not index['rows'] or len(index['rows']) > 100000):
        raise ValueError('Invalid private data exclusion index')
    by_source = {}
    for row in index['rows']:
        if (type(row) is not dict or row.keys() != {'source_sha256','exact','grams','concepts','numbers','semantic'}
                or not pin(row['source_sha256']) or not pin(row['exact']) or not all(pins(row[k]) for k in ('grams','concepts','numbers'))
                or not row['grams'] or row['semantic'] is not None and not pin(row['semantic'])):
            raise ValueError('Invalid exclusion sketch')
        if row['source_sha256'] in by_source and row != by_source[row['source_sha256']]:
            raise ValueError('Inconsistent exclusion sketch')
        by_source[row['source_sha256']] = row
    for prompt in mounted:
        row = _sketch(prompt)
        if by_source.get(row['source_sha256']) != row:
            raise ValueError('Private index does not cover the mounted evaluation corpus')


def screen_prompt(prompt, index):
    """Return a single binary verdict; ambiguous pairs never become positive clearance."""
    from .aime_private_review import candidate_goal, reviewed_disjoint
    q = _sketch(prompt)
    reviewed = candidate_goal(prompt)
    def coverage(a, b):
        return len(set(a).intersection(b)) / min(len(a), len(b)) if a and b else 0.
    for other in index['rows']:
        if q['exact'] == other['exact'] or coverage(q['grams'], other['grams']) >= .65:
            return False
        if q['semantic'] and other['semantic']:
            if q['semantic'] == other['semantic']:
                return False
            continue
        if reviewed_disjoint(reviewed, other['source_sha256']):
            continue
        # When no canonical solver representation exists, quantitative constants
        # and synonym-normalized concepts are only evidence of possible matches,
        # not an equivalence oracle. Quarantine low-information and related pairs.
        relation = coverage(q['concepts'], other['concepts'])
        constants = coverage(q['numbers'], other['numbers'])
        if relation >= .75 and constants >= .75:
            return False
        uncertain = (not q['concepts'] or not other['concepts'] or relation >= .5 or
                     (constants >= .5 and relation > 0))
        if (uncertain or reviewed is not None) and _pin(
                q['source_sha256'] + ':' + other['source_sha256']) not in index['reviewed_disjoint']:
            return False
    return True


def check_arithmetic_target(prompt, completion):
    """Small independently executable quality checker; None delegates general AIME to the judge."""
    match = _ARITH.fullmatch(prompt.casefold().strip())
    if not match:
        return None
    a, op, b = match.groups(); a, b = int(a), int(b)
    value = a + b if op == '+' else a - b if op == '-' else a * b
    target = re.fullmatch(r'(.*?)\\boxed\{(\d{1,3})\}', completion.strip(), re.S)
    if not target or int(target[2]) != value:
        return False
    return target[1].strip() in ('', f'{a} {op} {b} = {value}. Final:')
