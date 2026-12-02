"""Development-only paper Harness search for the AIME prompt surface."""

import json
import operator
import re

from .aime_domain_policy import check_guidance
from .engine import digest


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


def _normalized(text):
    # A sign, exponent or explicit negation is not punctuation noise in a math example.
    text = re.sub(r'\b([^\W\d_]{3,})[.,;!?]+(?=\s|$)', r'\1 ', text.casefold())
    return ' '.join(re.findall(r'\w+|[^\w\s]', text))


def _overlaps(a, b):
    a, b = _normalized(a), _normalized(b)
    if a == b:
        return True
    critical = r'\d+|[^\w\s]|\b(?:no|not|never|except|without|minus|plus|less|greater)\b'
    if re.findall(critical, a) != re.findall(critical, b):
        return False

    def grams(s):
        words = s.split()
        return set(zip(words, words[1:], words[2:], strict=False))

    x, y = grams(a), grams(b)
    return bool(x and y and len(x & y) / max(len(x), len(y)) >= 0.8)


def _surface(h):
    return {k: v for k, v in h.items() if k != 'revision'}


def _entries(h):
    return {
        *('exemplar:' + k for k in h['exemplars']),
        *(['guidance:' + digest(h['guidance'])] if h.get('guidance') else []),
    }


def _patch(parent, proposed, rows):
    result = {**_surface(parent), **proposed}
    if not result.get('guidance'):
        result.pop('guidance', None)
    elif parent.get('guidance') and _overlaps(result['guidance'], parent['guidance']):
        result['guidance'] = parent['guidance']
    pins = []
    for pin in result['exemplars']:
        text = rows[pin]
        # Prefer an incumbent exemplar over an equivalent new rendering.
        pin = next((key for key in parent['exemplars'] if _overlaps(text, rows[key])), pin)
        if not any(_overlaps(rows[pin], rows[key]) for key in pins):
            pins.append(pin)
    return {**result, 'exemplars': pins, 'few_shot': bool(pins)}


def _combine(base, patches, rows):
    """Three-way merge relative to one incumbent; never undo another edit by omission."""
    merged = dict(_surface(base))
    pins = list(base['exemplars'])
    removed = set()
    added = []
    instructions = {p['instruction'] for p in patches if p['instruction'] != base['instruction']}
    if len(instructions) > 1:
        return None
    if instructions:
        (merged['instruction'],) = instructions
    guidance = []
    cleared = False
    for p in patches:
        removed.update(set(base['exemplars']) - set(p['exemplars']))
        added.extend(key for key in p['exemplars'] if key not in base['exemplars'])
        if p.get('guidance') != base.get('guidance'):
            text = p.get('guidance')
            if text is None:
                cleared = True
            elif not any(_overlaps(text, other) for other in guidance):
                guidance.append(text)
    if cleared and guidance:
        return None
    if cleared:
        merged['guidance'] = None
    if guidance:
        merged['guidance'] = check_guidance(' '.join(guidance))
    merged['exemplars'] = [k for k in pins if k not in removed] + added
    return _patch(base, merged, rows)


def _counts(rows):
    return {
        'correct': sum(row['correct'] for row in rows),
        'incomplete': sum(row['status'] in ('truncated', 'invalid_format') for row in rows),
        'prompt_overlength': sum(row['finish_reason'] == 'prompt_budget' for row in rows),
    }


def _observe(lab, candidate, problems):
    attempts = [batch[0] for batch in lab._generate(candidate, problems, count=1)]
    observations = []
    for p, a, v in zip(problems, attempts, lab.verify(problems, attempts), strict=True):
        row = lab.record(p, a, v)
        observations.append(
            {'cause': signature(row), **{k: row[k] for k in ('correct', 'status', 'finish_reason')}}
        )
    return observations


def _size(lab, candidate, problems):
    h = candidate['harness']
    encoded = json.dumps(h, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()
    return {
        'genome_bytes': len(encoded),
        'system_bytes': max(
            len(lab._prompt(p, h, candidate['data'])[0]['content'].encode()) for p in problems
        ),
        'exemplars': len(h['exemplars']),
    }


def _resolved(origins, signatures):
    """Require the very episodes which justified the entry, on the same pinned protocol."""
    return bool(origins) and all(
        ids and all(ep in signatures and signatures[ep] != cause for ep in ids)
        for cause, ids in origins.items()
    )


def _entry_origins(winner, entries, trials, candidates, prior, incumbent):
    sources = trials[winner].get('sources', [winner])
    result = {}
    for entry in entries:
        if entry in prior:
            result[entry] = prior[entry]
        elif entry not in _entries(incumbent):
            contributing = [
                targets
                for index, patch, targets in candidates
                if index in sources
                and (
                    entry in _entries(patch)
                    or entry.startswith('guidance:')
                    and patch.get('guidance')
                    and patch.get('guidance') != incumbent.get('guidance')
                )
            ]
            if contributing:
                result[entry] = {cause: ids for targets in contributing for cause, ids in targets.items()}
    return result


def search(lab, call, parent, eligible, *, from_model, before=None, shards_only=False):
    """Freeze one full search baseline. Diagnosticians see scoped aggregates, never the answer key.

    `before` replays a persisted baseline observation. With `shards_only`, return that observation and
    the shard views the diagnosticians would see, before any authoring or replay."""
    problems = list(lab.datasets[lab.cohorts['search']])
    if before is None:
        before = _observe(lab, parent, problems)
    protocol = lab._protocols['search']
    base = parent['harness']
    parent_key = lab._id(parent)
    checkpoint = parent['model']['checkpoint']
    shard_cap = 4 if call.arguments['profile'] == 'compact' else 8
    max_pins = min(lab.aime['max_exemplars'], 1 if call.arguments['profile'] == 'compact' else 2)
    rows = {digest(r): r['prompt'] + '\n' + r['completion'] for r in parent['data']}
    episodes = [digest([p.benchmark, p.id]) for p in problems]
    frozen = digest([protocol, episodes])
    groups = {}
    actors = []
    candidates = []
    trials = []
    cache = {}
    viable = []
    baseline = _counts(before)
    best = baseline['correct']
    for key in lab._candidates:
        record = lab._read_owned(lab.root, f'harness-score-{key}.json')
        if record and (record['frozen'], record['checkpoint']) == (frozen, checkpoint):
            best = max(best, record['correct'])
    previous = lab._read_owned(lab.root, f'harness-origins-{base["revision"]}.json') or {}
    origins = previous.get('entries', {}) if previous.get('frozen') == frozen else {}
    for i, row in enumerate(before):
        cause = row['cause']
        if cause and len(groups.setdefault(cause, [])) < shard_cap:
            groups[cause].append(i)
    signatures = {key: row['cause'] for key, row in zip(episodes, before, strict=True)}
    resolved = {
        entry: origin
        for entry, origin in origins.items()
        if from_model and checkpoint is not None and entry in _entries(base) and _resolved(origin, signatures)
    }
    if resolved:
        repaired = {ep for origin in resolved.values() for ids in origin.values() for ep in ids}
        groups['checkpoint_reconciliation'] = [i for i, ep in enumerate(episodes) if ep in repaired][
            :shard_cap
        ]

    def build(patch):
        value = {**parent, 'harness': dict(patch)}
        lab._revise_prompt(parent_key, value['harness'])
        return value

    def bounded(value):
        size = _size(lab, value, problems)
        return size, (
            size['system_bytes'] <= ACTIVE_SYSTEM_BYTES
            and size['genome_bytes'] <= GENOME_BYTES
            and size['exemplars'] <= max_pins
        )

    def measure(value, indices):
        key = (digest(value['harness']), tuple(indices))
        if key not in cache:
            cache[key] = _observe(lab, value, [problems[i] for i in indices])
        return cache[key]

    shards = []
    for cause, indices in groups.items():
        local = [before[i] for i in indices]
        tags = [episodes[i] for i in indices]
        shards.append((cause, indices, local, tags, {
            'cause': cause,
            'causal_role': SIGNATURES[cause][0],
            'measurement_sha256': digest([frozen, tags]),
            'count': len(indices),
            'correct': sum(r['correct'] for r in local),
            'invalid_format': sum(r['status'] == 'invalid_format' for r in local),
            'truncated': sum(r['status'] == 'truncated' for r in local),
            'prompt_overlength': sum(r['finish_reason'] == 'prompt_budget' for r in local),
        }))
    if shards_only:
        return before, [{'view': view, 'removable_entries': sorted(resolved) if cause == 'checkpoint_reconciliation'
                         else []} for cause, _, _, _, view in shards]

    winners = []
    for cause, indices, local, tags, view in shards:
        proposals, actor = lab._domain_proposal(
            call,
            parent,
            eligible=eligible,
            gap={
                'harness_shard': view,
                'removable_entries': sorted(resolved) if cause == 'checkpoint_reconciliation' else [],
            },
        )
        actors.append(actor)
        passed = []
        for proposal in proposals or ():
            patch = _patch(base, proposal, rows)
            value = build(patch)
            size, ok = bounded(value)
            item = {
                'scope': cause,
                'measurement_sha256': view['measurement_sha256'],
                'before': _counts(local),
                'count': len(indices),
                'patch_sha256': digest(patch),
                'size': size,
                'accepted': False,
            }
            index = len(trials)
            trials.append(item)
            if not ok or patch == _surface(base):
                item['reason'] = 'budget' if not ok else 'no_change'
                continue
            removed = _entries(base) - _entries(patch)
            pruning = bool(removed) and lab._strict_prompt_removal(parent, value)
            if (
                from_model
                and pruning
                and (cause != 'checkpoint_reconciliation' or not removed <= resolved.keys())
            ):
                item['reason'] = 'unproven_deletion'
                continue
            if cause == 'checkpoint_reconciliation' and not pruning:
                item['reason'] = 'not_reconciliation'
                continue
            actual = measure(value, indices)
            a, b = item['before'], _counts(actual)
            item['after'] = b
            ok = (
                b['correct'] >= a['correct']
                and b['incomplete'] <= a['incomplete']
                and not b['prompt_overlength']
                and (pruning and from_model or b != a)
            )
            item['accepted'] = ok
            if ok:
                record = (index, patch, {cause: tags})
                candidates.append(record)
                passed.append((b['correct'], -b['incomplete'], -index, record))
        if passed:
            winners.append(max(passed, key=lambda r: r[:3])[-1])

    if len(winners) > 1:
        try:
            combined = _combine(base, [p for _, p, _ in winners], rows)
        except ValueError:  # combined advice exceeds its hard UTF-8 size bound
            combined = None
        if combined and combined not in [p for _, p, _ in candidates]:
            targets = {s: ids for _, _, t in winners for s, ids in t.items()}
            index = len(trials)
            size, ok = bounded(build(combined))
            trials.append(
                dict(
                    scope='combined',
                    sources=[i for i, _, _ in winners],
                    size=size,
                    patch_sha256=digest(combined),
                    accepted=ok,
                )
            )
            if ok:
                candidates.append((index, combined, targets))

    for index, patch, targets in candidates:
        value = build(patch)
        actual = measure(value, range(len(problems)))
        after = _counts(actual)
        # A compressed checkpoint scaffold may tie only with no lost incumbent solve on any episode.
        pruning = from_model and lab._strict_prompt_removal(parent, value)
        removed = _entries(base) - _entries(patch)
        signature_after = {key: row['cause'] for key, row in zip(episodes, actual, strict=True)}
        preserved = (
            bool(removed)
            and removed <= resolved.keys()
            and all(_resolved(resolved[e], signature_after) for e in removed)
            and all(not old['correct'] or new['correct'] for old, new in zip(before, actual, strict=True))
        )
        ok = (
            after['incomplete'] <= baseline['incomplete']
            and not after['prompt_overlength']
            and (not pruning or preserved)
            and (after['correct'] > best or pruning and after['correct'] == best == baseline['correct'])
        )
        trials[index]['adaptation'] = dict(after, count=len(problems), eligible=ok)
        if ok:
            viable.append((after['correct'], -after['incomplete'], -index, value, patch, targets))
    audit = {
        'candidates': trials,
        'shards': [dict(cause=s, count=len(ids)) for s, ids in groups.items()],
        'full_adaptation': dict(
            baseline, count=len(problems), historical_best=best, measurement_sha256=frozen
        ),
        'selected_index': None,
    }
    actor = {
        'accepted': any(a['accepted'] for a in actors),
        'shard_actors': actors,
        **{
            k: digest([a.get(k) for a in actors])
            for k in ('request_sha256', 'response_sha256', 'proposal_sha256')
        },
        'diagnosis': {
            k: digest([a['diagnosis'].get(k) for a in actors]) for k in ('signal_sha256', 'diagnosis_sha256')
        },
    }
    if not viable:
        return parent, None, audit, actor
    correct, _, rank, value, patch, targets = max(viable, key=lambda r: r[:3])
    audit['selected_index'] = -rank
    lab._write_named(
        f'harness-score-{lab._id(value)}.json', dict(correct=correct, frozen=frozen, checkpoint=checkpoint)
    )
    entries = _entry_origins(-rank, _entries(patch), trials, candidates, origins, base)
    lab._write_named(
        f'harness-origins-{value["harness"]["revision"]}.json', dict(entries=entries, frozen=frozen)
    )
    return value, patch, audit, actor
