"""The paper Harness search and the paper Model recipe screen, run by the model-driven Controller.

Pure functions; no Host or Lab imports. The Controller drives them with Lab operations: `register` publishes a
harness-only child and reports its size facts, `derive` fits one Model recipe, and `evaluate` scores a candidate
on the whole search split or on the items at `indices`, with the model's own per-item failure cause as
`feedback`. Each screen is a deterministic function of its inputs and of the facts (receipts) gathered so far:
`screen()` returns the next operation it needs, or its outcome once every fact is known. The Controller keeps
the facts as durable state, so a screen interrupted between two operations resumes where it stopped.

What the Controller decides here, the Lab used to decide inside `propose`: the shards (failing items grouped
by cause), the patch normalisation, the size budgets, the deletion and reconciliation rules, the shard and the
full-split accept rules, the merge of shard winners, the winner rule, the historical best score and the entry
origins; and, for a Model portfolio, the ranking of its fits. The Lab still runs every operation, persists
every authored reply, and checks the chosen candidate and the screen's measured facts in `propose`.
"""

import json
import re

from .aime_domain_policy import check_guidance
from .engine import digest
from .paper_harness import SIGNATURES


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


def strict_removal(a, b):
    """Harness b only removes prompt entries of harness a (exemplars, or the guidance), keeping the rest."""
    old, new = a['exemplars'], b['exemplars']
    return (a['instruction'] == b['instruction'] and new == [key for key in old if key in new] and
            ('guidance' not in b or b['guidance'] == a.get('guidance')) and
            (len(new) < len(old) or ('guidance' in a and 'guidance' not in b)))


def _counts(rows):
    return {
        'correct': sum(row['correct'] for row in rows),
        'incomplete': sum(row['status'] in ('truncated', 'invalid_format') for row in rows),
        'prompt_overlength': sum(row['finish_reason'] == 'prompt_budget' for row in rows),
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


def observations(scores, feedback):
    """Per-item rows of an evaluation receipt (or a `prepare` brief): correct, status, finish_reason, cause."""
    if len(scores) != len(feedback):
        raise ValueError('MetaRSI evaluation reported scores and feedback for different items')
    return [{'cause': item['cause'], 'correct': bool(score), 'status': item['status'],
             'finish_reason': item['finish_reason'], 'episode_sha256': item['episode_sha256']}
            for score, item in zip(scores, feedback, strict=True)]


def shard_view(frozen, cause, indices, before, episodes):
    """The aggregate a shard's diagnostician sees: counts of the shard's items, bound to their episodes."""
    local = [before[i] for i in indices]
    tags = [episodes[i] for i in indices]
    return {
        'cause': cause,
        'causal_role': SIGNATURES[cause][0],
        'measurement_sha256': digest([frozen, tags]),
        'count': len(indices),
        'correct': sum(r['correct'] for r in local),
        'invalid_format': sum(r['status'] == 'invalid_format' for r in local),
        'truncated': sum(r['status'] == 'truncated' for r in local),
        'prompt_overlength': sum(r['finish_reason'] == 'prompt_budget' for r in local),
    }


def frozen_measurement(protocol_id, episodes):
    return digest([protocol_id, episodes])


def plan(brief, request, *, scores, origins):
    """The search of one paper Harness proposal: its inputs and its shards, from the `prepare` brief.

    `scores` is the Controller's record of earlier search winners ({candidate: {correct, frozen, checkpoint}})
    and `origins` its record of their entry origins ({revision: {entries, frozen}}).
    """
    before = observations(brief['scores'], brief['feedback'])
    episodes = [row['episode_sha256'] for row in before]
    frozen = frozen_measurement(brief['search_protocol_id'], episodes)
    base, checkpoint, from_model = brief['parent_harness'], brief['actor_model'], brief['from_model']
    shard_cap = 4 if request['profile'] == 'compact' else 8
    best = _counts(before)['correct']
    for record in scores.values():
        if (record['frozen'], record['checkpoint']) == (frozen, checkpoint):
            best = max(best, record['correct'])
    previous = origins.get(base['revision']) or {}
    prior = previous.get('entries', {}) if previous.get('frozen') == frozen else {}
    groups = {}
    for i, row in enumerate(before):
        cause = row['cause']
        if cause and len(groups.setdefault(cause, [])) < shard_cap:
            groups[cause].append(i)
    signatures = {key: row['cause'] for key, row in zip(episodes, before, strict=True)}
    resolved = {
        entry: origin
        for entry, origin in prior.items()
        if from_model and checkpoint is not None and entry in _entries(base) and _resolved(origin, signatures)
    }
    if resolved:
        repaired = {ep for origin in resolved.values() for ids in origin.values() for ep in ids}
        groups['checkpoint_reconciliation'] = [i for i, ep in enumerate(episodes) if ep in repaired][:shard_cap]
    shards = [{'cause': cause, 'indices': indices, 'view': shard_view(frozen, cause, indices, before, episodes),
               'removable_entries': sorted(resolved) if cause == 'checkpoint_reconciliation' else []}
              for cause, indices in groups.items()]
    return {'parent': brief['candidate_id'], 'base': base, 'rows': brief['exemplar_texts'], 'before': before,
            'frozen': frozen, 'checkpoint': checkpoint, 'from_model': from_model, 'best': best, 'origins': prior,
            'resolved': resolved, 'max_pins': brief['bounds']['max_exemplars'], 'shards': shards}


def _key(candidate, indices):
    return json.dumps([candidate, indices])


def _register(parent, patch):
    return {'name': 'register', 'arguments': {'candidate': {'parent': parent, 'harness': patch}}}


def _evaluate(candidate, indices):
    return {'name': 'evaluate', 'arguments': {'candidate_id': candidate, 'split': 'search', 'indices': indices}}


def screen(search, proposals, facts):
    """Screen the shard proposals; return `{'need': operation}` or `{'outcome': ...}`.

    `proposals` holds, per shard, the patches the Lab parsed from the stored proposal reply (None when the shard
    has none). `facts` holds `registered` ({patch digest: register receipt facts}) and `evaluations`
    ({[candidate, indices] key: per-item observations}). Every rule below is unchanged from the Lab's former
    in-`propose` search; only where it runs has changed.
    """
    before, base, rows, parent = search['before'], search['base'], search['rows'], search['parent']
    from_model, resolved, best = search['from_model'], search['resolved'], search['best']
    n = len(before)
    baseline = _counts(before)
    candidates, trials, viable, winners = [], [], [], []

    def registered(patch):
        fact = facts['registered'].get(digest(patch))
        if fact is None:
            raise _Need(_register(parent, patch))
        return fact

    def bounded(patch):
        fact = registered(patch)
        return fact['size'], fact['valid'] and fact['size']['exemplars'] <= search['max_pins']

    def measure(patch, indices):
        # An evaluation of the whole split, in order, is a measurement of the whole split.
        indices = None if indices == list(range(n)) else indices
        candidate = registered(patch)['candidate_id']
        actual = facts['evaluations'].get(_key(candidate, indices))
        if actual is None:
            raise _Need(_evaluate(candidate, indices))
        return actual

    try:
        for shard, patches in zip(search['shards'], proposals, strict=True):
            cause, indices, view = shard['cause'], shard['indices'], shard['view']
            local = [before[i] for i in indices]
            tags = [before[i]['episode_sha256'] for i in indices]
            passed = []
            for proposal in patches or ():
                patch = _patch(base, proposal, rows)
                size, ok = bounded(patch)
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
                pruning = bool(removed) and strict_removal(base, patch)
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
                actual = measure(patch, indices)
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
                size, ok = bounded(combined)
                trials.append(dict(scope='combined', sources=[i for i, _, _ in winners], size=size,
                                   patch_sha256=digest(combined), accepted=ok))
                if ok:
                    candidates.append((index, combined, targets))

        for index, patch, targets in candidates:
            actual = measure(patch, list(range(n)))
            after = _counts(actual)
            # A compressed checkpoint scaffold may tie only with no lost incumbent solve on any episode.
            removed = _entries(base) - _entries(patch)
            pruning = from_model and strict_removal(base, patch)
            signature_after = {row['episode_sha256']: row['cause'] for row in actual}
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
            trials[index]['adaptation'] = dict(after, count=n, eligible=ok)
            if ok:
                viable.append((after['correct'], -after['incomplete'], -index, patch, targets))
    except _Need as need:
        return {'need': need.operation}
    audit = {
        'candidates': trials,
        'shards': [dict(cause=s['cause'], count=len(s['indices'])) for s in search['shards']],
        'full_adaptation': dict(baseline, count=n, historical_best=best, measurement_sha256=search['frozen']),
        'selected_index': None,
    }
    if not viable:
        return {'outcome': {'chosen': None, 'screen': audit}}
    correct, _, rank, patch, targets = max(viable, key=lambda r: r[:3])
    audit['selected_index'] = -rank
    chosen = registered(patch)
    entries = _entry_origins(-rank, _entries(patch), trials, candidates, search['origins'], base)
    return {'outcome': {'chosen': chosen['candidate_id'], 'revision': chosen['revision'], 'screen': audit,
                        'score': {'correct': correct, 'frozen': search['frozen'], 'checkpoint': search['checkpoint']},
                        'origins': {'entries': entries, 'frozen': search['frozen']}}}


def recipe_screen(parent, request, portfolio, facts):
    """Fit each recipe of a paper Model portfolio and, when there are two or more, rank the fits on the whole
    search split by (search correct, earlier first). Returns `{'need': operation}` or `{'outcome': ...}`."""
    trials, ranked = [], []
    for index, recipe in enumerate(portfolio):
        fact = facts['derived'].get(digest(recipe))
        if fact is None:
            return {'need': {'name': 'derive', 'arguments': {'parent': parent, 'change': {
                'operator': 'model', 'recipe': recipe, 'round': request['round'], 'profile': request['profile']}}}}
        record = {'recipe_sha256': digest(recipe), 'checkpoint': fact['checkpoint']}
        if len(portfolio) > 1:
            actual = facts['evaluations'].get(_key(fact['candidate_id'], None))
            if actual is None:
                return {'need': _evaluate(fact['candidate_id'], None)}
            record.update(search_count=len(actual), search_correct=sum(row['correct'] for row in actual))
        trials.append(record)
        ranked.append((record.get('search_correct', 0), -index, fact['candidate_id']))
    if not ranked:
        return {'outcome': {'chosen': None, 'screen': {'candidates': trials, 'selected_index': None}}}
    _, rank, chosen = max(ranked, key=lambda row: row[:2])
    return {'outcome': {'chosen': chosen, 'screen': {'candidates': trials, 'selected_index': -rank}}}


class _Need(Exception):
    def __init__(self, operation):
        super().__init__(operation['name'])
        self.operation = operation
