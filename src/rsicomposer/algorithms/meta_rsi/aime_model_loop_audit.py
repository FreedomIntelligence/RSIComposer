"""Read-only aggregate audit of development-only, target-model-driven MetaRSI."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sqlite3

from rsicomposer.runtime.state.recovery import DurableRecovery
from rsicomposer.snapshot.codec import decode

from . import aime
from .aime_domain_policy import AUTHORED, materialize_authored, recover_task
from .aime_results import optimizer_evidence
from .controller import NAME as METHOD_NAME
from .engine import digest, read_checkpoint
from .lab import PROFILE, MetaRSILab, validate_config as validate_lab_config
from .model_policy import OPERATORS, PROFILES


_ACTIONS = ('route', 'program', 'update_operator', 'rewrite_operator', 'rewrite_scheduler', 'keep', 'stop')
_PHASES = ('seed', 'advance', 'await_adoption', 'failed', 'done', 'model_route', 'model_vertical', 'model_meta')
_META_STATES = ('kept', 'adoption_requested', 'adopted')
_STAGE_STATES = ('staged', 'continued_with_data', 'consumed_by_model', 'consumed_by_harness',
                 'consumer_produced_no_candidate', 'not_consumed_before_release')
_OPERATIONS = ('math.seed', 'math.evaluate', 'math.diagnose', 'math.propose', 'math.policy', 'math.select',
               'math.compare', 'reflect.build_candidate', 'host.adopt_controller')
_POLICY_FIELDS = ('order', 'diagnostics', 'evidence', 'operator_budget', 'prefer_axis', 'stop', 'routing',
                  'transition_guidance')
_RELEASE_VERSION = re.compile(r'meta-model-adopt-[0-9a-f]{24}')


def host_adoptions(run, controller):
    """Reconcile policy export with the Host's durable activation events."""
    source = Path(run).resolve() / 'experience.sqlite3'
    if source.is_symlink() or not source.is_file():
        raise ValueError('Missing owned Host adoption journal')
    with closing(sqlite3.connect(source.as_uri() + '?mode=ro', uri=True)) as connection:
        events = [dict(adoption_id=ident, version_id=version) for ident, version in connection.execute(
            "SELECT json_extract(payload, '$.details.event.output.adoption_id'), "
            "json_extract(payload, '$.details.event.output.controller_version') "
            "FROM experience WHERE kind = 'controller_event' "
            "AND json_extract(payload, '$.details.event.kind') = 'controller_adopted' ORDER BY seq")]
    if (any(not isinstance(e['adoption_id'], str) or not isinstance(e['version_id'], str) for e in events)
            or len({e['adoption_id'] for e in events}) != len(events)):
        raise ValueError('Invalid Host adoption events')
    adopted = [item.get('version_id') for item in controller['meta'] if item['decision'] == 'adopted']
    if adopted != [event['version_id'] for event in events] or (
            adopted and controller.get('active_version') != adopted[-1]):
        raise ValueError('Controller report does not match actual Host activations')
    return events


def host_releases(run, controller):
    """Verify durable math.select receipts separately from controller adoption."""
    root = Path(run).resolve()
    source = root / 'experience.sqlite3'
    if source.is_symlink() or not source.is_file():
        raise ValueError('Missing Host release journal')
    receipts = []
    with closing(sqlite3.connect(source.as_uri() + '?mode=ro', uri=True)) as connection:
        rows = connection.execute("SELECT json_extract(payload, '$.details.event') FROM experience "
            "WHERE kind='runtime_feedback' AND json_extract(payload, '$.details.operation') "
            "IN ('math.select','math.evaluate') ORDER BY seq")
        for (payload,) in rows:
            event = decode(json.loads(payload))
            request, output = event['request'], event['output']
            if request['name'] == 'math.evaluate':
                if request['arguments'].get('split') not in ('search', 'validation'):
                    raise ValueError('Unexpected non-development Host evaluation')
                continue
            if event['status'] != 'completed':
                continue
            key = output['data']['candidate_id']
            if not aime.candidate_id(key):
                raise ValueError('Invalid real Host release ID')
            published = MetaRSILab._read_owned(root / 'meta-rsi', f'selection-{key}.json')
            if (key != request['arguments']['candidate'] or not isinstance(published, dict)
                    or output.get('simulated') is not False or output.get('call_id') != request['call_id']
                    or {'protocol': PROFILE, **published} != output['data']):
                raise ValueError('Unexpected real Host release receipt')
            receipts.append({'candidate_id': key, 'controller_version': event['identity']['issuing_controller_version']})
    released = [term['released_id'] for term in controller['terms']]
    if [item['candidate_id'] for item in receipts] != released:
        raise ValueError('Controller reported releases different from durable Host math.select events')
    return receipts


def _read_candidate(lab_root, key):
    """Re-derive a fixture candidate's identity; the fixture engine binds no base-model digest."""
    if not aime.candidate_id(key):
        raise ValueError('Invalid AIME candidate ID')
    candidate = MetaRSILab._read_owned(lab_root, f'{key}.json')
    if (not isinstance(candidate, dict) or set(candidate) != {'data', 'harness', 'model'}
            or 'metarsi-' + digest({'profile': PROFILE, 'base': None,
                'schema_version': 2, 'components': candidate}) != key):
        raise ValueError('AIME candidate content does not match the verified identity')
    return candidate


def _check_launch_method(identity, method):
    if identity.get('method') == 'registered_framework':
        identity = identity.get('config', {}).get('method', {})
    if identity.get('method') != method['name'] or digest(identity.get('config')) != digest(method['config']):
        raise ValueError('Recorded method does not match the launch name and config')


def _owned(path, *, required=True):
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError('Audit inputs must be owned regular files')
    if required and not path.is_file():
        raise ValueError('Required audit input has not been published')
    return path.is_file()


def _enum(value, choices):
    return value if type(value) is str and value in choices else None


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def _sha(value):
    return value if aime.sha256_text(value) else None


def _candidate(value):
    return value if aime.candidate_id(value) else None


def _version(value):
    return value if isinstance(value, str) and _RELEASE_VERSION.fullmatch(value) else None


def _operation_list(items):
    return [item for item in items if _enum(item, OPERATORS) is not None]


def _checked_config(run, config):
    run, config = (Path(p).expanduser().absolute() for p in (run, config))
    if run.is_symlink() or not run.is_dir():
        raise ValueError('Expected an owned model-driven campaign directory')
    _owned(config)
    raw = config.read_bytes()
    launch = json.loads(raw)
    method = launch['framework']['method']
    options = method['config']
    lab = options['labs']['math']
    roles = lab['split_roles']
    if (method['name'] != METHOD_NAME
            or Path(launch['data_dir']).expanduser().resolve() != run.resolve()
            or set(options['labs']) != {'math', 'reflect'} or lab.get('model_driven') is not True
            or set(roles) != {'train', 'search', 'validation'} or len(set(roles.values())) != 3
            or options['controller'].get('trial') or options['controller'].get('trial_lab')
            or options['controller'].get('meta_targets')):
        raise ValueError('Expected model-driven MetaRSI with a train/development-only parent and no nested trials')
    if lab.get('initial_snapshot') is not None:
        raise ValueError('Expected a native model-driven campaign, not an initial snapshot import')
    validate_lab_config({key: value for key, value in lab.items() if key != 'max_concurrent'})
    return run, method, sha256(raw).hexdigest()


def _check_terminal_identity(result, method):
    _check_launch_method(result.get('framework', {}).get('method', {}), method)
    if any(result.get(key) for key in ('sealed_evaluations', 'final_evaluations')) or any(
            event.get('phase') == 'host_finish' or (event.get('operation') or {}).get('arguments', {}).get('split')
            in ('test', 'sealed') for event in result.get('events', [])):
        raise ValueError('Unexpected non-development evaluation in model-driven result')


def _journal(run, *, required):
    path = run / 'experience.sqlite3'
    if not _owned(path, required=required):
        return []
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as connection:
        if connection.execute("SELECT 1 FROM experience WHERE record_id LIKE 'sealed-%' "
                              "OR kind = 'host_finish' LIMIT 1").fetchone() is not None:
            raise ValueError('Unexpected Host final evaluation in model-driven journal')
        rows = connection.execute("SELECT json_extract(payload, '$.details.operation'), "
            "json_extract(payload, '$.details.status') FROM experience WHERE kind='runtime_feedback' "
            "ORDER BY seq DESC LIMIT 16").fetchall()
    return [{'operation': op, 'status': _enum(status, ('completed', 'failed', 'cancelled', 'running'))}
            for op, status in reversed(rows) if _enum(op, _OPERATIONS)]


def _strategy(state):
    decisions = []
    for row in state.get('policy_decisions', state.get('policy_log', [])):
        outcome = row['outcome']
        proposal = outcome.get('proposal', {}) if outcome.get('accepted') is True else {}
        action = _enum(proposal.get('action'), _ACTIONS)
        entry = {'term': _count(row.get('term')), 'phase': _enum(row.get('phase'), _PHASES),
                 'candidate_id': _candidate(row.get('candidate')), 'contract_accepted': outcome.get('accepted') is True,
                 'action': action, 'request_sha256': _sha(row.get('request_sha256')),
                 'response_sha256': _sha(row.get('response_sha256'))}
        if 'operator' in proposal:
            entry['operator'] = _enum(proposal['operator'], OPERATORS)
        if action == 'program':
            entry['program_operators'] = _operation_list(step['operator'] for step in proposal['steps'])
        if action == 'rewrite_operator':
            entry['changed_fields'] = [k for k in ('profile', 'instruction') if k in proposal['patch']]
            entry['proposed_profile'] = _enum(proposal['patch'].get('profile'), PROFILES)
        if action == 'rewrite_scheduler':
            entry['changed_fields'] = [k for k in _POLICY_FIELDS if k in proposal['patch']]
        decisions.append(entry)
    return {'evidence_kind': 'bounded_contract_and_activation_only', 'matched_performance_trial': False,
            'decisions': decisions, 'schedule_reviews': [
                {'term': _count(row.get('term')), 'disposition': _enum(row.get('decision'), _META_STATES),
                 'version_id': _version(row.get('version_id'))} for row in state.get('meta', [])],
            'program_invalidations': [
                {'term': _count(row.get('term')), 'round': _count(row.get('round')),
                 'operator': _enum(row.get('operator'), OPERATORS), 'cleared_steps': _count(row.get('cleared_steps'))}
                for row in state.get('program_invalidations', [])]}


def _development(state):
    return {'measurement_scope': 'frozen parent development validation; no sealed or causal strategy claim',
            'initial_id': _candidate(state.get('initial')),
            'incumbent_id': _candidate(state.get('selected', state.get('current'))),
            'last_released_id': _candidate(state.get('last_released')),
            'validation': [{'candidate_id': key, **{field: _count(row.get(field)) for field in
                            ('count', 'invalid_format', 'truncated', 'prompt_overlength')},
                            'accuracy': _number(row.get('accuracy')), 'protocol_id': _sha(row.get('protocol_id'))}
                           for key, row in state.get('diagnoses', {}).items() if _candidate(key)],
            'terms': [{**{key: _count(row.get(key)) for key in ('term', 'operator_budget', 'operator_calls',
                                                                'trained_candidates', 'dev_items_scored')},
                       **{key: _number(row.get(key)) for key in ('start_score', 'released_score', 'gain')},
                       'start_id': _candidate(row.get('start_id')), 'released_id': _candidate(row.get('released_id')),
                       'controller_version': _version(row.get('controller_version')),
                       'policy_sha256': _sha(row.get('policy_sha256')), 'order': _operation_list(row.get('order', [])),
                       'operators': _operation_list(row.get('operators', []))} for row in state.get('terms', [])]}


def _proof(root, key, parent, proof, *, verify_candidates):
    if (not _candidate(key) or not _candidate(parent) or proof.get('candidate_id') != key
            or proof.get('source_candidate_id') != parent or type(proof.get('previous_count')) is not int
            or type(proof.get('cumulative_count')) is not int or type(proof.get('added_count')) is not int
            or not 0 <= proof['previous_count'] < proof['cumulative_count']
            or proof['added_count'] != proof['cumulative_count'] - proof['previous_count']
            or any(not _sha(proof.get(k)) for k in ('train_protocol_id', 'harness_sha256', 'model_sha256',
                                                   'added_sha256', 'cumulative_sha256'))):
        raise ValueError('Invalid staged Data refresh-proof receipt')
    record = MetaRSILab._read_owned(root, f'refresh-{key}.json')
    if record is None or record != proof:
        raise ValueError('Staged Data receipt does not match the owned refresh proof')
    if verify_candidates:
        before, after = (_read_candidate(root, ident) for ident in (parent, key))
        count, data = proof['previous_count'], after['data']
        if (count != len(before['data']) or before['data'] != data[:count] or len(data) != proof['cumulative_count']
                or before['harness'] != after['harness'] or digest(after['harness']) != proof['harness_sha256']
                or before['model'] != after['model'] or digest(after['model']) != proof['model_sha256']
                or digest(data[count:]) != proof['added_sha256'] or digest(data) != proof['cumulative_sha256']):
            raise ValueError('Staged Data does not append to the exact source candidate')


def _regrade_synthetic(root, key, proof, synthesis):
    """Recheck executable witnesses or inspect independent-review receipts, without cohort reads."""
    candidate = MetaRSILab._read_owned(root, f'{key}.json')
    data = candidate['data']
    added = data[proof['previous_count']:]
    if digest(data) != proof['cumulative_sha256'] or digest(added) != proof['added_sha256']:
        raise ValueError('Synthetic regrading inputs do not match the owned refresh proof')
    admitted = synthesis['admitted']
    consolidation = synthesis.get('consolidation', [])
    by_hash = {receipt['row_sha256']: (receipt, lane) for lane, receipts in (
        ('frontier', admitted), ('already_held', consolidation)) for receipt in receipts}
    if len(by_hash) != len(admitted) + len(consolidation):
        raise ValueError('Duplicate synthetic admission evidence')
    regraded, originals, seen = [], 0, set()
    for row in added:
        authored = row['id'].startswith(AUTHORED + '-')
        if authored:
            pin = row['id'][len(AUTHORED) + 1:]
            if not aime.sha256_text(pin):
                raise ValueError('Invalid authored AIME task identity')
            spec = MetaRSILab._read_owned(root, f'authored-task-{pin}.json')
            recovered = materialize_authored(spec)
            if recovered[0].id != row['id']:
                raise ValueError('Authored AIME task differs from its reviewed draft')
        else:
            recovered = recover_task(row['id'])
        if recovered is None:
            originals += 1
            continue
        problem, provenance = recovered
        receipt, lane = by_hash.pop(digest(row), (None, None))
        if (problem.id in seen or receipt is None or receipt.get('item_sha256') != digest(problem.id)
                or any(receipt.get(field) != value for field, value in provenance.items())
                or row['prompt'] != problem.prompt or not problem.verifier.check(row['completion'], problem.answer).correct):
            raise ValueError('Owned synthetic row failed independent admission regrading')
        seen.add(problem.id)
        published_proof = receipt.get('certificate_sha256')
        if authored:
            ref = MetaRSILab._read_owned(root, f'curriculum-row-{digest(row)}.json') or {}
            gate = ref.get('admission_sha256')
            rec = MetaRSILab._read_owned(root, f'data-record-{gate}.json') if aime.sha256_text(gate) else None
            if (not rec or digest(rec) != gate or published_proof is not None
                    or ref.get('row_sha256') != digest(row) or rec.get('row_sha256') != digest(row)
                    or not aime.sha256_text(rec.get('directive_sha256'))
                    or rec.get('train_protocol') != proof['train_protocol_id'] or rec.get('lane') != ref.get('lane')
                    or rec.get('protocol') != 'paper-three-record-gates/v1'
                    or rec.get('correctness') not in {'independent_blind_and_semantic_review', 'independent_arithmetic'}):
                raise ValueError('Authored training row has no bound independent admission evidence')
        if published_proof is not None:
            from .aime_curriculum import check_subset_residue_completion, subset_residue_spec_from_id
            checked = digest(check_subset_residue_completion(subset_residue_spec_from_id(problem.id), row['completion'].strip()))
            expected = published_proof[0] if isinstance(published_proof, list) and published_proof else published_proof
            if checked != expected:
                raise ValueError('Structured synthetic witness changed after validation')
        # Do not publish the completion-derived digests or the two blind response hashes.
        regraded.append({'item_sha256': digest(problem.id), **provenance,
                         **({'lane': lane, 'independent_review_receipt_verified': True} if authored else {}),
                         **({'lane': lane, 'certificate_regraded': True} if published_proof is not None else {})})
    if by_hash or originals != synthesis['verified_original_recoveries']:
        raise ValueError('Synthetic admission receipts do not cover exactly the added rows')
    return regraded


def _attempts(run, state, *, verify_candidates=False, regrade=False):
    root = run / 'meta-rsi'
    incumbent, staged, rows = state.get('initial'), {}, []
    simulation = state.get('simulated') is True
    for row in state.get('attempts', []):
        op, key, parent = row['operator'], row['candidate'], row['parent']
        transition = row.get('transition') or {}
        entry = {'operator': _enum(op, OPERATORS), 'profile': _enum(row.get('profile'), PROFILES),
                 'term': _count(row.get('term')), 'round': _count(row.get('round')),
                 'parent_id': _candidate(parent), 'candidate_id': _candidate(key),
                 'data_count': _count(row.get('data_count')), 'selected': row.get('selected') is True,
                 'training_performed': row.get('training_performed') is True}
        if 'kernel_evidence' in row:
            from .kernel_evidence import validate_kernel_evidence
            validate_kernel_evidence(row['kernel_evidence'])
            entry['kernel_evidence_sha256'] = row['kernel_evidence']['evidence_sha256']
        if 'paired_selection' in row:
            gate = row['paired_selection']
            entry['paired_selection'] = {**{field: _count(gate.get(field)) for field in ('count', 'gained', 'regressed')},
                                         'eligible': gate.get('eligible') is True, 'delta': _number(gate.get('delta'))}
        actor = transition.get('actor') or (transition.get('synthesis') or {}).get('actor')
        if actor:
            entry['domain_proposal'] = {'contract_accepted': actor.get('accepted') is True,
                **{field: _sha(actor.get(field)) for field in ('request_sha256', 'response_sha256', 'proposal_sha256')}}
        synthesis = transition.get('synthesis')
        if synthesis is not None:
            entry['synthesis'] = {**{k: _count(synthesis.get(k)) for k in ('fresh_blind_originals',
                'fresh_original_failures', 'verified_original_recoveries', 'nominated', 'already_held',
                'rejected_by_anchor_or_verifier')}, 'verified_synthetic_admissions': len(synthesis['admitted']),
                'consolidation_rows': len(synthesis.get('consolidation', []))}
        if key is not None and op == 'data':
            if entry['selected'] or key in state.get('scores', {}) or any(k in row for k in ('search_score', 'validation_score')):
                raise ValueError('Staged Data appeared as a measured or selected system')
            proof = transition.get('refresh_proof', {})
            _proof(root, key, parent, proof, verify_candidates=verify_candidates)
            if row.get('data_count') != proof['cumulative_count'] or row.get('data_fresh') is not True:
                raise ValueError('Staged Data count does not match its refresh proof')
            staged[key] = proof, incumbent
            entry['stage'] = {'disposition': _enum(row.get('stage_disposition'), _STAGE_STATES),
                'incumbent_id': _candidate(incumbent), 'added_verified_rows': proof['added_count'],
                'refresh_sha256': digest(proof), 'cumulative_data_sha256': proof['cumulative_sha256']}
            if regrade:
                if synthesis is None:
                    raise ValueError('Model-driven Data is missing synthesis evidence')
                regraded = _regrade_synthetic(root, key, proof, synthesis)
                reviewed = [r for r in regraded if r.get('independent_review_receipt_verified')]
                checked = [r for r in regraded if not r.get('independent_review_receipt_verified')]
                entry['synthesis'].update(independently_regraded_synthetic_rows=len(checked),
                                          independently_regraded_provenance=checked)
                if reviewed:
                    entry['synthesis']['review_receipt_verified_rows'] = reviewed
        elif key is not None and op == 'model':
            proof, original = staged.get(parent, (None, None))
            training = transition.get('training', {})
            checkpoint = training.get('checkpoint')
            if (proof is None or original != incumbent or transition.get('refresh_proof') != proof
                    or training.get('cumulative_count') != proof['cumulative_count'] or not _sha(checkpoint)):
                raise ValueError('Model did not consume the exact Data stage from the measured incumbent')
            payload = read_checkpoint(root / 'models', checkpoint, simulated=simulation)
            recipe = payload['recipe']
            if (payload['samples'] != proof['cumulative_count'] or recipe.get('refresh_sha256') != digest(proof)
                    or recipe.get('train_protocol_id') != proof['train_protocol_id']
                    or recipe.get('label_scope') != 'assistant_only' or training.get('label_scope') != 'assistant_only'
                    or recipe.get('operator_proposal_sha256') != (actor or {}).get('proposal_sha256')
                    or not _sha(recipe.get('operator_proposal_sha256'))):
                raise ValueError('Model checkpoint is not bound to the staged proof and domain proposal')
            if verify_candidates:
                source, fitted = (_read_candidate(root, ident) for ident in (parent, key))
                if (fitted['harness'] != source['harness'] or fitted['data'] != source['data']
                        or fitted['model'] == source['model']
                        or fitted['model'] != {'checkpoint': checkpoint, 'checkpoint_sha256': digest(payload)}):
                    raise ValueError('Model did not change exactly the adapter on the staged system')
            entry['fit'] = {'checkpoint': checkpoint, 'refresh_sha256': digest(proof),
                            'training_rows': payload['samples'], 'incumbent_id': _candidate(original)}
        if key is not None and op != 'data':
            score = _number(row.get('validation_score'))
            before = _number(state.get('scores', {}).get(incumbent))
            if score is not None and (before is None or row.get('gain') != score - before):
                raise ValueError('Challenger gain is not relative to the original incumbent')
            entry['development'] = {'comparator_id': _candidate(incumbent), 'validation_accuracy': score,
                'search_accuracy': _number(row.get('search_score')), 'validation_gain': _number(row.get('gain'))}
            if entry['selected']:
                incumbent = key
        rows.append(entry)
    return rows


def _summary(run, method, config_sha256, state, *, regrade=False):
    options = method['config']['labs']['math'].get('model_options', {})
    simulated = state.get('simulated') if type(state.get('simulated')) is bool else None
    return {'development_only': True,
            'provenance': {'config_sha256': config_sha256, 'method': method['name'], 'seed': _count(options.get('seed'))},
            'simulated': simulated,
            'controller_phase': _enum(state.get('status', state.get('phase')), _PHASES),
            'controller_failed': bool(state.get('error', state.get('failed'))),
            'active_controller_version': _version(state.get('active_version')),
            'strategy': _strategy(state), 'development': _development(state),
            'attempts': _attempts(run, state, verify_candidates=simulated is not False, regrade=regrade)}


def report(run, config):
    """Audit terminal result against owned Lab artifacts and Host receipts."""
    run, method, config_sha256 = _checked_config(run, config)
    _owned(run / 'result.json')
    result = json.loads((run / 'result.json').read_bytes())
    _check_terminal_identity(result, method)
    _journal(run, required=True)
    state = result['controller_report']
    summary = _summary(run, method, config_sha256, state, regrade=True)
    summary['independently_regraded_synthetic_rows'] = sum(
        entry.get('synthesis', {}).get('independently_regraded_synthetic_rows', 0) for entry in summary['attempts'])
    released = [term['released_id'] for term in summary['development']['terms']]
    if (released[-1] if released else None) != summary['development']['last_released_id']:
        raise ValueError('Last release does not match the Controller term history')
    adoptions = host_adoptions(run, state)
    if any(not _version(item['version_id']) for item in adoptions):
        raise ValueError('Invalid model-driven Host adoption identity')
    summary['strategy']['host_activated_versions'] = [item['version_id'] for item in adoptions]
    real = state.get('simulated') is False
    releases = host_releases(run, state) if real else []
    summary['development']['host_verified_releases'] = [
        {'candidate_id': _candidate(item['candidate_id']), 'controller_version': _version(item['controller_version'])}
        for item in releases] if real else None
    summary['optimizer_evidence'] = optimizer_evidence(result, run)
    summary.update(run_complete=(result.get('status') == 'finished' and result.get('stop_reason') == 'researcher_finished'
                   and result.get('shutdown_complete') is True and state.get('status') == 'done'
                   and len(released) == method['config']['controller']['campaign'].get('terms', 1)),
                   run_status=_enum(result.get('status'), ('finished', 'waiting', 'failed', 'stopped')),
                   stop_reason=_enum(result.get('stop_reason'), ('researcher_finished', 'budget_exhausted',
                                                                 'decision_steps_exhausted', 'cancelled')))
    return summary


def report_progress(run, config):
    """Audit the committed durable state; the read-only journal can be ahead of it."""
    run, method, config_sha256 = _checked_config(run, config)
    recent = _journal(run, required=False)
    if (run / 'recovery').is_symlink():
        raise ValueError('Audit recovery must be an owned directory')
    summary = {'development_only': True, 'config_sha256': config_sha256, 'live': True,
               'result_present': _owned(run / 'result.json', required=False), 'recent_host_operations': recent}
    if not _owned(run / 'recovery' / 'checkpoint.json', required=False):
        return {**summary, 'committed': None}
    snapshot = DurableRecovery.read(run)
    _check_launch_method(snapshot['components'].get('method_manifest', {}).get('configuration', {}), method)
    decision = snapshot['components']['decision']['state']['active']
    state = decision['policy']
    if (Path(snapshot['config']['data_dir']).resolve() != run.resolve() or 'policy_log' not in state
            or 'last_released' not in state):
        raise ValueError('Committed checkpoint is not a model-driven campaign for this run')
    return {**summary, 'generation': snapshot['generation'],
            'committed': _summary(run, method, config_sha256, state)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--live', action='store_true', help='Read aggregate committed progress without resuming')
    options = parser.parse_args()
    export = report_progress if options.live else report
    print(json.dumps(export(options.run, options.config), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
