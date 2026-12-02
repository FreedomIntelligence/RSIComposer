"""Verify contingency admission against a fully local, score-blind source fixture."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsicomposer.algorithms.meta_rsi import aime_model_stage, aime_synthesis
from rsicomposer.algorithms.meta_rsi.engine import digest
from rsicomposer.algorithms.meta_rsi.lab import MetaRSILab, PROFILE
from rsicomposer.api import json_bytes
from rsicomposer.labs.math.tasks import Problem
from rsicomposer.labs.math.verifiers import CompetitionIntegerVerifier
from rsicomposer.loops.contracts.lifecycle import ExecutionStatus
from rsicomposer.runtime.evidence.records import ExperienceRecord
from rsicomposer.runtime.evidence.sqlite import SQLiteExperienceStore
from rsicomposer.snapshot.codec import encode


class ModelStageTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.source = root / 'source'
        self.artifacts = self.source / 'meta-rsi'
        self.artifacts.mkdir(parents=True)
        self.lab = lab = object.__new__(MetaRSILab)
        lab.root = root / 'dest' / 'meta-rsi'
        lab.aime, lab.grading_workers = {'data_policy': 'affine'}, 1
        lab.wide = {'bootstrap_sha256': 'a' * 64, 'checkpoint_sha256': 'b' * 64, 'aggregate_sha256': 'c' * 64}
        lab.base_digest = 'd' * 64
        lab._protocols = {k: digest(k) for k in ('train', 'search', 'validation')}
        verifier = CompetitionIntegerVerifier(maximum=999)
        problems = [Problem(f'train-{i}', f'Fixture train question {i}', str(i), 'train', verifier, str(i))
                    for i in range(256)]
        lab._train_rows = {p.id: p for p in problems}
        lab._synthesis_sources = {aime_synthesis.source_key(p): p for p in problems}
        native = [self.row(p) for p in problems[:228]]
        gaps = [p.id for p in problems[228:]]
        lab._wide_bootstrap = {'rows': native, 'failed_problem_ids': gaps, 'source': {'base_sha256': lab.base_digest}}
        self.seed = {'data': native, 'harness': {'instruction': 'seed', 'few_shot': False, 'exemplars': [],
                     'revision': digest('aime-system-prompt/v1')},
                     'model': {'checkpoint': 'e' * 64, 'checkpoint_sha256': lab.wide['checkpoint_sha256']}}
        self.seed_id = lab._id(self.seed)
        self.write(self.artifacts / f'{self.seed_id}.json', self.seed)
        first_problem, provenance = aime_synthesis.propose(lab._train_rows[gaps[7]], 23, 1)
        first_row = self.row(first_problem)
        admission = {'source_sha256': digest(provenance['source_id']), 'rule': provenance['rule'],
                     'item_sha256': digest(first_problem.id), 'row_sha256': digest(first_row)}
        self.after, self.proof, first = self.proposal(1, first_row, admission)
        _, _, later = self.proposal(2, self.row(lab._train_rows[gaps[14]]))
        first['validation_score'], later['validation_score'] = .3, .7
        options = {'engine': 'transformers', 'aime': {'data_policy': 'affine'}, 'model_options': {'seed': 23},
                   'wide_loop': dict(lab.wide)}
        parent = {**options, 'split_roles': dict(train='train', search='search', validation='validation')}
        child = {**options, 'split_roles': dict(train='train', search='meta_search', validation='meta_validation')}
        campaign = {'terms': 1, 'track': 'adaptive', 'protocol': 'aime', 'routing': 'ordered', 'policy_seed': 23}
        policy = {'campaign': campaign, 'trial_lab': child}
        method = {'method': 'meta_rsi', 'config': {'controller': policy, 'labs': {'math': parent, 'reflect': {}}}}
        self.result = {'status': 'finished', 'stop_reason': 'researcher_finished', 'shutdown_complete': True,
                       'cleanup': {'status': 'completed'}, 'events': [], 'framework': {'method': {
                       'method': 'registered_framework', 'config': {'method': method, 'plugins': []}}},
                       'controller_report': {'status': 'done', 'initial': self.seed_id, 'selected': self.seed_id,
                       'simulated': False, 'campaign': campaign, 'meta': [], 'attempts': [first, later],
                       'terms': [{'term': 1, 'start_id': self.seed_id, 'released_id': self.seed_id,
                                  'operators': ['data', 'data'], 'operator_calls': 2, 'trained_candidates': 0}]}}
        self.feedbacks = [('math.seed', {}, {'candidate_id': self.seed_id, 'data_count': 228, 'data_fresh': False}),
                          ('math.evaluate', {'split': 'validation'}, {})]
        for row in (first, later):
            args = {k: row[k] for k in ('parent', 'round', 'profile', 'operator')}
            self.feedbacks.append(('math.propose', args, {**args, 'candidate_id': row['candidate'], 'data_count': 229,
                                        'data_fresh': True, 'transition': deepcopy(row['transition'])}))
        self.feedbacks.append(('math.select', {'candidate': self.seed_id},
                               {'candidate_id': self.seed_id, 'baseline_id': self.seed_id, 'profile': PROFILE}))
        self.journal()

    @staticmethod
    def row(problem):
        return {'id': problem.id, 'prompt': problem.prompt,
                'completion': r'Synthetic fixture solution \boxed{' + str(problem.answer) + '}'}

    @staticmethod
    def write(path, value):
        raw = json_bytes(value)
        path.write_bytes(raw)
        return sha256(raw).hexdigest()

    def proposal(self, number, extra, admission=None):
        candidate = {**deepcopy(self.seed), 'data': [*self.seed['data'], extra]}
        key = self.lab._id(candidate)
        proof = self.lab._data_proof(key, candidate, 228)
        args = {'parent': self.seed_id, 'round': number, 'profile': 'compact', 'operator': 'data'}
        transition = {'edges': [], 'requires_refresh': False, 'verified_added': 1, 'refresh_proof': proof,
                      'synthesis': {'rule': 'observed-train-gap-affine-v1', 'fresh_blind_originals': 8,
                      'fresh_original_failures': int(admission is not None), 'nominated': int(admission is not None),
                      'verified_original_recoveries': int(admission is None), 'already_held': 0,
                      'rejected_by_anchor_or_verifier': 0, 'admitted': [admission] if admission else []}}
        self.write(self.artifacts / f'{key}.json', candidate)
        self.write(self.artifacts / f'fresh-{key}.json', proof)
        self.write(self.artifacts / f'proposal-{digest(args)}.json',
                   {'request': args, 'candidate_id': key, 'reason': None, 'transition': transition})
        report = {**args, 'term': 1, 'candidate': key, 'data_count': 229, 'training_performed': False,
                  'selected': False, 'data_fresh': True, 'transition': transition}
        return candidate, proof, report

    def journal(self, *, sealed=False):
        store = SQLiteExperienceStore(self.source / 'experience.sqlite3')
        try:
            with store.connection:
                store.connection.execute('DELETE FROM experience')
            for n, (name, args, data) in enumerate(self.feedbacks):
                record, call = f'operation-{n}', f'call-{n}'
                completed = ExecutionStatus.COMPLETED
                out = {'status': completed, 'simulated': False, 'call_id': call,
                       'data': {'protocol': PROFILE, 'simulated': False, 'training_performed': False, **data}}
                event = {'event_id': record, 'task_id': call, 'source': 'lab', 'status': completed.value,
                         'request': {'name': name, 'arguments': args, 'call_id': call},
                         'output': out, 'identity': {'call_id': call}}
                store.append(ExperienceRecord(record, 'runtime_feedback', 'decision_maker', None, 'fixture', False,
                    details={'operation': name, 'status': completed.value, 'event': encode(event)}))
            if sealed:
                store.append(ExperienceRecord('sealed-fixture', 'evaluation', 'shared', None, 'private', False,
                    details={'phase': 'host_finish'}))
        finally:
            store.close()

    def load(self):
        pin = self.write(self.source / 'result.json', self.result)
        return aime_model_stage.load_model_stage(self.lab, self.seed,
                                                {'source_run': str(self.source), 'result_sha256': pin})

    def test_earliest_real_round_wins_without_reading_scores_or_writing(self):
        candidate, proof, metadata = self.load()
        self.assertEqual((candidate, proof), (self.after, self.proof))
        self.assertEqual((metadata['source_round'], metadata['source_candidate_id'], metadata['added_count']),
                         (1, self.lab._id(self.after), 1))
        self.assertNotIn('Fixture', str(metadata))
        self.assertFalse(self.lab.root.exists())

    def test_preflight_fails_before_reading_any_source_artifacts(self):
        self.result['events'] = [{'phase': 'host_finish'}]
        with patch.object(aime_model_stage, '_feedback', side_effect=AssertionError('must not open journal')):
            with self.assertRaisesRegex(ValueError, 'sealed or final'):
                self.load()
            self.result['events'] = []
            self.result['controller_report']['selected'] = self.lab._id(self.after)
            with self.assertRaisesRegex(ValueError, 'unchanged native seed'):
                self.load()
            self.result['controller_report']['selected'] = self.seed_id
            self.result['controller_report']['attempts'][1]['training_performed'] = True
            with self.assertRaisesRegex(ValueError, 'optimizer training'):
                self.load()

    def test_does_not_skip_round_one_or_accept_nested_model(self):
        report = self.result['controller_report']
        report['meta'] = [{'target': 'schedule', 'trials': [{'attempts': [['model', 'compact']]}]}]
        with self.assertRaisesRegex(ValueError, 'trial cannot exclude optimizer training'):
            self.load()
        report['meta'] = []
        report['attempts'][0]['candidate'] = None
        with self.assertRaisesRegex(ValueError, 'earliest executed round'):
            self.load()

    def test_pin_and_effective_no_sealed_runtime(self):
        self.load()
        with self.assertRaisesRegex(ValueError, 'does not match the pin'):
            aime_model_stage.load_model_stage(self.lab, self.seed,
                {'source_run': str(self.source), 'result_sha256': '0' * 64})
        self.journal(sealed=True)
        with self.assertRaisesRegex(ValueError, 'contains final evaluation'):
            self.load()
        self.feedbacks[1][1]['split'] = 'test'
        self.journal()
        with self.assertRaisesRegex(ValueError, 'non-development evaluation'):
            self.load()

    def test_host_release_and_exact_proof_must_match(self):
        self.feedbacks[-1][1]['candidate'] = self.lab._id(self.after)
        self.journal()
        with self.assertRaisesRegex(ValueError, 'selection receipt'):
            self.load()
        self.feedbacks[-1][1]['candidate'] = self.seed_id
        self.journal()
        self.write(self.artifacts / f"fresh-{self.proof['candidate_id']}.json", {**self.proof, 'added_count': True})
        with self.assertRaisesRegex(ValueError, 'refresh proof does not match'):
            self.load()
