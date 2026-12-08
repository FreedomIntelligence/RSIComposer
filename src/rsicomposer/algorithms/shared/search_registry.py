"""Immutable candidate registration shared by artifact-search Labs."""
from copy import deepcopy
from functools import wraps
from threading import RLock

from rsicomposer.api import DEV, SEALED, Invariant, LabToolError, OperationCall, OperationSpec


def _registry_locked(method):
    @wraps(method)
    def locked(self, *args, **kwargs):
        if not hasattr(self, '_search_lock'):
            self._search_lock = RLock()
        with self._search_lock:
            return method(self, *args, **kwargs)
    return locked


def operation(name, **fields):
    return OperationSpec(name, f'Artifact search {name}', {'type': 'object',
        'properties': {key: {'type': kind} for key, kind in fields.items()},
        'required': list(fields)}, idempotent=True)


class SearchRegistry:
    """Candidate ownership and selection; split authorization belongs to the host.

    sealed_split is None for a Lab without a sealed split: its selection names no
    final measurement, so the selection invariants do not apply. sealed_baseline
    says whether the final plan also measures the baseline; measured_selection
    asks the host to accept only a selection measured on a whole development split.
    """
    search_splits = ('search', 'validation')
    sealed_split = 'test'
    sealed_baseline = True
    measured_selection = False

    def _search_init(self):
        self._search_lock = RLock()
        self.candidate_registry = {}
        self.baseline_ids = {}
        self.selected_id = None

    def profiles(self):
        return ('artifact-search/v1',)

    def invariants(self):
        if self.sealed_split is None:
            return ()
        # Proposals are the Controller's research step; the host still requires a measured
        # baseline before a candidate can be selected.
        return (Invariant.baseline_before('select'),
                *((Invariant.measured_selection(),) if self.measured_selection else ()))

    def candidate_identity_fields(self):
        return {'select': ('candidate_id',)} if self.sealed_split and self.measured_selection else {}

    def split_roles(self):
        return {**dict.fromkeys(self.search_splits, DEV), **({self.sealed_split: SEALED} if self.sealed_split else {})}

    @_registry_locked
    def _search_state(self):
        return {'candidates': deepcopy(self.candidate_registry),
                'baselines': dict(self.baseline_ids), 'selected': self.selected_id}

    @_registry_locked
    def _restore_search(self, state):
        candidates = state['candidates']
        if any(self._candidate_id(candidate) != key for key, candidate in candidates.items()):
            raise ValueError('Candidate registry identity mismatch')
        if any(key not in candidates for key in state['baselines'].values()) or (
                state['selected'] is not None and state['selected'] not in candidates):
            raise ValueError('Selection references an unregistered candidate')
        self.candidate_registry = deepcopy(candidates)
        self.baseline_ids, self.selected_id = dict(state['baselines']), state['selected']

    def _search_specs(self, **evaluate_fields):
        return (operation('register', candidate='object'),
                operation('evaluate', candidate_id='string', split='string',
                          indices=['array', 'null'], **evaluate_fields),
                operation('select', candidate_id='string'))

    def _canonical(self, candidate):
        """The stored form of a submitted candidate; _candidate_id identifies this form."""
        return deepcopy(candidate)

    @_registry_locked
    def _register(self, request):
        candidate = self._canonical(request['candidate'])
        key = self._candidate_id(candidate)
        # The validated content identity may have another equivalent artifact/path.
        self.candidate_registry.setdefault(key, candidate)
        return {'candidate_id': key}

    @_registry_locked
    def _candidate(self, request):
        key = request['candidate_id']
        if key not in self.candidate_registry:
            raise LabToolError('Evaluate requires an immutable registered candidate')
        return deepcopy(self.candidate_registry[key])

    @_registry_locked
    def _select(self, request):
        self._candidate(request)
        self.selected_id = request['candidate_id']
        return {'candidate_id': self.selected_id}

    @_registry_locked
    def _record_baseline(self, request):
        if request.get('baseline') is True:
            self.baseline_ids.setdefault(request.get('label', 'initial'), request['candidate_id'])

    def _indices(self, request, size):
        indices = request.get('indices')
        if indices is None:
            return list(range(size))
        if (not isinstance(indices, list) or not indices or len(set(indices)) != len(indices)
                or any(type(i) is not int or not 0 <= i < size for i in indices)):
            raise LabToolError('indices must be distinct valid example offsets')
        return indices

    def final_evaluations(self):
        if self.selected_id is None or self.sealed_split is None:
            return ()
        finals = [('test_selected', self.selected_id)]
        if self.sealed_baseline:
            baseline = next(iter(self.baseline_ids.values()), None)
            if baseline is None:
                raise ValueError('Final measurement requires a measured baseline')
            finals.insert(0, ('test_initial', baseline))
        return tuple(self._sealed_evaluation(key, f'host-final-{label}', label) for label, key in finals)

    @_registry_locked
    def monitor_evaluations(self, candidate_id):
        """The Host's sealed measurement of a registered candidate that became the incumbent during the run."""
        if self.sealed_split is None or candidate_id not in self.candidate_registry:
            return ()
        return (self._sealed_evaluation(candidate_id, 'host-monitor', 'monitor'),)

    def _sealed_evaluation(self, key, request_id, label):
        return OperationCall('evaluate', {'candidate_id': key, 'split': self.sealed_split, 'indices': None,
                                          'request_id': request_id, 'round': -1, 'label': label})
