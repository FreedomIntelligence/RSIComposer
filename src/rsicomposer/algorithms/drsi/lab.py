"""DRSI's math Lab: MathLab data, verifier and instruction runtime over artifact-search/v1.

A candidate is the solver the runtime accepts. The config is a MathLab config whose
split roles are dev, and optionally a sealed test split that the Host measures on
the selected candidate after the Controller finishes, and with the run's
`monitor_sealed` on each new incumbent during the run. `test_trials` (1 to 16,
default 1) is how many answers per problem those measurements take.

An evaluation can answer every problem `trials` times: its `scores` are then each
problem's fraction of correct attempts, `attempt_scores` has one score per attempt,
and feedback rows and read_feedback offsets are per attempt, a problem's attempts
adjacent. Repeated attempts differ only when the actor samples (actor_temperature > 0).
"""
from dataclasses import replace

from rsicomposer.api import LabToolError, MathLab

from ..shared.math_search import MathSearchLab


class DRSIMathLab(MathSearchLab):
    receipt_kind = 'drsi'
    reports_feedback = True
    search_splits = ('dev',)
    sealed_baseline = False
    measured_selection = True
    primary_metric = MathLab.primary_metric

    def __init__(self, context, config):
        self.validate_config(config)
        self.sealed_split = 'test' if 'test' in config['split_roles'] else None
        self.test_trials = config.get('test_trials', 1)
        super().__init__(context, config)

    @staticmethod
    def validate_config(config):
        MathLab.validate_config(DRSIMathLab.math_config(config))
        if config['split_roles'] not in ({'dev': 'dev'}, {'dev': 'dev', 'test': 'sealed'}):
            raise ValueError('DRSI expects dev=dev and optionally test=sealed')
        trials = config.get('test_trials', 1)
        if type(trials) is not int or not 1 <= trials <= 16:
            raise ValueError('test_trials must be an integer from 1 to 16')
        if 'test_trials' in config and 'test' not in config['split_roles']:
            raise ValueError('test_trials requires the sealed test split')

    @classmethod
    def math_config(cls, config):
        return {key: value for key, value in config.items() if key != 'test_trials'}

    def final_evaluations(self):
        return self._test_trials(super().final_evaluations())

    def monitor_evaluations(self, candidate_id):
        return self._test_trials(super().monitor_evaluations(candidate_id))

    def _test_trials(self, calls):
        if self.test_trials == 1:
            return calls
        return tuple(replace(call, arguments={**call.arguments, 'trials': self.test_trials}) for call in calls)

    def describe(self):
        specs = super().describe()
        specs[1].input_schema['properties'].update(trials={'type': 'integer', 'minimum': 1, 'maximum': 16})
        return specs

    def trials(self, request):
        trials = request.get('trials', 1)
        if type(trials) is not int or not 1 <= trials <= 16:
            raise LabToolError('trials must be an integer from 1 to 16')
        return trials

    def problems(self, arguments):
        # Each selected problem once per trial, trials adjacent.
        trials = self.trials(arguments['request'])
        return [problem for problem in super().problems(arguments) for _ in range(trials)]

    def result_data(self, records, ref, arguments):
        data = super().result_data(records, ref, arguments)
        trials = self.trials(arguments['request'])
        if trials == 1:
            return data
        attempts = data['scores']
        return {**data, 'trials': trials, 'attempt_scores': attempts,
                'scores': [sum(attempts[start:start + trials]) / trials for start in range(0, len(attempts), trials)],
                'trace_refs': data['trace_refs'][:len(attempts) // trials]}
