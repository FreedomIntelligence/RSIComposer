"""DRSI's math Lab: MathLab data, verifier and instruction runtime over artifact-search/v1.

A candidate is the solver the runtime accepts. The config is a MathLab config whose
split roles are dev, and optionally a sealed test split that the Host measures on
the selected candidate after the Controller finishes.
"""
from rsicomposer.api import MathLab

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
        super().__init__(context, config)

    @staticmethod
    def validate_config(config):
        MathLab.validate_config(config)
        if config['split_roles'] not in ({'dev': 'dev'}, {'dev': 'dev', 'test': 'sealed'}):
            raise ValueError('DRSI expects dev=dev and optionally test=sealed')

    @classmethod
    def math_config(cls, config):
        return config
