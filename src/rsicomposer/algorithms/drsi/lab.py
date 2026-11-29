"""Bind the stock MathLab to DRSI's development and sealed evaluations."""
from rsicomposer.api import MathLab, OperationCall
from . import evaluation


class StaticMathLab(MathLab):
    @staticmethod
    def validate_config(config):
        MathLab.validate_config(config)
        if config['split_roles'] not in ({'dev': 'dev'}, {'dev': 'dev', 'test': 'sealed'}):
            raise ValueError('DRSI expects dev=dev and optionally test=sealed')

    def evaluation_operations(self):
        return ('evaluate',)

    def candidate_identity_fields(self):
        return {'evaluate': ('instruction',)}

    def final_evaluations(self):
        if 'test' not in self.roles:
            return ()
        return (OperationCall('evaluate', evaluation('test')),)
