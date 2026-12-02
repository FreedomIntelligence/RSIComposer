"""Measure the fixed solver once on development data, then finish."""
from copy import deepcopy

from rsicomposer.algorithms.single_loop import SingleLoopController
from rsicomposer.api import ExecutionStatus, OperationCall
from . import INSTRUCTION, VERSION, evaluation


class StaticController(SingleLoopController):
    def __init__(self, context, config):
        self.validate_config(config)
        super().__init__('math.evaluate', arguments=evaluation('dev'))
        self.metric = context.lab_catalog.primary_metric('math')
        self.development = None

    @staticmethod
    def validate_config(config):
        if config:
            raise ValueError('DRSI static-v1 takes no Controller options')

    def _observe_receipt(self, receipt):
        if receipt.status != ExecutionStatus.COMPLETED:
            raise RuntimeError('Missing or failed DRSI development evaluation')
        count = receipt.data.get('count')
        if (receipt.data.get('split') != 'dev' or receipt.data.get('scored') is not True
                or type(count) is not int or count < 1):
            raise ValueError('Expected a scored development receipt')
        self.development = {'accuracy': self.metric.value(receipt.data), 'count': count,
                            'simulated': receipt.simulated, 'call_id': receipt.call_id}

    def report(self):
        return {'mode': VERSION, 'solver_instruction': INSTRUCTION, 'development': self.development}

    def state(self):
        # static-v1 keeps the submitted ID even after the measurement is consumed.
        call_id = self.pending.call_id if self.pending is not None else None
        if self.development is not None:
            call_id = self.development['call_id']
        return {'call_id': call_id, 'development': deepcopy(self.development)}

    def restore(self, state):
        call_id, development = state['call_id'], state['development']
        self.pending = (OperationCall(self.operation, self.arguments, call_id=call_id)
                        if call_id is not None and development is None else None)
        self.submitted = int(call_id is not None)
        self.development = deepcopy(development)
