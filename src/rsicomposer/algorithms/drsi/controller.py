"""Measure the fixed solver once on development data, then finish."""
from rsicomposer.api import Decision, ExecutionStatus, OperationCall
from . import INSTRUCTION, VERSION, evaluation


class StaticController:
    def __init__(self, context, config):
        self.metric = context.lab_catalog.primary_metric('math')
        self.call_id = None
        self.development = None

    @staticmethod
    def validate_config(config):
        if config:
            raise ValueError('DRSI static-v1 takes no Controller options')

    def required_operations(self):
        return ('math.evaluate',)

    def decide(self, window):
        if self.call_id is None:
            call = OperationCall('math.evaluate', evaluation('dev'))
            self.call_id = call.call_id
            return Decision.invoke(call, reason='Measure the fixed DRSI solver on dev')
        if self.development is None:
            if self.call_id in window.pending:
                return Decision('wait', reason='Waiting for the development measurement')
            receipt = next((row for row in window.feedbacks if row.call_id == self.call_id), None)
            if receipt is None or receipt.status != ExecutionStatus.COMPLETED:
                raise RuntimeError('Missing or failed DRSI development evaluation')
            if receipt.data.get('split') != 'dev' or receipt.data.get('scored') is not True:
                raise ValueError('Expected a scored development receipt')
            self.development = {'accuracy': self.metric.value(receipt.data), 'count': receipt.data['count'],
                                'simulated': receipt.simulated, 'call_id': receipt.call_id}
        return Decision('finish', reason='Fixed solver measured')

    def report(self):
        return {'mode': VERSION, 'solver_instruction': INSTRUCTION, 'development': self.development}

    def state(self):
        return {'call_id': self.call_id, 'development': self.development}

    def restore(self, state):
        self.call_id = state['call_id']
        self.development = state['development']
