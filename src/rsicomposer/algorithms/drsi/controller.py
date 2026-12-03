"""Measure the fixed solver once on development data, select it, then finish."""
from copy import deepcopy

from rsicomposer.api import (Decision, ExecutionStatus, OperationCall, report_version,
                             report_version_evaluation, report_version_selection)
from . import INSTRUCTION, VERSION


class StaticController:
    def __init__(self, context, config):
        self.validate_config(config)
        self.metric = context.lab_catalog.primary_metric('math')
        self.phase = 'register'
        self.pending_call_id = self.candidate_id = self.development = None

    @staticmethod
    def validate_config(config):
        if config:
            raise ValueError('DRSI static-v1 takes no Controller options')

    def required_operations(self):
        return ('math.register', 'math.evaluate', 'math.select')

    def required_profiles(self):
        return {'math': 'artifact-search/v1'}

    def _observe(self, receipt):
        if receipt.status != ExecutionStatus.COMPLETED:
            raise RuntimeError(f'Missing or failed DRSI {self.phase} receipt')
        data = receipt.data
        if self.phase == 'register':
            self.candidate_id, self.phase = data['candidate_id'], 'evaluate'
            report_version(self.candidate_id, label='Fixed solver', round_index=0, parent_ids=())
        elif self.phase == 'evaluate':
            scores = data.get('scores')
            if data.get('valid') is not True or data.get('scored') is not True or not isinstance(scores, list) or not scores:
                raise ValueError('Expected a scored development receipt')
            self.development = {'accuracy': self.metric.value(data), 'count': len(scores),
                                'simulated': receipt.simulated, 'call_id': receipt.call_id,
                                'candidate_id': self.candidate_id}
            report_version_evaluation(self.candidate_id, receipt.call_id)
            self.phase = 'select'
        else:
            if data.get('candidate_id') != self.candidate_id:
                raise ValueError('DRSI selection receipt did not confirm the measured solver')
            report_version_selection(self.candidate_id, step=0, event_id=receipt.call_id)
            self.phase = 'finished'
        self.pending_call_id = None

    def decide(self, window):
        if self.pending_call_id is not None:
            if self.pending_call_id in window.pending:
                return Decision('wait', reason=f'Waiting for DRSI {self.phase} call {self.pending_call_id}')
            receipt = next((row for row in window.feedbacks if row.call_id == self.pending_call_id), None)
            if receipt is None:
                raise RuntimeError(f'DRSI static requires the {self.phase} receipt')
            self._observe(receipt)
        if self.phase == 'finished':
            return Decision('finish', reason='The Lab confirmed the measured fixed solver')
        arguments = {'register': {'candidate': {'instruction': INSTRUCTION}},
                     'evaluate': {'candidate_id': self.candidate_id, 'split': 'dev', 'indices': None, 'baseline': True},
                     'select': {'candidate_id': self.candidate_id}}[self.phase]
        call = OperationCall(f'math.{self.phase}', arguments)
        self.pending_call_id = call.call_id
        return Decision.invoke(call, reason=f'DRSI static {self.phase} of the fixed solver')

    def report(self):
        return {'mode': VERSION, 'solver_instruction': INSTRUCTION, 'development': deepcopy(self.development)}

    def state(self):
        return {'phase': self.phase, 'pending_call_id': self.pending_call_id, 'candidate_id': self.candidate_id,
                'development': deepcopy(self.development)}

    def restore(self, state):
        self.phase, self.pending_call_id = state['phase'], state['pending_call_id']
        self.candidate_id, self.development = state['candidate_id'], deepcopy(state['development'])
