"""Replay a sequence of solver instructions as successive incumbents.

The Controller registers each instruction in order, evaluates it once on the
development split, and reports it as the incumbent (the first as kept, the rest as
applied); it then selects the last one and finishes. It proposes nothing. With the
run's `monitor_sealed` switch on, the Host measures each of them on the sealed split
as it becomes the incumbent, so a finished search's incumbents can be measured on
the test split after the fact, in their original order.
"""
from copy import deepcopy

from rsicomposer.api import (Decision, ExecutionStatus, OperationCall, report_version,
                             report_version_evaluation, report_version_selection)
from rsicomposer.loops.contracts.options import reject_unknown_options


class ReplayController:
    mode = 'replay'

    def __init__(self, context, config):
        self.validate_config(config)
        self.instructions = list(config['instructions'])
        self.labels = list(config.get('labels') or [f'Incumbent {n}' for n in range(1, len(self.instructions) + 1)])
        self.metric = context.lab_catalog.primary_metric('math')
        self.index, self.phase = 0, 'register'
        self.pending_call_id = self.candidate_id = None
        self.measured = []  # One row per replayed instruction: its candidate ID and development score.

    @classmethod
    def validate_config(cls, config):
        if not isinstance(config, dict) or config.get('mode') != cls.mode:
            raise ValueError('DRSI replay requires mode=replay')
        reject_unknown_options(config, {'mode', 'instructions', 'labels'}, 'the DRSI replay Controller config')
        instructions = config.get('instructions')
        if (not isinstance(instructions, list) or not 1 <= len(instructions) <= 100
                or any(not isinstance(text, str) or len(text) > 2048 for text in instructions)
                or len(set(instructions)) != len(instructions)):
            raise ValueError('instructions must list 1 to 100 distinct texts of at most 2048 characters')
        labels = config.get('labels')
        if labels is not None and (not isinstance(labels, list) or len(labels) != len(instructions)
                                   or any(not isinstance(label, str) or not label.strip() for label in labels)):
            raise ValueError('labels must name each instruction')

    def required_operations(self):
        return ('math.register', 'math.evaluate', 'math.select')

    def required_profiles(self):
        return {'math': 'artifact-search/v1'}

    def _observe(self, receipt):
        if receipt.status != ExecutionStatus.COMPLETED:
            raise RuntimeError(f'DRSI replay {self.phase} call {receipt.call_id} did not complete')
        data = receipt.data
        if self.phase == 'register':
            self.candidate_id, self.phase = data['candidate_id'], 'evaluate'
            parents = [self.measured[-1]['candidate_id']] if self.measured else []
            report_version(self.candidate_id, label=self.labels[self.index], round_index=self.index, parent_ids=parents)
        elif self.phase == 'evaluate':
            if data.get('valid') is not True or data.get('scored') is not True:
                raise ValueError('Expected a scored development receipt')
            report_version_evaluation(self.candidate_id, receipt.call_id)
            self.measured.append({'label': self.labels[self.index], 'candidate_id': self.candidate_id,
                                  'score': self.metric.value(data), 'call_id': receipt.call_id})
            report_version_selection(self.candidate_id, step=self.index, action='applied' if self.index else 'kept')
            self.index += 1
            self.phase = 'register' if self.index < len(self.instructions) else 'select'
        else:
            if data.get('candidate_id') != self.candidate_id:
                raise ValueError('DRSI selection receipt did not confirm the last replayed solver')
            report_version_selection(self.candidate_id, step=self.index, event_id=receipt.call_id)
            self.phase = 'finished'
        self.pending_call_id = None

    def decide(self, window):
        if self.pending_call_id is not None:
            if self.pending_call_id in window.pending:
                return Decision('wait', reason=f'Waiting for DRSI replay {self.phase} call {self.pending_call_id}')
            receipt = next((row for row in window.feedbacks if row.call_id == self.pending_call_id), None)
            if receipt is None:
                raise RuntimeError(f'DRSI replay requires the {self.phase} receipt')
            self._observe(receipt)
        if self.phase == 'finished':
            return Decision('finish', reason='Every instruction was replayed and the last one selected')
        if self.phase == 'register':
            arguments = {'candidate': {'instruction': self.instructions[self.index]}}
        elif self.phase == 'evaluate':
            arguments = {'candidate_id': self.candidate_id, 'split': 'dev', 'indices': None, 'baseline': not self.measured}
        else:
            arguments = {'candidate_id': self.candidate_id}
        call = OperationCall(f'math.{self.phase}', arguments)
        self.pending_call_id = call.call_id
        return Decision.invoke(call, reason=f'DRSI replay {self.phase} of instruction {self.index + 1}')

    def report(self):
        return {'mode': self.mode, 'replayed': deepcopy(self.measured)}

    def state(self):
        return deepcopy({'index': self.index, 'phase': self.phase, 'pending_call_id': self.pending_call_id,
                         'candidate_id': self.candidate_id, 'measured': self.measured})

    def restore(self, state):
        state = deepcopy(state)
        self.index, self.phase, self.pending_call_id = state['index'], state['phase'], state['pending_call_id']
        self.candidate_id, self.measured = state['candidate_id'], state['measured']
