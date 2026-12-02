"""Bind the prompt-search solver to a scored evaluation of the entire dev split."""
from dataclasses import asdict, replace
import json

from rsicomposer.api import ArtifactRef, ExecutionStatus, LabToolError, OperationCall, OperationResult, OperationSpec

from .lab import StaticMathLab


class PromptSearchMathLab(StaticMathLab):
    def __init__(self, context, config):
        super().__init__(context, config)
        self._evaluations: dict[str, tuple[str, ArtifactRef]] = {}
        self._selected_call_id = None

    def describe(self):
        return (*super().describe(), OperationSpec(
            'select', 'Select the solver from a completed full development evaluation.',
            {'type': 'object', 'properties': {'evaluation_call_id': {'type': 'string', 'minLength': 1}},
             'required': ['evaluation_call_id'], 'additionalProperties': False}, idempotent=True))

    def evaluate(self, call_id, arguments):
        split = arguments['split']
        if call_id in self._evaluations:
            raise ValueError('An existing development evaluation owns this call_id')
        if split == 'test' and split in self.roles and arguments['instruction'] != self._selected_instruction():
            raise LabToolError('The sealed evaluation must use the selected solver instruction')
        if split == 'dev':
            # MathLab records this ID alongside the exact instruction in the scored trace.
            arguments = {**arguments, 'evaluation_call_id': call_id}
        result = super().evaluate(call_id, arguments)
        # MathLab only scores distinct, known problem IDs. Its actual record count also
        # recognizes a request listing all dev IDs explicitly, in any order.
        if (split == 'dev' and result.status == ExecutionStatus.COMPLETED and result.data['scored'] is True
                and result.data['count'] == len(self.datasets['dev'])):
            trace, = result.artifacts
            result = replace(result, data={**result.data, 'evaluation_call_id': call_id})
            self._evaluations[call_id] = (arguments['instruction'], trace)
        return result

    def execute(self, call):
        if call.name != 'select':
            return super().execute(call)
        if not isinstance(call.arguments, dict) or set(call.arguments) != {'evaluation_call_id'}:
            raise LabToolError('select requires only evaluation_call_id')
        evaluation_id = call.arguments['evaluation_call_id']
        if not isinstance(evaluation_id, str) or evaluation_id not in self._evaluations:
            raise LabToolError('select requires a successful evaluation of the complete dev split')
        self._verify_evaluation(evaluation_id, *self._evaluations[evaluation_id])
        self._selected_call_id = evaluation_id
        return OperationResult('Selected the development solver', (), False,
                               data={'evaluation_call_id': evaluation_id}, call_id=call.call_id)

    def _verify_evaluation(self, evaluation_id, instruction, trace):
        if trace.kind != 'math-evaluation':
            raise ValueError('Expected a development math evaluation trace')
        try:
            evidence = json.loads(self.artifacts.read(trace))
            recorded_ids = sorted(row['id'] for row in evidence['records'])
        except (KeyError, TypeError, ValueError, FileNotFoundError) as error:
            raise ValueError('Cannot verify the development evaluation trace') from error
        if (evidence.get('binding') != self.binding() or evidence.get('split') != 'dev'
                or evidence.get('evaluation_call_id') != evaluation_id or evidence.get('instruction') != instruction
                or recorded_ids != sorted(problem.id for problem in self.datasets['dev'])):
            raise ValueError('Development evaluation trace does not match its call, instruction or full dev split')

    def _selected_instruction(self):
        if self._selected_call_id is None:
            raise ValueError('Sealed evaluation requires a selected full development evaluation')
        instruction, trace = self._evaluations[self._selected_call_id]
        self._verify_evaluation(self._selected_call_id, instruction, trace)
        return instruction

    def final_evaluations(self):
        if 'test' not in self.roles:
            return ()
        return (OperationCall('evaluate', {'split': 'test', 'instruction': self._selected_instruction()}),)

    def state(self):
        return {'binding': super().state(), 'selected_call_id': self._selected_call_id,
                'evaluations': {key: {'instruction': instruction, 'trace': asdict(trace)}
                                for key, (instruction, trace) in self._evaluations.items()}}

    def restore(self, state):
        if not isinstance(state, dict) or set(state) != {'binding', 'evaluations', 'selected_call_id'}:
            raise ValueError('Invalid prompt search Lab checkpoint')
        super().restore(state['binding'])
        saved, selected = state['evaluations'], state['selected_call_id']
        if (not isinstance(saved, dict) or
                (selected is not None and (not isinstance(selected, str) or selected not in saved))):
            raise ValueError('Checkpoint selection must reference a full development evaluation')
        evaluations = {}
        for key, entry in saved.items():
            if (not isinstance(key, str) or not key.strip() or len(key) > 200 or not isinstance(entry, dict)
                    or set(entry) != {'instruction', 'trace'} or not isinstance(entry['instruction'], str)
                    or not entry['instruction'].strip()):
                raise ValueError('Invalid saved development evaluation')
            try:
                trace = ArtifactRef(**entry['trace'])
            except (TypeError, ValueError) as error:
                raise ValueError('Invalid saved development trace reference') from error
            self._verify_evaluation(key, entry['instruction'], trace)
            evaluations[key] = (entry['instruction'], trace)
        self._evaluations, self._selected_call_id = evaluations, selected
