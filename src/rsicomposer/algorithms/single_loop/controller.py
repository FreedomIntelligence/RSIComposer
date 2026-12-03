"""Fixed iteration scheduling with feedback from a configured Lab operation."""
from rsicomposer.api import reject_unknown_options
from copy import deepcopy

from rsicomposer.api import Decision, ExecutionStatus, OperationCall, config_json as _json


class SingleLoopController:
    """Repeat one Lab iteration, observing its receipt before the next call.

    It only repeats the configured operation with the configured arguments and decides
    nothing from the receipts, so it suits a fixed measurement. A method that proposes,
    filters or selects needs a Controller that makes those choices.
    """
    def __init__(self, operation, *, iterations=1, arguments=None, stop_on_failure=True):
        SingleLoopController.validate_config(dict(
            operation=operation, iterations=iterations, arguments={} if arguments is None else arguments,
            stop_on_failure=stop_on_failure))
        self.operation, self.iterations = operation, iterations
        self.arguments = deepcopy(arguments or {})
        self.stop_on_failure = stop_on_failure
        self.submitted = 0
        self.pending = None

    @staticmethod
    def validate_config(config):
        reject_unknown_options(config, {'operation', 'iterations', 'arguments', 'stop_on_failure'}, 'the single_loop Controller config')
        if not isinstance(config.get('operation'), str) or not config['operation'].strip():
            raise ValueError('single_loop requires a Lab operation name')
        count = config.get('iterations', 1)
        if type(count) is not int or count < 1:
            raise ValueError('iterations must be a positive integer')
        if not isinstance(config.get('arguments', {}), dict):
            raise TypeError('arguments must be an object')
        _json(config.get('arguments', {}))
        if type(config.get('stop_on_failure', True)) is not bool:
            raise TypeError('stop_on_failure must be boolean')

    def required_operations(self) -> tuple[str, ...]:
        return (self.operation,)

    def _observe_receipt(self, receipt):
        """Methods may validate the matched terminal receipt and retain its measurements."""

    def decide(self, window):
        if self.pending is not None:
            call_id = self.pending.call_id
            if call_id in window.pending:
                return Decision('wait', reason=f'Waiting for Lab iteration {self.submitted}')
            feedback = next((row for row in window.feedbacks if row.call_id == call_id), None)
            if feedback is None:
                raise RuntimeError('single_loop requires the previous iteration receipt')
            self._observe_receipt(feedback)
            if feedback.status != ExecutionStatus.COMPLETED and self.stop_on_failure:
                return Decision('finish', reason='Lab iteration failed; stopped by configured policy')
            self.pending = None
        if self.submitted >= self.iterations:
            return Decision('finish', reason='Configured iterations completed; see receipts for outcomes')
        self.submitted += 1
        self.pending = OperationCall(self.operation, deepcopy(self.arguments))
        return Decision.invoke(self.pending, reason=f'Run configured Lab iteration {self.submitted}')
