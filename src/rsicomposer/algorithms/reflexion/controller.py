"""Reflexion: the retry policy and the verbal self-reflection, over the Lab's HumanEval operations.

Reflecting on a failed attempt is research, so the Controller writes it with the
`decision_maker` model, using the pinned author's reflection prompt and decode.
It stores the reflection as an artifact and passes the reference to the Lab's
next `implement`; the actor's generation and the tests stay in the Lab.
"""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict

from rsicomposer.api import Decision, ExecutionStatus, OperationCall, emit_observation, observation_id

from ..shared.experiment import MethodEvents, ModelCalls
from .protocol import AuthorModel, author_generator, author_source, phase_seed, read_value, write_value


CONDITIONS = ('reflexion', 'without_reflection')


class Reflector:
    """The author's self-reflection on one failed attempt, written by the decision_maker model."""

    def __init__(self, context, options):
        self.artifacts = context.artifacts
        self.model = context.roles['decision_maker']
        self.seed, self.max_output_tokens = options['seed'], options['model']['max_output_tokens']
        self.generator = author_generator(author_source(options['source_dir']))
        # At most one reflection for each attempt that is retried.
        self.calls = ModelCalls(context, options['count'] * (options['max_iters'] - 1))

    def reflect(self, task, attempt, program, feedback):
        model = AuthorModel(self.calls, 'decision_maker', self.model, max_output_tokens=self.max_output_tokens,
                            seed=phase_seed(self.seed, task, attempt, 'reflect'))
        text = self.generator.self_reflection(read_value(self.artifacts, program, 'program'),
                                              read_value(self.artifacts, feedback, 'feedback'), model)
        return text, asdict(write_value(self.artifacts, text, 'reflection'))


class ReflexionController:
    def __init__(self, context, options):
        if options.get('condition') not in CONDITIONS:
            raise ValueError('Reflexion condition must be one of: ' + ', '.join(CONDITIONS))
        for name in ('count', 'max_iters'):
            if type(options.get(name)) is not int or options[name] < 1:
                raise ValueError(f'Reflexion {name} must be a positive integer')
        self.options = options
        self.emit = MethodEvents(context, 'reflexion')
        reflects = options['condition'] == 'reflexion' and options['max_iters'] > 1
        self.reflector = Reflector(context, options) if reflects else None
        self.task, self.attempt, self.sequence = 0, 1, 0
        self.program = self.tests = self.feedback = None
        self.pending = None
        self.receipts = set()
        self.results = []

    _FIELDS = ('task', 'attempt', 'sequence', 'program', 'tests', 'feedback', 'pending', 'results')

    def state(self):
        # The reflection for the next attempt is in `pending`: the implement call carries its reference.
        return {**{name: getattr(self, name) for name in self._FIELDS},
                'receipts': sorted(self.receipts), 'summary': self.emit.summary,
                'model_calls': self.reflector.calls.count if self.reflector else 0}

    def restore(self, state):
        if set(state) != {*self._FIELDS, 'receipts', 'summary', 'model_calls'}:
            raise ValueError('Unexpected Reflexion controller state')
        for name in self._FIELDS:
            setattr(self, name, deepcopy(state[name]))
        self.receipts = set(state['receipts'])
        self.emit.summary = state['summary']
        if self.reflector:
            self.reflector.calls.count = state['model_calls']

    def required_operations(self):
        return tuple('reflexion.' + name for name in ('tests', 'implement', 'execute', 'hidden'))

    def report(self):
        return self.emit.report()

    @contextmanager
    def context_scope(self, compactor, *, recent_limit):
        yield

    def decide(self, window):
        last = self.pending
        if last is None:
            operation, args = 'tests', {}
        else:
            operation, args = self.consume(window)
        dependencies = (last.decision_id,) if last else ()
        if operation is None:
            decision = Decision('finish', reason='Reflexion HumanEval evaluation completed',
                                depends_on_decision_ids=dependencies)
            request = None
        else:
            self.sequence += 1
            request = {'request_id': f'op-{self.sequence}', 'task': self.task, 'attempt': self.attempt, **args}
            call = OperationCall('reflexion.' + operation, request)
            decision = Decision.invoke(call, reason=f'Reflexion task {self.task + 1}, attempt {self.attempt}: {operation}', depends_on_decision_ids=dependencies)
        self.emit('decision', {'decision_id': decision.decision_id, 'kind': decision.kind,
            'operation': decision.operations[0].name if request is not None else None, 'request': request,
            'reason': decision.reason, 'depends_on_decision_ids': list(dependencies)})
        if operation is None:
            passed = sum(row['passed'] for row in self.results)
            self.emit('finish', {'method': 'reflexion', 'condition': self.options['condition'],
                'tasks': len(self.results), 'success_rate': passed / len(self.results),
                'task_results': self.results, 'training_submissions': 0})
            emit_observation('reflexion.summary', observation_id('reflexion.summary', 'run'),
                             fields={'correct': passed, 'total': len(self.results)})
        else:
            self.pending = decision
        return decision

    def consume(self, window):
        feedback = window.feedbacks[0] if window.feedbacks else None
        decision = self.pending
        call = decision.operations[0]
        if ((feedback is None or feedback.call_id != call.call_id)
                or feedback.status != ExecutionStatus.COMPLETED):
            raise RuntimeError('Reflexion operation did not complete')
        data = feedback.data
        receipt = data.get('receipt_id')
        if (data.get('request') != call.arguments or not isinstance(receipt, str)
                or not receipt or receipt in self.receipts):
            raise RuntimeError('Reflexion received an unmatched or duplicate Lab receipt')
        self.receipts.add(receipt)
        self.emit('receipt', {'receipt_id': receipt, 'decision_id': decision.decision_id,
            'request_id': call.arguments['request_id'], 'public': data['public'],
            'artifacts': [asdict(ref) for ref in feedback.artifacts]})

        name = call.name.split('.', 1)[1]
        scope = f'task-{call.arguments["task"]}'
        attempt = call.arguments['attempt']
        subject = observation_id('reflexion', scope, attempt)
        if name in ('implement', 'tests'):
            links = {'depends_on': list(decision.depends_on_decision_ids)} if decision.depends_on_decision_ids else {}
            if name == 'implement' and attempt > 1:
                links['derived_from'] = [observation_id('reflexion', scope, attempt - 1)]
            if name == 'implement':
                links['content'] = [data['program']['digest']]
            emit_observation('reflexion.action', feedback.call_id, scope=scope, subject=subject,
                             links=links, fields={'attempt': attempt, 'operation': name})
        if name in ('execute', 'hidden') and type(data.get('passed')) is bool:
            emit_observation('reflexion.test', feedback.call_id, scope=scope, subject=subject,
                             links={'evaluates': [subject]}, fields={'attempt': attempt, 'suite': name, 'passed': data['passed']})
        if name == 'tests':
            self.tests = data['tests']
            return 'implement', {}
        if name == 'implement':
            self.program = data['program']
            self.emit('candidate', {'candidate_id': 'code-' + self.program['digest'][:20],
                'task': self.task, 'round': self.attempt})
            return 'execute', {'program': self.program, 'tests': self.tests}
        if name == 'execute':
            if type(data['passed']) is not bool:
                raise RuntimeError('Invalid Reflexion internal-test result')
            if data['passed'] or self.attempt >= self.options['max_iters']:
                return 'hidden', {'program': self.program}
            self.feedback = data['feedback']
            return self.retry(self.reflect(decision) if self.reflector else None)

        if name != 'hidden' or type(data['passed']) is not bool:
            raise RuntimeError('Invalid Reflexion final-test result')
        self.results.append({'task_id': data['task_id'], 'attempts': self.attempt, 'passed': data['passed']})
        self.emit('evaluation', {'candidate_id': 'code-' + self.program['digest'][:20],
            'task': self.task, 'phase': 'hidden', 'round': self.attempt, 'count': 1,
            'score': int(data['passed']), 'protocol': 'reflexion-official-humaneval', 'receipt_id': receipt})
        self.task += 1
        self.attempt = 1
        self.program = self.tests = self.feedback = None
        return ('tests', {}) if self.task < self.options['count'] else (None, {})

    def reflect(self, decision):
        text, reflection = self.reflector.reflect(self.task, self.attempt, self.program, self.feedback)
        scope = f'task-{self.task}'
        self.emit('reflection', {'decision_id': decision.decision_id, 'task': self.task, 'attempt': self.attempt,
                                 'reflection': reflection, 'text': text})
        emit_observation('reflexion.action', observation_id('reflexion.reflect', scope, self.attempt), scope=scope,
                         subject=observation_id('reflexion', scope, self.attempt),
                         links={'depends_on': [decision.decision_id]},
                         fields={'attempt': self.attempt, 'operation': 'reflect'})
        return reflection

    def retry(self, reflection):
        self.attempt += 1
        return 'implement', {'program': self.program, 'feedback': self.feedback, 'reflection': reflection}
