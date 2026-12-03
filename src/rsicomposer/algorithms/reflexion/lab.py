"""HumanEval operations of the actor: the pinned author prompts and isolated tests.

The Lab writes internal tests and programs with the actor model and runs them.
Reflecting on a failed attempt is the Controller's work; ``implement`` takes the
Controller's reflection as an artifact reference. The task prompts are the
unlabeled ``prompts`` split. The benchmark's hidden tests are the sealed
``hidden`` split: the Host runs them after the Controller finishes, on the
program the Controller selected for each task.
"""
from dataclasses import asdict
import random
from uuid import uuid4

from rsicomposer.api import (
    SEALED, TRAIN_UNLABELED, MetricSpec, OperationCall, OperationResult, OperationSpec, ResourceRequest,
)

from ..shared.experiment import ModelCalls
from .executor import SandboxedExecutor
from .protocol import (
    HIDDEN, PROMPTS, AuthorModel, author_generator, author_source, load_tasks, phase_seed, positive, positive_section, read_value,
    validate_common, write_value,
)


OPERATIONS = {
    'tests': 'Write internal tests',
    'implement': 'Write a program',
    'execute': 'Run the internal tests',
    'select': "Record the Controller's final program of a task for the Host's evaluation",
    'evaluate': 'Run the hidden tests on every selected program',
}
# The split each operation reads; the others read no task data and take no split.
SPLITS = {'tests': PROMPTS, 'implement': PROMPTS, 'evaluate': HIDDEN}


def validate_config(config):
    owner = 'the reflexion Lab config'
    validate_common(config, {'data', 'parameters', 'max_model_calls'}, owner)
    positive_section(config, 'data', ('count',), owner)
    positive_section(config, 'parameters', ('max_internal_tests',), owner)
    positive(config.get('max_model_calls'), 'max_model_calls')


class HumanEvalLab:
    def __init__(self, context, config):
        self.config, self.context = config, context
        self.source = author_source(config['source_dir'])
        self.tasks = load_tasks(self.source, config['data']['count'])
        self.calls = ModelCalls(context, config['max_model_calls'])
        self.generator_model = context.roles['actor']
        self.generator = author_generator(self.source)
        self.executor = self.create_executor()
        self.programs = {}  # task -> digests of the programs `implement` wrote for it
        self.selected = {}  # task -> the program reference the Controller selected

    def resource_roles(self):
        return {'evaluator': ResourceRequest()}

    def model_roles(self):
        return {'generator': self.generator_model}

    def split_roles(self):
        return {PROMPTS: TRAIN_UNLABELED, HIDDEN: SEALED}

    def evaluation_operations(self):
        return ('evaluate',)

    def primary_metric(self):
        return MetricSpec('success_rate', 'maximize', 'reflexion-official-humaneval')

    def final_evaluations(self):
        return (OperationCall('evaluate', {'split': HIDDEN}),) if self.selected else ()

    def create_executor(self):
        return SandboxedExecutor(self.source, self.context)

    def state(self):
        # Tasks, the author generator and the sandbox are rebuilt from config.
        return {'model_calls': self.calls.count,
                'programs': {str(task): sorted(digests) for task, digests in self.programs.items()},
                'selected': {str(task): ref for task, ref in self.selected.items()}}

    def restore(self, state):
        self.calls.count = state['model_calls']
        self.programs = {int(task): set(digests) for task, digests in state['programs'].items()}
        self.selected = {int(task): ref for task, ref in state['selected'].items()}

    def describe(self):
        # Every operation reads its inputs from immutable artifacts, uses a seed fixed by
        # (task, attempt, phase) and writes only new artifacts; a repeated call after a crash
        # repeats model calls against the budget restored with the in-flight state.
        return tuple(OperationSpec(name, title, {'type': 'object'}, idempotent=True)
                     for name, title in OPERATIONS.items())

    def get(self, value, kind):
        return read_value(self.context.artifacts, value, kind)

    def put(self, value, kind):
        return write_value(self.context.artifacts, value, kind)

    def execute(self, call):
        request, name = call.arguments, call.name
        if name not in OPERATIONS:
            raise ValueError('Unknown Reflexion operation')
        if request.get('split') != SPLITS.get(name):
            raise ValueError(f'Reflexion {name} reads split {SPLITS.get(name)}')
        if name == 'evaluate':
            return self.evaluate(request)
        index = request['task']
        if type(index) is not int or not 0 <= index < len(self.tasks):
            raise ValueError('Unknown HumanEval task index')
        prompt = self.tasks[index]['prompt']
        if name in SPLITS:
            model = AuthorModel(self.calls, 'actor', self.generator_model,
                                seed=phase_seed(self.config['seed'], index, request['attempt'], name),
                                max_output_tokens=self.config['model']['max_output_tokens'])
        artifacts, values = [], {}
        if name == 'tests':
            state = random.getstate()
            try:
                random.seed(model.seed)
                tests = self.generator.internal_tests(prompt, model, self.config['parameters']['max_internal_tests'])
            finally:
                random.setstate(state)
            artifacts.append(self.put(tests, 'tests'))
            values['tests'] = asdict(artifacts[-1])
            public = {'summary': f'Wrote {len(tests)} internal tests.',
                      'changes': [{'field': 'internal tests', 'after': '\n'.join(tests)}]}
        elif name == 'implement':
            kwargs = {}
            if 'program' in request:
                kwargs.update(prev_func_impl=self.get(request['program'], 'program'),
                    feedback=self.get(request['feedback'], 'feedback'),
                    self_reflection=self.get(request['reflection'], 'reflection') if request['reflection'] else '')
            program = self.generator.func_impl(prompt, model, 'reflexion' if kwargs else 'simple', **kwargs)
            artifacts.append(self.put(program, 'program'))
            self.programs.setdefault(index, set()).add(artifacts[-1].digest)
            values['program'] = asdict(artifacts[-1])
            public = {'summary': 'Wrote a program.', 'changes': [{'field': 'program', 'after': program}]}
        elif name == 'execute':
            result = self.executor.execute(self.get(request['program'], 'program'), self.get(request['tests'], 'tests'))
            # Keep the failure trace bounded before using it as a model input.
            feedback = result.feedback[:4000]
            artifacts.append(self.put(feedback, 'feedback'))
            values.update(passed=result.is_passing, feedback=asdict(artifacts[-1]))
            public = {'summary': 'The internal tests passed.' if result.is_passing
                      else 'Some internal tests failed.',
                      'changes': [{'field': 'internal test feedback', 'after': feedback}]}
        else:
            program = request['program']
            self.get(program, 'program')
            if program['digest'] not in self.programs.get(index, ()):
                raise ValueError('The selected program was not written for this task')
            if self.selected.get(index, program) != program:
                raise ValueError('This task already has a selected program')
            self.selected[index] = program
            public = {'summary': "Recorded the task's final program for the Host's evaluation.", 'changes': []}

        return OperationResult(f"Reflexion {name}: {request['request_id']}", tuple(artifacts), False,
            data={'request': request, 'receipt_id': uuid4().hex, 'public': public, **values})

    def evaluate(self, request):
        if not self.selected:
            raise ValueError('No program has been selected')
        rows = []
        for index, program in sorted(self.selected.items()):
            task = self.tasks[index]
            passed = self.executor.evaluate(task['entry_point'], self.get(program, 'program'), task['test'], timeout=10)
            rows.append({'task_id': task['task_id'], 'program': program['digest'], 'passed': passed})
        correct = sum(row['passed'] for row in rows)
        # Per-task verdicts stay in the evidence artifact; the receipt carries only aggregates.
        return OperationResult('Reflexion hidden tests', (self.put(rows, 'evaluation'),), False, data={
            'request': request, 'count': len(rows),
            'quality_metrics': {'success_rate': correct / len(rows), 'correct': correct, 'examples': len(rows)}})
