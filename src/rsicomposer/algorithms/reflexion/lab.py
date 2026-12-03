"""HumanEval operations of the actor: the pinned author prompts and isolated tests.

The Lab writes internal tests and programs with the actor model and runs them.
Reflecting on a failed attempt is the Controller's work; ``implement`` takes the
Controller's reflection as an artifact reference.
"""
from dataclasses import asdict
import random
from uuid import uuid4

from rsicomposer.api import OperationResult, OperationSpec

from ..shared.experiment import ModelCalls
from .executor import SandboxedExecutor
from .protocol import AuthorModel, author_generator, author_source, load_tasks, phase_seed, read_value, write_value


OPERATIONS = {
    'tests': '生成内部测试',
    'implement': '生成代码',
    'execute': '运行内部测试',
    'hidden': '运行隐藏测试',
}


class HumanEvalLab:
    def __init__(self, context, config):
        self.config, self.context = config, context
        self.source = author_source(config['source_dir'])
        self.tasks = load_tasks(self.source, config['data']['count'])
        self.calls = ModelCalls(context, config['max_model_calls'])
        self.generator_model = context.roles['actor']
        self.generator = author_generator(self.source)
        self.executor = self.create_executor()

    def resource_roles(self):
        from rsicomposer.api import ResourceRequest
        return {'evaluator': ResourceRequest()}

    def model_roles(self):
        return {'generator': self.generator_model}

    def create_executor(self):
        return SandboxedExecutor(self.source, self.context)

    def state(self):
        # Tasks, the author generator and the sandbox are rebuilt from config; only the budget moves.
        return {'model_calls': self.calls.count}

    def restore(self, state):
        self.calls.count = state['model_calls']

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
        request = call.arguments
        index, attempt = request['task'], request['attempt']
        if type(index) is not int or not 0 <= index < len(self.tasks):
            raise ValueError('Unknown HumanEval task index')
        task = self.tasks[index]
        name = call.name
        prompt = task['prompt']
        seed = phase_seed(self.config['seed'], index, attempt, name)
        model = AuthorModel(self.calls, 'actor', self.generator_model, seed=seed,
                            max_output_tokens=self.config['model']['max_output_tokens'])
        artifacts, values = [], {}
        public = {'summary': '操作已完成。', 'changes': []}
        if name == 'tests':
            state = random.getstate()
            try:
                random.seed(seed)
                tests = self.generator.internal_tests(prompt, model, self.config['parameters']['max_internal_tests'])
            finally:
                random.setstate(state)
            artifacts.append(self.put(tests, 'tests'))
            values['tests'] = asdict(artifacts[-1])
            public = {'summary': f'生成了 {len(tests)} 条内部测试。',
                      'changes': [{'field': '内部测试', 'after': '\n'.join(tests)}]}
        elif name == 'implement':
            kwargs = {}
            if 'program' in request:
                kwargs.update(prev_func_impl=self.get(request['program'], 'program'),
                    feedback=self.get(request['feedback'], 'feedback'),
                    self_reflection=self.get(request['reflection'], 'reflection') if request['reflection'] else '')
            program = self.generator.func_impl(prompt, model, 'reflexion' if kwargs else 'simple', **kwargs)
            artifacts.append(self.put(program, 'program'))
            values['program'] = asdict(artifacts[-1])
            public = {'summary': '代码候选已生成。',
                      'changes': [{'field': '生成的代码', 'after': program}]}
        elif name == 'execute':
            result = self.executor.execute(self.get(request['program'], 'program'), self.get(request['tests'], 'tests'))
            # Keep the failure trace bounded before using it as a model input.
            feedback = result.feedback[:4000]
            artifacts.append(self.put(feedback, 'feedback'))
            values.update(passed=result.is_passing, feedback=asdict(artifacts[-1]))
            public = {'summary': '内部测试通过。' if result.is_passing else '内部测试未全部通过。',
                      'changes': [{'field': '内部测试反馈', 'after': feedback}]}
        else:
            passed = self.executor.evaluate(task['entry_point'], self.get(request['program'], 'program'),
                                            task['test'], timeout=10)
            values.update(task_id=task['task_id'], passed=passed,
                          quality_metrics={'correct': int(passed), 'examples': 1})
            public['summary'] = '隐藏测试通过。' if passed else '隐藏测试未通过。'

        return OperationResult(f"Reflexion {name}: {request['request_id']}", tuple(artifacts), False,
            data={'request': request, 'receipt_id': uuid4().hex, 'public': public, **values})
