"""OPRO's Lab: MathLab's data and scoring, with the pinned author prompt and grader.

Proposing instructions belongs to the Controller. The Lab renders each problem
with the author's gen_prompt and asks the actor; answers are graded by the
verifier the dataset manifest selects. The catalog adds "opro_official", the
author's GSM8K grader (verifier.py), which the presets select. The read-only
exemplars operation shows the optimizer search-split problems.
"""
from dataclasses import replace
from functools import partial

from rsicomposer.api import MATH_VERIFIERS, MathLab

from ..shared.math_search import PromptSearchLab
from ..shared.options import checked_options, nonempty_text, nonnegative_number, positive_integers, seed
from ..shared.search_registry import operation
from .protocol import ADAPTER, SCORER_SYSTEM_V1, candidate_id, check_parameters, upstream
from .verifier import OPROVerifier


def validate_config(config):
    owner = 'the opro Lab config'
    checked_options(config, ('source_dir', 'manifest', 'max_model_calls', 'parameters', 'model'), ('seed',), owner)
    parameters = checked_options(config['parameters'], ('instruction_pos',), ('local_adapter',),
                                 f'{owner} `parameters`')
    model = checked_options(config['model'], ('max_output_tokens', 'scorer_temperature'), (), f'{owner} `model`')
    nonempty_text(config, ('source_dir',), 'OPRO')
    positive_integers(config, ('max_model_calls',), 'OPRO')
    positive_integers(model, ('max_output_tokens',), 'OPRO')
    nonnegative_number(model['scorer_temperature'], 'OPRO scorer_temperature')
    check_parameters(parameters)
    # The Qwen adapter pins the scorer seed; the upstream scorer sends none.
    if 'local_adapter' in parameters and 'seed' not in config:
        raise ValueError(f'The OPRO local_adapter {ADAPTER} requires seed')
    if 'seed' in config:
        seed(config['seed'], 'OPRO')
    MathLab.validate_config(OPROGSM8KLab.math_config(config))


class OPROGSM8KLab(PromptSearchLab):
    receipt_kind = 'opro'
    template_name = 'opro-gsm8k-gen_prompt/v1'

    def __init__(self, context, config):
        self.opt = upstream(config['source_dir'])
        self.verifiers = {**MATH_VERIFIERS, 'opro_official': partial(OPROVerifier, self.opt.eval_utils)}
        super().__init__(context, config)

    def _candidate_id(self, candidate):
        if (not isinstance(candidate, dict) or set(candidate) != {'instruction'}
                or not isinstance(candidate['instruction'], str) or not 0 < len(candidate['instruction']) <= 500):
            raise ValueError('Expected one nonempty OPRO instruction')
        return candidate_id(candidate['instruction'])

    def describe(self):
        exemplars = operation('exemplars', indices='array')
        return (*super().describe(), replace(exemplars, description='Search-split problems shown to the optimizer',
                                             read_only=True))

    def execute(self, call):
        if call.name == 'exemplars':
            rows = self.datasets['search']
            return self.receipt(call, {'exemplars': [{'question': rows[i].prompt, 'answer': rows[i].answer}
                                                     for i in self._indices(call.arguments, len(rows))]})
        return super().execute(call)

    def feedback(self, record):
        return f"Accuracy: {float(record['correct'])}"

    def adapted(self, config):
        return config['parameters'].get('local_adapter') == ADAPTER

    def system_text(self, config):
        return SCORER_SYSTEM_V1 if self.adapted(config) else ''

    def seed_policy(self, config):
        # The upstream scorer sends no seed; the Qwen adapter pins one.
        return config['seed'] if self.adapted(config) else None

    def make_runtime(self, math_config):
        runtime = super().make_runtime(math_config)
        # instruction_pos changes the rendered prompt, so it is part of the recorded protocol.
        return replace(runtime, template=f"{self.template_name}:{self.config['parameters']['instruction_pos']}")

    def render(self, problem, instruction, request):
        import pandas as pd

        return self.opt.eval_utils.gen_prompt(pd.DataFrame([(problem.prompt, problem.answer)]),
            instruction=instruction, idx=0, include_qa=False,
            instruction_pos=self.config['parameters']['instruction_pos'], dataset_name='gsm8k')
