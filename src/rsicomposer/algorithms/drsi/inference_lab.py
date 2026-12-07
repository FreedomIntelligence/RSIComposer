"""DRSI solver search over an instruction and a bounded actor decoding policy."""
from dataclasses import dataclass, field
from hashlib import sha256
import json

from rsicomposer.api import DomainAgentSpec, LabToolError, concurrent_map

from .inference_settings import settings_schema, validate_settings
from .lab import DRSIMathLab


def _item_seed(problem):
    """The low 31 bits of the first big-endian SHA256 word of UTF-8 JSON [benchmark,id]."""
    key = json.dumps([problem.benchmark, problem.id], separators=(',', ':'), ensure_ascii=False)
    return int.from_bytes(sha256(key.encode('utf-8')).digest()[:4], 'big') & 0x7fffffff


@dataclass(frozen=True)
class _InferenceRuntime:
    max_output_tokens: int
    evaluation_concurrency: int = field(default=1, kw_only=True)
    name = 'drsi-instruction-inference'
    version = '1'
    model_access = 'lab-mediated'
    accepts = DomainAgentSpec('config', {'instruction': {'type': 'string', 'required': True},
                                        'inference_settings': {'type': 'object', 'required': True}})

    def __post_init__(self):
        if type(self.evaluation_concurrency) is not int or self.evaluation_concurrency < 1:
            raise ValueError('evaluation_concurrency must be a positive integer')

    @property
    def settings(self):
        settings = {'inference_settings': settings_schema(self.max_output_tokens), 'actor_calls_per_problem': 1,
                    'max_output_tokens_policy': 'reject above Lab or evaluated problem limit',
                    'seed_policy': 'temperature=0: omitted; temperature>0: SHA256 of compact UTF-8 JSON '
                                   '[benchmark,id] (unescaped Unicode), first 4 bytes big-endian & 0x7fffffff'}
        # Serial evaluations keep the protocol ID of existing receipts and checkpoints.
        if self.evaluation_concurrency > 1:
            settings['evaluation_concurrency'] = self.evaluation_concurrency
        return settings

    def run(self, domain_agent, problems, run):
        settings = validate_settings(domain_agent['inference_settings'], max_output_tokens=self.max_output_tokens)
        # Check the whole batch before spending the first actor call.
        if any(settings['max_output_tokens'] > problem.max_output_tokens for problem in problems):
            raise LabToolError('Solver max_output_tokens exceeds an evaluated problem limit')

        def answer(problem):
            return run.ask(problem, domain_agent['instruction'],
                           seed=_item_seed(problem) if settings['temperature'] > 0 else None, **settings)

        return concurrent_map(answer, problems, self.evaluation_concurrency)


class InferenceSearchMathLab(DRSIMathLab):
    """Measure and select the complete solver under a versioned, one-call math protocol."""

    def make_runtime(self, config):
        return _InferenceRuntime(self.max_output_tokens)

    @staticmethod
    def validate_config(config):
        DRSIMathLab.validate_config(config)
        if 'test_trials' in config:
            raise ValueError('The inference-settings protocol makes one seeded actor call per problem; '
                             'remove test_trials')

    def trials(self, request):
        # The protocol seeds each problem once, so repeated attempts would be copies, not measurements.
        if request.get('trials', 1) != 1:
            raise LabToolError('The inference-settings protocol makes one seeded actor call per problem')
        return 1

    def _canonical(self, candidate):
        try:
            self.runtime.accepts.check(candidate)
            return {'instruction': candidate['instruction'], 'inference_settings': validate_settings(
                candidate['inference_settings'], max_output_tokens=self.max_output_tokens)}
        except ValueError as error:
            raise LabToolError(f'Invalid solver candidate: {error}') from error
