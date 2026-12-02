"""DRSI solver search over an instruction and a bounded actor decoding policy."""
from dataclasses import dataclass
from hashlib import sha256
import json

from rsicomposer.api import DomainAgent, DomainAgentSpec, LabToolError

from .inference_settings import settings_schema, validate_settings
from .search_lab import PromptSearchMathLab


def _item_seed(problem):
    """The low 31 bits of the first big-endian SHA256 word of UTF-8 JSON [benchmark,id]."""
    key = json.dumps([problem.benchmark, problem.id], separators=(',', ':'), ensure_ascii=False)
    return int.from_bytes(sha256(key.encode('utf-8')).digest()[:4], 'big') & 0x7fffffff


@dataclass(frozen=True)
class _InferenceRuntime:
    max_output_tokens: int
    name = 'drsi-instruction-inference'
    version = '1'
    model_access = 'lab-mediated'
    accepts = DomainAgentSpec('config', {'instruction': {'type': 'string', 'required': True},
                                        'inference_settings': {'type': 'object', 'required': True}})

    @property
    def settings(self):
        return {'inference_settings': settings_schema(self.max_output_tokens), 'actor_calls_per_problem': 1,
                'max_output_tokens_policy': 'reject above Lab or evaluated problem limit',
                'seed_policy': 'temperature=0: omitted; temperature>0: SHA256 of compact UTF-8 JSON '
                               '[benchmark,id] (unescaped Unicode), first 4 bytes big-endian & 0x7fffffff'}

    def run(self, domain_agent, problems, run):
        settings = validate_settings(domain_agent['inference_settings'], max_output_tokens=self.max_output_tokens)
        # Check the whole batch before spending the first actor call.
        if any(settings['max_output_tokens'] > problem.max_output_tokens for problem in problems):
            raise LabToolError('Solver max_output_tokens exceeds an evaluated problem limit')
        return [run.ask(problem, domain_agent['instruction'],
                        seed=_item_seed(problem) if settings['temperature'] > 0 else None, **settings)
                for problem in problems]


class InferenceSearchMathLab(PromptSearchMathLab):
    """Measure and select the complete solver under a versioned, one-call math protocol."""
    _candidate_description = 'instruction and inference settings'

    def make_runtime(self, config):
        return _InferenceRuntime(self.max_output_tokens)

    def evaluate_schema(self):
        schema = super().evaluate_schema()
        schema['properties']['inference_settings'] = settings_schema(self.max_output_tokens)
        schema['required'].append('inference_settings')
        return schema

    def candidate_identity_fields(self):
        return {'evaluate': ('instruction', 'inference_settings')}

    def evaluate(self, call_id, arguments):
        # evaluate() can also be invoked directly. Only the Lab may add proof fields.
        schema = self.evaluate_schema()
        if not isinstance(arguments, dict) or not set(schema['required']) <= arguments.keys() <= schema['properties'].keys():
            raise LabToolError('Use the documented solver evaluation arguments')
        return super().evaluate(call_id, arguments)

    def _candidate(self, arguments):
        candidate = super()._candidate(arguments)
        try:
            self.runtime.accepts.check(candidate)
            candidate['instruction'].encode('utf-8')
            candidate['inference_settings'] = validate_settings(candidate['inference_settings'],
                                                                max_output_tokens=self.max_output_tokens)
        except ValueError as error:
            raise LabToolError(f'Invalid solver candidate: {error}') from error
        return candidate

    def _candidate_evidence(self, candidate):
        return {**candidate, 'domain_agent_sha256': DomainAgent.from_data(self.runtime.accepts.kind, candidate).sha256}

    def solve(self, problems, arguments):
        return self.run_runtime(self._candidate(arguments), problems, arguments)
