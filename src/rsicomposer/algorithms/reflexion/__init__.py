"""Register Reflexion: the Controller retries and reflects; the Lab writes and tests HumanEval programs."""

from rsicomposer.api import MethodDefinition, ObservationProbe

from .controller import ReflexionController, validate_config
from .lab import HumanEvalLab, validate_config as validate_lab


def register(registry):
    registry.register_method('reflexion', MethodDefinition.from_factories(
        controller=ReflexionController, labs={'reflexion': HumanEvalLab}, version='3',
        observation_probes=(
            ObservationProbe('reflexion.action', 'decision', (('attempt', 'number'), ('operation', 'id'))),
            ObservationProbe('reflexion.test', 'quality', (('attempt', 'number'), ('passed', 'bool')), 'table'),
        ),
        validate_controller=validate_config, validate_labs={'reflexion': validate_lab}))
