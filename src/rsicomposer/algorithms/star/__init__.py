"""Register STaR; its Lab is a MathLab subclass."""

from rsicomposer.api import MethodDefinition

from .controller import StarController, validate_config
from .lab import StarLab
from .lab import validate_config as validate_lab
from ..shared.weight_observation import weight_probes


def register(registry):
    registry.register_method('star', MethodDefinition.from_factories(
        controller=StarController, labs={'star': StarLab}, version='2',
        observation_probes=weight_probes('star'),
        validate_controller=validate_config, validate_labs={'star': validate_lab},
    ))
