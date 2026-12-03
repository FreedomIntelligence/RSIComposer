"""OPRO method registration."""

from rsicomposer.api import MethodDefinition, ObservationProbe


def register(registry):
    from .controller import OPROController, validate_config
    from .lab import OPROGSM8KLab
    from .lab import validate_config as validate_lab

    registry.register_method('opro', MethodDefinition.from_factories(
        controller=OPROController, labs={'opro': OPROGSM8KLab}, version='2',
        observation_probes=(ObservationProbe('opro.proposal', 'decision', (('round', 'number'),), 'diff', content=True),),
        validate_controller=validate_config, validate_labs={'opro': validate_lab},
    ))
