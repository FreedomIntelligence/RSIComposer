"""DRSI's static solver and built-in method registration."""

VERSION = 'static-v1'
INSTRUCTION = 'Solve the math problem and check your answer.'


def evaluation(split):
    return {'split': split, 'instruction': INSTRUCTION}


def register(registry):
    from rsicomposer.api import MethodDefinition
    from .controller import StaticController
    from .lab import StaticMathLab

    registry.register_method('drsi', MethodDefinition.from_factories(
        controller=StaticController, labs={'math': StaticMathLab}, version=VERSION,
        validate_controller=StaticController.validate_config,
        validate_labs={'math': StaticMathLab.validate_config}))
