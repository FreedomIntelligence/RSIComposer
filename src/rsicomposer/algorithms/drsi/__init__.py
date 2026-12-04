"""DRSI prompt search and its fixed-solver baseline under one method name."""

VERSION = 'static-v1'  # Protocol identifier used by the original baseline report.
METHOD_VERSION = '5'
AIME_TASK_DESCRIPTION = 'Solve competition mathematics problems and return the final integer in the required format.'
INSTRUCTION = 'Solve the math problem and check your answer.'


def register_reflection(registry):
    """The rewrite-rule Controllers (parent and nested trial) and the Lab that scores their solvers."""
    from .reflection_parent import ReflectionParentPolicy, validate_parent_config
    from .reflection_trial import ReflectionTrialController, build_trial
    from .lab import DRSIMathLab

    registry.register_controller('drsi_reflection_parent', ReflectionParentPolicy,
                                 version='3', validate_config=validate_parent_config)
    registry.register_controller('drsi_reflection_trial', build_trial,
                                 version='3', validate_config=ReflectionTrialController.validate_config)
    registry.register_lab('drsi_reflection_math', DRSIMathLab,
                          version='5', validate_config=DRSIMathLab.validate_config)


def register(registry):
    from rsicomposer.api import MethodDefinition
    from .controller import StaticController
    from .inference_lab import InferenceSearchMathLab
    from .lab import DRSIMathLab
    from .search import InferenceSearchController, PromptSearchController

    registry.register_controller('drsi_prompt_search', PromptSearchController, version='4',
                                 validate_config=PromptSearchController.validate_config)
    registry.register_controller('drsi_inference_search', InferenceSearchController, version='4',
                                 validate_config=InferenceSearchController.validate_config)
    register_reflection(registry)

    def bind(controller, lab):
        return MethodDefinition.from_factories(
            controller=controller, labs={'math': lab}, version=METHOD_VERSION,
            validate_controller=controller.validate_config, validate_labs={'math': lab.validate_config})

    static = bind(StaticController, DRSIMathLab)

    def build(config):
        match config:
            case {'controller': {'mode': mode}} if mode in ('prompt_search', 'inference_search'):
                # Older bundled math configs rely on the original AIME seed and task.
                options = {'task_description': AIME_TASK_DESCRIPTION, 'initial_instruction': INSTRUCTION,
                           **config['controller']}
                method = (bind(InferenceSearchController, InferenceSearchMathLab) if mode == 'inference_search'
                          else bind(PromptSearchController, DRSIMathLab))
                return method.factory({**config, 'controller': options})
            case {'controller': {'mode': 'static', **options}}:
                return static.factory({**config, 'controller': options})
            case {'controller': {'mode': _}}:
                raise ValueError('DRSI mode must be static, prompt_search or inference_search')
        return static.factory(config)

    registry.register_method('drsi', MethodDefinition(build, METHOD_VERSION))
