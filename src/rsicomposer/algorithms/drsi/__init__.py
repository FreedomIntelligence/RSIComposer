"""DRSI prompt search and its fixed-solver baseline under one method name."""

VERSION = 'static-v1'  # Protocol identifier used by the original baseline report.
METHOD_VERSION = '12'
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
                          version='6', validate_config=DRSIMathLab.validate_config)


def register(registry):
    from rsicomposer.api import MethodDefinition
    from .controller import StaticController
    from .replay import ReplayController
    from .inference_lab import InferenceSearchMathLab
    from .lab import DRSIMathLab
    from .search import InferenceSearchController, PromptSearchController

    def with_registry(controller):
        # The search resolves its agent harness by name, plugins included, from this registry.
        def build(context, config):
            return controller(context, config, registry=registry)
        build.validate_config = controller.validate_config
        return build

    registry.register_controller('drsi_prompt_search', with_registry(PromptSearchController), version='9',
                                 validate_config=PromptSearchController.validate_config)
    registry.register_controller('drsi_inference_search', with_registry(InferenceSearchController), version='9',
                                 validate_config=InferenceSearchController.validate_config)
    register_reflection(registry)

    def bind(controller, lab):
        return MethodDefinition.from_factories(
            controller=controller, labs={'math': lab}, version=METHOD_VERSION,
            validate_controller=controller.validate_config, validate_labs={'math': lab.validate_config})

    static = bind(StaticController, DRSIMathLab)
    replay = bind(ReplayController, DRSIMathLab)

    def build(config):
        match config:
            case {'controller': {'mode': mode}} if mode in ('prompt_search', 'inference_search'):
                # Older bundled math configs rely on the original AIME seed and task.
                options = {'task_description': AIME_TASK_DESCRIPTION, 'initial_instruction': INSTRUCTION,
                           **config['controller']}
                method = (bind(with_registry(InferenceSearchController), InferenceSearchMathLab)
                          if mode == 'inference_search' else bind(with_registry(PromptSearchController), DRSIMathLab))
                return method.factory({**config, 'controller': options})
            case {'controller': {'mode': 'static', **options}}:
                return static.factory({**config, 'controller': options})
            case {'controller': {'mode': 'replay'}}:
                return replay.factory(config)
            case {'controller': {'mode': _}}:
                raise ValueError('DRSI mode must be static, prompt_search, inference_search or replay')
        return static.factory(config)

    registry.register_method('drsi', MethodDefinition(build, METHOD_VERSION))
