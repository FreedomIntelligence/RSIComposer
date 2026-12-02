"""DRSI prompt search and its fixed-solver baseline under one method name."""

VERSION = 'static-v1'  # Protocol identifier used by the original baseline report.
METHOD_VERSION = '2'
AIME_TASK_DESCRIPTION = 'Solve competition mathematics problems and return the final integer in the required format.'
INSTRUCTION = 'Solve the math problem and check your answer.'


def evaluation(split):
    return {'split': split, 'instruction': INSTRUCTION}


def register(registry):
    from rsicomposer.api import MethodDefinition
    from .controller import StaticController
    from .lab import StaticMathLab
    from .search import PromptSearchController

    registry.register_controller('drsi_prompt_search', PromptSearchController, version='1',
                                 validate_config=PromptSearchController.validate_config)

    def bind(controller, lab):
        return MethodDefinition.from_factories(
            controller=controller, labs={'math': lab}, version=METHOD_VERSION,
            validate_controller=controller.validate_config, validate_labs={'math': lab.validate_config})

    static = bind(StaticController, StaticMathLab)

    def build(config):
        match config:
            case {'controller': {'mode': 'prompt_search'}}:
                from .search_lab import PromptSearchMathLab
                # Older bundled math configs rely on the original AIME seed and task.
                options = {'task_description': AIME_TASK_DESCRIPTION, 'initial_instruction': INSTRUCTION,
                           **config['controller']}
                return bind(PromptSearchController, PromptSearchMathLab).factory({**config, 'controller': options})
            case {'controller': {'mode': 'static', **options}}:
                return static.factory({**config, 'controller': options})
            case {'controller': {'mode': _}}:
                raise ValueError('DRSI mode must be static or prompt_search')
        return static.factory(config)

    registry.register_method('drsi', MethodDefinition(build, METHOD_VERSION))
