"""Register the AIME rewrite-rule Controllers and their scoring Lab."""
from rsicomposer.algorithms.drsi.reflection_parent import ReflectionParentPolicy, validate_parent_config
from rsicomposer.algorithms.drsi.reflection_trial import ReflectionTrialController, build_trial
from rsicomposer.algorithms.drsi.search_lab import PromptSearchMathLab


def register(registry):
    registry.register_controller('drsi_reflection_parent', ReflectionParentPolicy,
                                 version='2', validate_config=validate_parent_config)
    registry.register_controller('drsi_reflection_trial', build_trial,
                                 version='2', validate_config=ReflectionTrialController.validate_config)
    registry.register_lab('drsi_reflection_math', PromptSearchMathLab,
                          version='2', validate_config=PromptSearchMathLab.validate_config)
