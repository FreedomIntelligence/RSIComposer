"""Agent harnesses: how a model-backed agent runs (see loops.contracts.agent_harness).

A component that runs an agent names one in its configuration,

    {"name": "dsh", "config": {...}, "trust": []}

and resolves it with resolve_agent_harness(registry, context, spec). `trust` lists the
tool trust levels beyond "none" the component accepts. Built-ins: `native` (default,
in-process) and `dsh` (DeepSeek Harness, `.[dsh]`). A plugin adds another with
registry.register_component('agent_harness', name, factory, version=...).
"""
from rsicomposer.loops.contracts.agent_harness import TOOL_TRUST
from rsicomposer.loops.contracts.options import reject_unknown_options

DEFAULT_SPEC = {'name': 'native'}


def validate_spec(spec):
    """Check an agent harness selection: {'name', optional 'config', optional 'trust'}."""
    if not isinstance(spec, dict):
        raise ValueError('An agent harness selection must be an object with a name')
    reject_unknown_options(spec, {'name', 'config', 'trust'}, 'the agent harness selection')
    if not isinstance(spec.get('name'), str) or not spec['name']:
        raise ValueError('An agent harness selection needs a name')
    if not isinstance(spec.get('config', {}), dict):
        raise ValueError('agent harness config must be an object')
    trust = spec.get('trust', [])
    if (not isinstance(trust, list) or len(set(trust)) != len(trust)
            or any(level not in TOOL_TRUST[1:] for level in trust)):
        raise ValueError(f'agent harness trust must list distinct levels from {list(TOOL_TRUST[1:])}')


def resolve_agent_harness(registry, context, spec=None):
    """Construct the selected agent harness, refusing tools its selection does not trust."""
    spec = DEFAULT_SPEC if spec is None else spec
    validate_spec(spec)
    harness = registry.resolve_component('agent_harness', spec['name'], context, spec.get('config', {}))
    level = getattr(harness, 'tool_trust', None)
    if level not in TOOL_TRUST:
        raise TypeError(f'Agent harness {spec["name"]!r} must declare tool_trust from {list(TOOL_TRUST)}')
    if level != 'none' and level not in spec.get('trust', []):
        raise PermissionError(f'Agent harness {spec["name"]!r} has {level} tools; '
                              f'list {level!r} in its trust to allow them')
    return harness


def _validator(check):
    def validate(config):
        check(config)
    return validate


def register_components(registry):
    from .dsh import DSHAgentHarness, validate_config as validate_dsh
    from .native import NativeAgentHarness, validate_config as validate_native
    registry.register_component('agent_harness', 'native', NativeAgentHarness, version='1',
                                validate_config=_validator(validate_native))
    registry.register_component('agent_harness', 'dsh', DSHAgentHarness, version='1',
                                validate_config=_validator(validate_dsh))
