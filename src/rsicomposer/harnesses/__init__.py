"""Reusable agent harnesses, Lab runtimes and Controller memory; loop mechanics do not import these."""

from rsicomposer.loops.contracts.options import reject_unknown_options


def _python_step(context, config):
    from functools import partial
    from .python_step import sandbox_step
    from rsicomposer.runtime.orchestration.run_policy import positive
    reject_unknown_options(config, {'timeout'}, 'the python_step harness config')
    timeout = config.get('timeout', 5)
    positive(timeout, 'timeout')
    return partial(sandbox_step, timeout=timeout)


def _agent_memory(context, config):
    from .decision.agent_memory import AgentMemory
    return AgentMemory(**config)


def register_components(registry):
    """Register reusable implementations; methods own binding and cleanup."""
    from .agent import register_components as register_agent_harnesses
    register_agent_harnesses(registry)
    # python_step runs a domain agent program for a Lab: a runtime. `harness` is its older kind.
    for kind in ('runtime', 'harness'):
        registry.register_component(kind, 'python_step', _python_step, version='1')
    registry.register_component('memory', 'agent_memory', _agent_memory, version='1')
