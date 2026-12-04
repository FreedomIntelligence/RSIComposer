"""Controller construction, version adoption, recovery and training lifecycle."""
from copy import deepcopy
from dataclasses import asdict, replace
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import get_args
from uuid import uuid4

from rsicomposer.component_context import ControllerContext, ControllerVersionScope, EndpointContext
from rsicomposer.harnesses.decision.learner import DecisionTrainingRequest
from rsicomposer.loops.contracts.artifacts import ArtifactRef
from rsicomposer.loops.contracts.coordination import LoopStepResult, OperationResult
from rsicomposer.loops.contracts.decision import OperationArgumentError, OperationCall, OperationSpec
from rsicomposer.loops.contracts.jobs import JobStatus
from rsicomposer.loops.contracts.lifecycle import ExecutionStatus
from rsicomposer.loops.contracts.metrics import InvalidMetrics, validated_metrics
from rsicomposer.loops.contracts.model_service import ModelRef, Role
from rsicomposer.loops.contracts.training import ModelActivationPending, TrainingResult
from rsicomposer.loops.decision_making.action_space.access import (
    ActionPermissions, SensitivePolicy, enforce_host_permissions,
)
from rsicomposer.loops.decision_making.action_space.capabilities import Capabilities, Capability
from rsicomposer.runtime.capabilities import optional_method
from rsicomposer.runtime.evidence.records import ExperienceRecord
from rsicomposer.runtime.models.model_session import validate_model_route
from rsicomposer.runtime.orchestration.jobs import JobBook
from rsicomposer.runtime.state.controller_versions import (
    controller_version_bytes, load_controller_version, save_controller_version,
)
from rsicomposer.runtime.storage.codec import encode, same_metadata
from rsicomposer.runtime.storage.files import json_bytes


class BuiltController:
    def __init__(self, endpoint, context):
        self.endpoint, self.context = endpoint, context

    @property
    def policy(self):
        return _policy(self.endpoint)

    def can_archive(self):
        """No capture at construction: an ordinary Policy need not have any state ports."""
        parts = (self.policy, self.endpoint.harness)
        integration = self.endpoint.integration
        if integration is not None:
            parts += (integration,)
            memory_archive = optional_method(integration, 'can_archive')
            if memory_archive is not None and not memory_archive():
                return False
        return all(optional_method(part, name) is not None
                   for part in parts for name in ('state', 'restore'))

    def capture(self):
        from rsicomposer.method_state import PolicyDecisionState
        return PolicyDecisionState(self.endpoint).capture()

    def restore(self, state):
        from rsicomposer.method_state import PolicyDecisionState
        PolicyDecisionState(self.endpoint).restore(deepcopy(state))
        current_model = getattr(self.policy, 'model', None) or self.endpoint.model_binding
        if current_model is not None:
            self.bind_model(current_model)

    def bind_model(self, model):
        self.context.validate_model(model)
        policy = self.policy
        current = getattr(policy, 'model', None)
        if isinstance(current, ModelRef) and current != model:
            update = optional_method(policy, 'update_model')
            if update is None:
                raise TypeError('Controller policy cannot bind a different decision model')
        self.context.roles = {**self.context.roles, 'decision_maker': model}
        self.endpoint.bind_model(model)

    def validate_snapshot(self):
        from rsicomposer.method_state import PolicyDecisionState
        PolicyDecisionState(self.endpoint).validate_snapshot()
        self.capture()

    def close(self):
        self.context.close()


class ControllerEndpoint:
    """A stable host port whose active Controller is replaced at checkpoints."""
    def __init__(self, host):
        self.host = host

    def __getattr__(self, name):
        return getattr(self.host.active.endpoint, name)

    def checkpoint_boundary(self):
        return self.host.advance()

    def checkpoint_boundary_guarded(self, guard):
        return self.host.advance(before_adoption=guard)

    def pending_stop_checkpoint(self):
        """Report unsettled owned work, not a swap that has yet to start."""
        return bool(self.host._retired or self.host._pending_adoption_event is not None
                    or self.host._model_work_pending())

    def stop_checkpoint_boundary(self):
        return self.host.stop_checkpoint()

    def recovery_bindings(self):
        # The host explicitly owns and captures all replaceable Controller parts.
        return (self.host, self.host.context.host_execution)


class ControllerHostState:
    state_id = 'rsicomposer-controller-host/v6'

    def __init__(self, host):
        self.host = host

    def capture(self):
        return self.host.capture()

    def restore(self, state):
        self.host.restore(state)

    def validate_snapshot(self):
        self.host.validate_snapshot()


def _version_scope(owner, version, *, initial):
    from rsicomposer.runtime.evidence.retrieval import controller_experience

    root = owner.data_dir
    if not initial and root is not None:
        # IDs are data, never filesystem paths.
        root = Path(root) / 'controller_versions' / sha256(version.version_id.encode()).hexdigest() / 'workspace'
        root.mkdir(parents=True, exist_ok=True)
    roles = dict(owner.roles)
    admit = partial(validate_model_route, owner)
    if version.model is not None:
        admit(version.model)
        roles['decision_maker'] = version.model
    return ControllerVersionScope(version.version_id, root, roles, controller_experience(owner.experience),
                                  admit, restoring=owner.restoring or not initial, resuming=owner.resuming)


def _controller_parts(endpoint):
    if endpoint is None:
        return ()
    return (endpoint, endpoint.harness, endpoint.policy, _policy(endpoint))


def _require_independent(part, protected, role):
    if any(part is old for old in protected):
        raise TypeError(f'Controller construction must return an independently owned {role}')


def _registered_to(callback, protected):
    bound = getattr(callback, '__self__', None)
    return bound is not None and any(bound is part for part in protected)


def _discard_borrowed_cleanups(owner, protected):
    # Manual Controller ports need not implement callback registration or transfer.
    relinquish = optional_method(owner, 'relinquish_cleanups')
    if relinquish is not None:
        relinquish(lambda callback: _registered_to(callback, protected))


def _claim_parts(scope, exposed_policy, harness, protected):
    """Replace factory close registrations with one owned pair (Harness closes first)."""
    policy = _policy_implementation(exposed_policy)
    policy_close, adapter_close, harness_close = (optional_method(part, 'close')
                                                  for part in (policy, exposed_policy, harness))
    _discard_borrowed_cleanups(scope, protected)
    # Register fresh parts before reporting a borrowed one: they still need a close on rejection.
    if any(policy is part or exposed_policy is part for part in protected):
        # A fresh adapter may forward its close to a borrowed implementation.
        scope.relinquish_cleanups(lambda close: close in (policy_close, adapter_close))
    else:
        scope.claim_close(policy_close, aliases=(adapter_close,))
    if harness is not None and not any(harness is part for part in protected):
        relinquish = optional_method(harness, 'relinquish_cleanups')
        if relinquish is not None:
            relinquish(lambda close: close in (policy_close, adapter_close, harness_close)
                       or _registered_to(close, protected))
        if harness is not policy:
            scope.claim_close(harness_close)
    if harness is not None:
        _require_independent(harness, protected, 'harness')
    _require_independent(exposed_policy, protected, 'policy')
    _require_independent(policy, protected, 'policy')


def validate_controller_requirements(endpoint, lab):
    """Check installed Lab compatibility independent of operation permissions."""
    from collections.abc import Mapping

    policy = _policy(endpoint)
    validate = optional_method(lab, 'validate_controller')
    operations = set()
    for owner in (policy,) if endpoint is policy else (policy, endpoint):
        requirements = optional_method(owner, 'required_lab_bindings')
        if requirements is not None:
            from rsicomposer.components import config_json
            bindings = requirements()
            if (not isinstance(bindings, dict) or any(not isinstance(alias, str) or not alias.strip()
                    or not isinstance(requirement, dict) for alias, requirement in bindings.items())):
                raise TypeError('required_lab_bindings() must map Lab aliases to JSON objects')
            config_json(bindings)
            if bindings:
                check = optional_method(lab, 'validate_bindings')
                if check is None:
                    raise ValueError('Controller requires a Lab provider that validates binding requirements')
                if check(deepcopy(bindings)) is not None:
                    raise TypeError('Lab binding validators must return None')
        if validate is not None:
            validate(owner)
        elif (required := optional_method(owner, 'required_profiles')) is not None:
            profiles = required()
            if not isinstance(profiles, Mapping):
                raise TypeError('required_profiles() must map Lab aliases to profile IDs')
            if profiles:
                raise ValueError('Controller requires a Lab provider that validates profiles')
        if validate is None and (required := optional_method(owner, 'required_feedback')) is not None:
            fields = required()
            if not isinstance(fields, Mapping):
                raise TypeError('required_feedback() must map Lab aliases to tuples of feedback field names')
            if any(fields.values()):
                raise ValueError('Controller requires a Lab provider that declares feedback fields')
        required = optional_method(owner, 'required_operations')
        if required is not None:
            names = required()
            if (not isinstance(names, tuple) or any(not isinstance(name, str) or not name.strip() for name in names)
                    or len(set(names)) != len(names)):
                raise TypeError('required_operations must return distinct operation names')
            operations.update(names)
    if operations:
        available = {spec.name for spec in lab.describe()} if lab is not None else set()
        if missing := operations - available:
            raise ValueError('Controller requires missing Lab operations: ' + ', '.join(sorted(missing)))


def validate_host_endpoint(endpoint, context):
    """Bind a completed endpoint to this run's execution, Lab and admission policy."""
    if getattr(endpoint, 'host_execution', None) is not context.host_execution:
        raise ValueError('Controller endpoint belongs to another run execution')
    if endpoint.operation_router.lab is not context.lab_execution:
        raise ValueError('Controller endpoint must retain the assembled Lab routing')
    validate_controller_requirements(endpoint, context.lab_execution)
    endpoint.action_space = enforce_host_permissions(endpoint.action_space, context.action_permissions)


def build_controller(owner, definition, options, version, *, initial=False, memory=None):
    """Rebuild a catalog-selected policy, harness and Memory with local ownership."""
    from rsicomposer.assembly import build_default_decision
    from rsicomposer.harnesses.defaults import build_harness_decision
    host = getattr(owner, 'controller_host', None)
    protected = tuple(part for part in (owner, owner.host_execution, owner.lab_execution, *owner.owned_resources(),
                                        *_controller_parts(getattr(owner.host_execution, 'endpoint', None)))
                      if part is not None)
    if host is not None:
        protected += (host.active.context,)
        if isinstance(host.active.context, ControllerVersionScope):
            protected += host.active.context.owned_resources()
    local = _version_scope(owner, version, initial=initial)
    try:
        scoped = (EndpointContext if definition.endpoint else ControllerContext)(owner, local)
        if definition.endpoint:
            endpoint = definition.policy(scoped, owner.lab_execution, deepcopy(options))
            if getattr(endpoint, 'host_execution', None) is not owner.host_execution:
                if getattr(endpoint, 'policy', None) is not None and getattr(endpoint, 'harness', None) is not None:
                    _discard_borrowed_cleanups(local, _controller_parts(endpoint))
                raise ValueError('Controller endpoint belongs to another run execution')
            _require_independent(endpoint, protected, 'endpoint')
            _claim_parts(local, endpoint.policy, endpoint.harness, protected)
        else:
            policy = definition.policy(scoped, deepcopy(options))
            _claim_parts(local, policy, None, protected)
            if not callable(policy) and optional_method(policy, 'decide') is None:
                raise TypeError('Controller factory must return a policy or explicit endpoint')
            custom = definition.harness(scoped, deepcopy(options)) if definition.harness is not None else None
            if custom is not None:
                _claim_parts(local, policy, custom, protected)
                endpoint = build_harness_decision(scoped, owner.lab_execution, policy=policy, harness=custom)
            else:
                endpoint = build_default_decision(scoped, owner.lab_execution, policy=policy)
                _claim_parts(local, policy, endpoint.harness, protected)
        required_policy = _policy(endpoint)
        endpoint.controller_version = local.version_id
        endpoint.model_scope = scoped.models.scope
        if endpoint.operation_router.lab is not owner.lab_execution:
            raise ValueError('Controller endpoint must retain the assembled Lab routing')
        local.controller_report = optional_method(required_policy, 'report')
        if memory is None and definition.memory is not None:
            memory = definition.memory(deepcopy(options))
        if (memory is None and initial and local.restoring and local.data_dir is not None
                and (local.data_dir / 'research_assembly.json').exists()):
            raise ValueError('Supply the original Controller Memory when restoring this workspace')
        if memory is not None:
            memory.install(endpoint, owner=local,
                path=local.data_dir / 'feedback_learning.json' if local.data_dir is not None else None)
        if not initial:
            # Assembly validates the initial port; Memory can extend the final action space.
            validate_host_endpoint(endpoint, owner)
        _discard_borrowed_cleanups(local, protected)
        return BuiltController(endpoint, local)
    except BaseException as error:
        _discard_borrowed_cleanups(local, protected)
        try:
            local.close()
        except BaseException as cleanup:
            if local.cleanup_pending:
                if host is not None:
                    host._retired.append(local)
                else:
                    owner.add_owned_cleanup(local.close)
            error.add_note('Controller build cleanup failed: ' + str(cleanup))
        raise


def initial_controller_version(selection, model):
    from rsicomposer.loops.contracts.controller_version import ControllerVersion
    # Config/model determine the initial version without a random restore ID.
    identity = sha256(json_bytes({'selection': selection, 'model': encode(model)})).hexdigest()
    return ControllerVersion('initial-' + identity, deepcopy(selection), model=model)


def _policy(endpoint):
    return _policy_implementation(endpoint.policy)


def _policy_implementation(policy):
    from rsicomposer.harnesses.decision.public_policy import ResearchPolicyAdapter
    return policy.implementation if isinstance(policy, ResearchPolicyAdapter) else policy


def _version_ref(value):
    if isinstance(value, dict):
        try:
            value = ArtifactRef(**value)
        except (TypeError, ValueError) as exc:
            raise OperationArgumentError('version must be a ControllerVersion ArtifactRef') from exc
    if not isinstance(value, ArtifactRef) or value.kind != 'controller-version':
        raise OperationArgumentError('version must be a ControllerVersion ArtifactRef')
    value.__post_init__()
    return value


def _check_controller_training(result, model):
    if not isinstance(result, TrainingResult) or result.model != model:
        raise ValueError('Training result must match the requested Controller model')
    result.require_target('decision_maker')


_ADMISSION_ROLES = get_args(Role)


def _admission_call(arguments):
    if (not isinstance(arguments, dict) or set(arguments) != {'lab', 'model', 'role'}
            or any(not isinstance(arguments[name], str) or not arguments[name].strip() for name in ('lab', 'model'))
            or arguments['role'] not in _ADMISSION_ROLES):
        raise OperationArgumentError("host.admit_model requires exactly lab (a mounted Lab alias), model (that Lab's "
                                     'ID for a model it trained) and role (' + ' or '.join(_ADMISSION_ROLES) + ')')
    return OperationCall('host.admit_model', dict(arguments))


def _retirement_call(arguments):
    if (not isinstance(arguments, dict) or set(arguments) != {'lab', 'model'}
            or any(not isinstance(arguments[name], str) or not arguments[name].strip() for name in ('lab', 'model'))):
        raise OperationArgumentError("host.retire_model requires exactly lab (a mounted Lab alias) and model (that "
                                     "Lab's ID for a model admitted with host.admit_model)")
    return OperationCall('host.retire_model', dict(arguments))


def _admission_key(lab, model_id):
    return f'admitted-model:{lab}:{model_id}'


# Admitted model records: queued, activation in flight, granted, retirement queued, release in flight.
_MODEL_STATUSES = ('pending', 'activating', 'admitted', 'retiring', 'releasing')


def controller_capabilities(handler, admit=None, retire=None):
    """Construct the host catalog before its initial Controller is built."""
    def validate(arguments):
        if not isinstance(arguments, dict) or set(arguments) != {'version'}:
            raise OperationArgumentError('host.adopt_controller requires exactly version')
        return OperationCall('host.adopt_controller', {'version': asdict(_version_ref(arguments['version']))})
    spec = OperationSpec('host.adopt_controller',
        'Request adoption of a registered ControllerVersion at the next host checkpoint boundary.',
        {'type': 'object', 'properties': {'version': {'type': 'object'}},
         'required': ['version'], 'additionalProperties': False})
    capabilities = (Capability.from_spec(spec, validate, handler),)
    if admit is not None:
        spec = OperationSpec('host.admit_model',
            'Request admission of a model that a mounted Lab trained, so the Controller can call it through the '
            'host model service. The host activates and authorizes it at the next checkpoint boundary.',
            {'type': 'object', 'properties': {'lab': {'type': 'string'}, 'model': {'type': 'string'},
                                              'role': {'enum': list(_ADMISSION_ROLES)}},
             'required': ['lab', 'model', 'role'], 'additionalProperties': False})
        capabilities += (Capability.from_spec(spec, _admission_call, admit),)
    if retire is not None:
        spec = OperationSpec('host.retire_model',
            'Request retirement of a model admitted with host.admit_model. The host withdraws its authorization '
            'and lets the serving backend release it at the next checkpoint boundary.',
            {'type': 'object', 'properties': {'lab': {'type': 'string'}, 'model': {'type': 'string'}},
             'required': ['lab', 'model'], 'additionalProperties': False})
        capabilities += (Capability.from_spec(spec, _retirement_call, retire),)
    return Capabilities(capabilities)


class ControllerHost:
    """Own complete Controller instances while a stable endpoint delegates to active.

    build_controller(version) constructs a trusted BuiltController exposing
    endpoint, context, capture/restore, validate_snapshot and close. Factories and
    runnable code are selected by the enclosing assembly's explicit catalog.
    """
    def __init__(self, context, initial_instance, initial_version, build_controller, *, activator=None, learner=None):
        self.context, self.active = context, initial_instance
        self.current_version = deepcopy(initial_version)
        self.build_controller, self.activator = build_controller, activator
        self.pending = None
        self.archives = []
        self._retired = []
        self._adopted = {}
        self._version_deliveries = {}
        self._pending_adoption_event = None
        self.prepared_models = {}
        # Lab-trained models admitted without a Controller swap: (lab, model_id) -> result, roles, status
        # (one of _MODEL_STATUSES). A retired model leaves the inventory.
        self.admitted_models = {}
        if learner is None and context.with_learning:
            from rsicomposer.harnesses.decision.learner.backends.mock import MockDecisionLearner
            learner = MockDecisionLearner(context.artifacts)
        self.learning = ControllerLearning(self, learner)
        self.capabilities = self._prepare_capabilities(self.active)
        self._label(self.active)

    def _prepare_capabilities(self, instance):
        # An explicit ControllerPort owns its own capture/restore contract. Only
        # the built-in adapter depends on the Policy and Harness state ports.
        if isinstance(instance, BuiltController) and not instance.can_archive():
            denied = ActionPermissions(check=SensitivePolicy('controller-archive', '1', (
                {'name': 'host.adopt_controller'},)))
            endpoint = instance.endpoint
            endpoint.action_space = enforce_host_permissions(endpoint.action_space, denied)
            return Capabilities()
        return controller_capabilities(self.request)

    @property
    def version_id(self):
        return self.current_version.version_id

    def bind_context_callbacks(self):
        """Route run-level callbacks to the newly installed Controller owner."""
        source = self.active.context
        if source is self.context:
            # A manual initial port may already have installed both callbacks on
            # the assembly itself. Never replace them with proxies to themselves.
            if source.controller_report is None:
                source.controller_report = lambda: {}
            return
        self.context.controller_report = lambda: (source.controller_report()
            if source.controller_report is not None else {})
        self.context._memory_observer = lambda event: (source._memory_observer(event)
            if source._memory_observer is not None else None)

    def _used_version_id(self, version_id):
        # The initial Controller has no adopted artifact, even after retirement.
        return (version_id == self.version_id or version_id in self._adopted
                or any(entry['version'].version_id == version_id for entry in self.archives))

    def _label(self, instance, *, delivery=None):
        self.context.host_execution.activate(instance.endpoint, self.version_id, delivery=delivery)

    def _validate_execution(self, endpoint):
        active = self.active.endpoint
        if endpoint.host_execution is not active.host_execution:
            raise ValueError('Controller replacement must retain the run execution owner')
        if endpoint.operation_router.lab is not active.operation_router.lab:
            raise ValueError('Controller replacement must retain the run Lab routing')

    def _validate_replacement(self, candidate):
        self._validate_execution(candidate.endpoint)
        protected = _controller_parts(self.active.endpoint)
        _require_independent(candidate.context, (self.active.context, self.context), 'context')
        for part, role in zip(_controller_parts(candidate.endpoint), ('endpoint', 'harness', 'policy', 'policy')):
            _require_independent(part, protected, role)
        integration = getattr(candidate.endpoint, 'integration', None)
        previous = getattr(self.active.endpoint, 'integration', None)
        if (integration is not None and previous is not None
                and integration.memory is not None and integration.memory is previous.memory):
            raise TypeError('Controller construction must create an independently owned Memory')

    def _close_rejected(self, candidate, error):
        if candidate.context is self.active.context or candidate.context is self.context:
            return
        protected = (*_controller_parts(self.active.endpoint), self.active.context, self.context)
        _discard_borrowed_cleanups(candidate.context, protected)
        try:
            candidate.close()
        except BaseException as cleanup:
            self._retired.append(candidate)
            error.add_note('Rejected Controller cleanup failed: ' + str(cleanup))

    def _delivery(self):
        state = self.context.host_execution.state
        return {'feedback': state.decision_feedback_cursor, 'progress': state.progress_cursor}

    def _validate(self, arguments):
        if not isinstance(arguments, dict) or set(arguments) != {'version'}:
            raise OperationArgumentError('host.adopt_controller requires exactly version')
        ref = _version_ref(arguments['version'])
        return OperationCall('host.adopt_controller', {'version': asdict(ref)})

    def request(self, arguments):
        return self.request_version(_version_ref(self._validate(arguments).arguments['version']))

    def request_version(self, ref, *, training_result=None):
        if not self.capabilities.bindings:
            raise ValueError('Controller adoption requires an archivable active Controller')
        ref = _version_ref(ref)
        version = load_controller_version(self.context.artifacts, ref)
        registered_training = self.learning.training_result(ref)
        if training_result is None:
            training_result = registered_training
        elif registered_training is not None and not same_metadata(registered_training, training_result):
            raise ValueError('Controller training result differs from its registered candidate')
        if training_result is not None:
            _check_controller_training(training_result, version.model)
        if version.version_id == self.version_id:
            if controller_version_bytes(version) != controller_version_bytes(self.current_version):
                raise ValueError('Controller version ID is already bound to different content')
            return OperationResult('Controller version already active', (ref,), False,
                                   data={'controller_version': self.version_id, 'status': 'active'})
        if self.pending is not None:
            if self.pending['version'].version_id != version.version_id:
                raise RuntimeError('A Controller adoption is already pending')
            if controller_version_bytes(version) != controller_version_bytes(self.pending['version']):
                raise ValueError('Controller version ID is already bound to different content')
            if training_result is not None and not same_metadata(training_result, self.pending['training_result']):
                raise ValueError('Controller training result differs from its pending adoption')
            ref, training_result = self.pending['ref'], self.pending['training_result']
        else:
            if self._used_version_id(version.version_id):
                raise ValueError('Controller version IDs cannot be reused')
            calls = tuple(row['operation'] for row in self.active.endpoint.in_flight_operations()
                          if row['operation'].name != 'host.adopt_controller')
            planner = optional_method(_policy(self.active.endpoint), 'plan_swap')
            proposed = planner(deepcopy(calls)) if planner is not None else {}
            from collections.abc import Mapping
            if (not isinstance(proposed, Mapping) or set(proposed) - {call.call_id for call in calls}
                    or any(mode not in ('drain', 'cancel', 'handover') for mode in proposed.values())):
                raise ValueError('SwapPlanner must map pending call IDs to drain, cancel or handover')
            self.pending = {'ref': deepcopy(ref), 'version': deepcopy(version),
                'plan': {call.call_id: proposed.get(call.call_id, 'drain') for call in calls},
                'training_result': deepcopy(training_result), 'adoption_id': str(uuid4()),
                'delivery': deepcopy(self._version_deliveries.get(version.version_id, self._delivery()))}
        return OperationResult('Controller adoption queued for checkpoint boundary', (ref,),
            bool(training_result and training_result.simulated),
            data={'controller_version': version.version_id, 'status': 'pending'})

    def request_admission(self, arguments):
        """Queue a Lab-trained model; the next checkpoint boundary activates and authorizes it."""
        from rsicomposer.runtime.models.model_session import prepared_model_target
        lab, model_id, role = (_admission_call(arguments).arguments[name] for name in ('lab', 'model', 'role'))
        export = optional_method(self.context.lab_execution, 'export_model')
        entry = self.admitted_models.get((lab, model_id))
        try:
            if export is None:
                raise ValueError('this run has no grouped Lab provider that can export models; '
                                 'mount the training Lab through the Registry or a MethodDefinition')
            result = export(lab, model_id)
            result.require_target(role, exclusive=False)
            if entry is not None and not same_metadata(entry['result'], result):
                raise ValueError('the Lab now reports a different training result for this model ID; '
                                 'use a new model ID for a new model')
            if entry is not None and entry['status'] in ('retiring', 'releasing'):
                raise ValueError('its retirement has not taken effect yet; request admission again after the '
                                 'next checkpoint boundary')
            # Reject a missing backend, an unreachable route or a model outside delegated pins before queueing.
            if result.model.backend_id not in self.context.backends:
                raise ValueError(f'its backend {result.model.backend_id!r} is not a host model backend; the Lab '
                                 'must export a ModelRef that one of the run\'s backends can serve')
            target = prepared_model_target(self.context, result.model, result, prepared=False)
            if not result.simulated and self._model_activator(target, result.model) is None:
                raise ValueError('it is a real training result and this assembly has no model activator for it: '
                                 f'backend {result.model.backend_id!r} does not implement activate(result, *, '
                                 'idempotency_key) and no ModuleAssembly.controller_activator was supplied')
        except (ValueError, PermissionError) as error:
            # Includes LabToolError. The Controller can correct the request; nothing was queued or granted.
            return OperationResult('Model admission rejected', (), False, ExecutionStatus.FAILED,
                                   f'Cannot admit model {model_id!r} of Lab {lab!r} as {role}: {error}')
        if entry is None:
            entry = self.admitted_models[lab, model_id] = {'result': deepcopy(result), 'roles': (role,),
                                                           'status': 'pending'}
        elif role not in entry['roles']:
            entry['roles'] += (role,)
        admitted = entry['status'] == 'admitted'
        return OperationResult('Model admitted' if admitted else 'Model admission queued for checkpoint boundary',
            (), result.simulated, data={'model': asdict(result.model), 'role': role, 'simulated': result.simulated,
                                        'status': 'admitted' if admitted else 'pending'})

    def request_retirement(self, arguments):
        """Withdraw an admission: cancel a queued one now, or retire a granted one at the next checkpoint boundary."""
        lab, model_id = (_retirement_call(arguments).arguments[name] for name in ('lab', 'model'))
        entry = self.admitted_models.get((lab, model_id))
        if entry is None:
            admitted = sorted(model for owner, model in self.admitted_models if owner == lab)
            return OperationResult('Model retirement rejected', (), False, ExecutionStatus.FAILED,
                f'Cannot retire model {model_id!r} of Lab {lab!r}: it is not admitted (never admitted, or its '
                f'retirement already took effect); admitted models of Lab {lab!r}: ' + (', '.join(admitted) or 'none'))
        result = entry['result']
        if entry['status'] == 'pending':
            # Nothing was activated or granted: the queued request simply ends.
            del self.admitted_models[lab, model_id]
            status = 'retired'
        else:
            if entry['status'] in ('activating', 'admitted'):
                entry['status'] = 'retiring'
            status = 'pending'
        return OperationResult('Model retired' if status == 'retired' else
                               'Model retirement queued for checkpoint boundary', (), result.simulated,
            data={'model': asdict(result.model), 'roles': list(entry['roles']), 'simulated': result.simulated,
                  'status': status})

    def _settle_models(self, guard):
        """Activate one queued admission or retire one model; a deployment or release in flight holds the boundary."""
        for (lab, model_id), entry in self.admitted_models.items():
            if entry['status'] == 'admitted':
                continue
            if guard is not None:
                guard()
            key = _admission_key(lab, model_id)
            if entry['status'] in ('retiring', 'releasing'):
                try:
                    self._retire_model(entry['result'], key)
                except ModelActivationPending:
                    entry['status'] = 'releasing'
                    return LoopStepResult('waiting', reason='Model retirement release pending', decision_steps=0)
                del self.admitted_models[lab, model_id]
                self.context.record('model_retired', {'lab': lab, 'model_id': model_id,
                    'model': asdict(entry['result'].model), 'roles': list(entry['roles']),
                    'simulated': entry['result'].simulated})
                return LoopStepResult('progressed', reason=f'Model retired: {lab}:{model_id}', decision_steps=0)
            try:
                model = self._activate_model(entry['result'], key)
            except ModelActivationPending:
                entry['status'] = 'activating'
                return LoopStepResult('waiting', reason='Model admission activation pending', decision_steps=0)
            self.context.record('model_admitted', {'lab': lab, 'model_id': model_id, 'model': asdict(model),
                'roles': list(entry['roles']), 'simulated': entry['result'].simulated})
            entry['status'] = 'admitted'
            return LoopStepResult('progressed', reason=f'Model admitted: {lab}:{model_id}', decision_steps=0)
        return None

    def _model_work_pending(self):
        swap = self.pending is not None and self.pending.get('activation_pending', False)
        return swap or any(entry['status'] in ('activating', 'releasing') for entry in self.admitted_models.values())

    def stop_checkpoint(self):
        """Finish committed adoption bookkeeping without starting a pending swap."""
        self._close_retired()
        self._publish_adoption()

    def advance(self, *, before_adoption=None):
        """Admit or retire one model, drain one receipt or atomically adopt; never sample either policy here."""
        self.stop_checkpoint()
        settled = self._settle_models(before_adoption)
        if settled is not None:
            return settled
        if self.pending is None:
            return None
        old = self.active
        endpoint = old.endpoint
        if endpoint.pending_records():
            flushed = endpoint.flush_pending_records()
            if isinstance(flushed, LoopStepResult):
                return flushed
            return LoopStepResult('progressed', reason='Controller swap records flushed', decision_steps=0)
        if endpoint.pending_research_job() is not None:
            endpoint.drain_research()
            return LoopStepResult('waiting' if endpoint.pending_research_job() is not None else 'progressed',
                job=endpoint.pending_research_job(), reason='Draining Controller research before replacement', decision_steps=0)
        tasks = endpoint.in_flight_operations()
        # Requests admitted with the adopt call but absent from the planner's
        # snapshot still drain; a planner cannot silently abandon future work.
        plan = {row['operation'].call_id: self.pending['plan'].get(row['operation'].call_id, 'drain') for row in tasks}
        lab = endpoint.operation_router.lab
        names = {spec.name for spec in lab.describe()} if lab is not None else set()
        blocking = {call.call_id: ('drain' if mode == 'handover' else mode)
                    for call in (row['operation'] for row in tasks)
                    if (mode := plan[call.call_id]) != 'handover' or call.name not in names}
        if before_adoption is not None:
            before_adoption()
        if blocking:
            if before_adoption is None:
                return endpoint.drain_operation_plan(blocking)
            return endpoint.drain_operation_plan(blocking, before_launch=before_adoption)
        version = self.pending['version']
        training = self.pending['training_result']
        if training is not None:
            _check_controller_training(training, version.model)
            activation_key = 'controller-version:' + version.version_id
            try:
                ready = self._activate_model(training, activation_key)
            except ModelActivationPending:
                self.pending['activation_pending'] = True
                return LoopStepResult('waiting', reason='Controller model activation pending', decision_steps=0)
            self.pending.pop('activation_pending', None)
            self.prepared_models[ready] = {'result': deepcopy(training), 'activation_key': activation_key}
            if before_adoption is not None:
                before_adoption()
        execution = self.context.host_execution
        event = {'adoption_id': self.pending['adoption_id'], 'controller_version': version.version_id}
        candidate = None
        rejection = 'candidate construction failed'
        invalid = (TypeError, ValueError)
        try:
            candidate = self.build_controller(deepcopy(version))
            self._validate_replacement(candidate)
            rejection = 'candidate state could not be restored'
            invalid = (TypeError, ValueError, KeyError, RuntimeError)
            if version.policy_state is not None:
                restore = optional_method(_policy(candidate.endpoint), 'restore')
                if restore is None or restore(deepcopy(version.policy_state)) is not None:
                    raise TypeError('Candidate Controller must restore its policy state explicitly')
            self._restore_memory(candidate, version.memory_state)
            # Binding, the outgoing archive and the guard are not candidate-state failures.
            rejection = None
            if version.model is not None:
                candidate.bind_model(version.model)
                if candidate.endpoint.current_model() != version.model:
                    raise ValueError('Candidate Controller did not bind its prepared model')
            actual_model = getattr(_policy(candidate.endpoint), 'model', None) or candidate.endpoint.model_binding
            if actual_model is not None:
                candidate.bind_model(actual_model)
            archive = {'version': deepcopy(self.current_version), 'state': deepcopy(old.capture())}
            if self.context.durable:
                json_bytes(encode(archive))
            adopted_version = deepcopy(version)
            adopted_ref = deepcopy(self.pending['ref'])
            capabilities = self._prepare_capabilities(candidate)
            activation = execution.prepare_activation(candidate.endpoint, version.version_id,
                                                       delivery=self.pending['delivery'])
            # Restoration, model binding and the staged Harness can all change
            # requirements. Check the instance that would actually be published.
            rejection = 'restored Controller is incompatible with its Labs'
            invalid = (TypeError, ValueError)
            validate_controller_requirements(candidate.endpoint, self.context.lab_execution)
            if self.context.durable:
                # Validate what will be frozen *after* bind_execution, just as
                # the next durable checkpoint will see it. Portable vetoes don't apply.
                rejection = 'state cannot be checkpointed'
                invalid = (TypeError, ValueError, RuntimeError, RecursionError, OverflowError)
                json_bytes(encode(deepcopy(candidate.capture())))
            rejection = None  # A stop/guard interruption must leave the request pending.
            if before_adoption is not None:
                before_adoption()
        except BaseException as error:
            if candidate is not None:
                self._close_rejected(candidate, error)
            # Validation exceptions can be domain-specific subclasses (including
            # JSONDecodeError). Specialized RuntimeErrors, however, include Host
            # control, worker loss and RecoveryRequired; do not commit a rejection.
            candidate_error = (type(error) in invalid if isinstance(error, RuntimeError)
                               else isinstance(error, invalid))
            if not self.context.durable or rejection is None or not candidate_error:
                raise
            # The old Controller is still live. Reject this intent normally, so
            # DurableRecovery commits the outcome instead of wedging the run.
            self.pending = None
            self.context.record('controller_adoption_rejected', {**event, 'reason': rejection,
                                                                 'error_type': type(error).__name__})
            return LoopStepResult('progressed', reason='Controller adoption rejected: ' + rejection, decision_steps=0)
        # The activation and Host identity change together, with no user callbacks.
        execution.commit_activation(activation)
        self.capabilities = capabilities
        self.archives.append(archive)
        self._retired.append(old)
        self.current_version, self.active = adopted_version, candidate
        self.bind_context_callbacks()
        self._adopted[version.version_id] = adopted_ref
        self._pending_adoption_event = event
        self.pending = None
        self._publish_adoption()
        # Old cleanup can fail, but adoption is already represented in state;
        # retain failed instances for an explicit retry without reverting it.
        self._close_retired()
        return LoopStepResult('progressed', reason='Controller adopted: ' + self.version_id, decision_steps=0)

    def _publish_adoption(self):
        payload = self._pending_adoption_event
        if payload is None:
            return
        for record in self.context.experience.retrieve(kinds=('controller_event',)):
            event = record.details.get('event')
            if (isinstance(event, dict) and event.get('kind') == 'controller_adopted'
                    and isinstance(event.get('output'), dict)
                    and event['output'].get('adoption_id') == payload['adoption_id']):
                if event['output'] != payload:
                    raise ValueError('Controller adoption ID is bound to another event')
                break
        else:
            self.context.record('controller_adopted', deepcopy(payload))
        self._pending_adoption_event = None

    def _restore_memory(self, instance, state):
        if state is None:
            return
        integration = getattr(instance.endpoint, 'integration', None)
        if integration is None:
            raise TypeError('Candidate Controller requires an explicit Memory integration')
        history = self._approved_memory_history(state) if (isinstance(state, dict)
            and state.get('format') == 'rsicomposer-agent-memory-version/v1') else ()
        if integration.seed_version(deepcopy(state), history=history) is not None:
            raise TypeError('Candidate Memory seed_version must return None')

    def approve_memory_history(self, version):
        """Approve parent evidence before an isolated child receives a version."""
        state = version.memory_state
        if not isinstance(state, dict) or state.get('format') != 'rsicomposer-agent-memory-version/v1':
            return ()
        return self._approved_memory_history(state)

    def _approved_memory_history(self, state):
        from rsicomposer.harnesses.memory import HistoryEntry
        if (not isinstance(state, dict) or set(state) != {'format', 'memory', 'history'}
                or state['format'] != 'rsicomposer-agent-memory-version/v1'
                or not isinstance(state['history'], (tuple, list))
                or any(not isinstance(row, HistoryEntry) for row in state['history'])
                or len({row.record_id for row in state['history']}) != len(state['history'])):
            raise ValueError('Invalid AgentMemory Controller version evidence envelope')
        trusted = {}
        for row in getattr(self.context, '_inherited_controller_history', ()):
            if not isinstance(row, HistoryEntry):
                raise ValueError('Invalid host-approved inherited Controller history')
            trusted[row.record_id] = row
        # The run owns canonical observations across all Controller versions.
        # Candidates cannot make receipt-shaped JSON into trusted evidence.
        for row in self.context.host_execution.memory.history():
            trusted[row.record_id] = row
        if any(not same_metadata(trusted.get(row.record_id), row) for row in state['history']):
            raise ValueError('Controller Memory version cites missing or altered host evidence')
        return deepcopy(tuple(state['history']))

    def version(self, *, version_id=None, model=None):
        """Capture a candidate of the current configuration, including policy and Memory."""
        if version_id is not None and self._used_version_id(version_id):
            raise ValueError('Controller version IDs cannot be reused')
        policy = _policy(self.active.endpoint)
        capture = optional_method(policy, 'state')
        integration = getattr(self.active.endpoint, 'integration', None)
        if capture is None:
            raise TypeError('Controller versions require explicit policy state')
        version = replace(self.current_version, version_id=version_id or str(uuid4()),
            model=model if model is not None else self.current_version.model,
            policy_state=deepcopy(capture()),
            memory_state=deepcopy(integration.export_version()) if integration is not None else None)
        delivery = self._delivery()
        prior = self._version_deliveries.get(version.version_id)
        if prior is not None and prior != delivery:
            raise ValueError('A captured Controller version cannot move its delivery boundary')
        self._version_deliveries[version.version_id] = delivery
        return version

    def capture(self):
        return {'schema': 7, 'current_version': deepcopy(self.current_version), 'pending': deepcopy(self.pending),
                'archives': deepcopy(self.archives), 'adopted': deepcopy(self._adopted),
                'active': deepcopy(self.active.capture()), 'learning': self.learning.capture(),
                'prepared_models': deepcopy(self.prepared_models),
                'admitted_models': deepcopy(self.admitted_models),
                'version_deliveries': deepcopy(self._version_deliveries),
                'pending_adoption_event': deepcopy(self._pending_adoption_event)}

    def _model_activator(self, target, model):
        """An explicit assembly activator wins; otherwise the backend that will serve the model activates it."""
        from rsicomposer.runtime.models.activation import serving_activator
        return self.activator if self.activator is not None else serving_activator(target, model)

    def _activate_model(self, training, activation_key):
        """Check the route, confirm readiness, then authorize this exact ref, preserving serving aliases.

        Shared by Controller swaps and model admissions; each caller applies its
        own role rule first. ModelActivationPending propagates: retry the same key.
        """
        from rsicomposer.runtime.models.activation import prepare_model_activation
        from rsicomposer.runtime.models.model_session import prepared_model_target
        target = prepared_model_target(self.context, training.model, training, prepared=False)
        ready = prepare_model_activation(training, self._model_activator(target, training.model),
                                         idempotency_key=activation_key)
        target = prepared_model_target(self.context, ready, training, prepared=True)
        authorize = optional_method(target, 'authorize_prepared_model')
        if authorize is not None:
            authorize(ready)
        return ready

    def _retire_model(self, training, activation_key):
        """Withdraw the grant, then let the activator release the model; ModelActivationPending propagates.

        A ref that a Controller swap or another admitted record still uses keeps its grant and stays served.
        """
        from rsicomposer.runtime.models.model_session import model_route_owner
        model = training.model
        if model in self.prepared_models or any(entry['result'].model == model and entry['status'] == 'admitted'
                                                for entry in self.admitted_models.values()):
            return
        target = model_route_owner(self.context, model)
        revoke = optional_method(target, 'revoke_prepared_model')
        if revoke is not None:
            revoke(model)
        activator = self._model_activator(target, model)
        deactivate = optional_method(activator, 'deactivate') if activator is not None else None
        if deactivate is not None and deactivate(deepcopy(training), idempotency_key=activation_key) is not None:
            raise TypeError('deactivate must return None')

    def restore(self, state):
        if (not isinstance(state, dict) or set(state) != {'schema', 'current_version', 'pending', 'archives',
                'adopted', 'active', 'learning', 'prepared_models', 'admitted_models', 'version_deliveries',
                'pending_adoption_event'}
                or type(state['schema']) is not int or state['schema'] != 7):
            raise ValueError('Invalid Controller host state')
        from rsicomposer.loops.contracts.controller_version import ControllerVersion
        from rsicomposer.loops.contracts.training import TrainingResult
        version = state['current_version']
        if not isinstance(version, ControllerVersion):
            raise ValueError('Invalid active Controller version')
        pending = state['pending']
        if pending is not None:
            pending_fields = {'ref', 'version', 'plan', 'training_result', 'adoption_id', 'delivery'}
            if (not isinstance(pending, dict) or set(pending) not in (pending_fields, pending_fields | {'activation_pending'})
                    or ('activation_pending' in pending and (pending['activation_pending'] is not True
                        or pending['training_result'] is None))
                    or not isinstance(pending['version'], ControllerVersion)
                    or not isinstance(pending['adoption_id'], str) or not pending['adoption_id']
                    or not isinstance(pending['plan'], dict)
                    or any(not isinstance(key, str) or not key or value not in ('drain', 'cancel', 'handover')
                           for key, value in pending['plan'].items())
                    or pending['training_result'] is not None and not isinstance(pending['training_result'], TrainingResult)):
                raise ValueError('Invalid pending Controller adoption')
            artifact_version = load_controller_version(self.context.artifacts, _version_ref(pending['ref']))
            if controller_version_bytes(artifact_version) != controller_version_bytes(pending['version']):
                raise ValueError('Pending Controller version differs from its artifact')
            if pending['training_result'] is not None:
                _check_controller_training(pending['training_result'], pending['version'].model)
        deliveries = state['version_deliveries']
        execution = self.context.host_execution.state
        def valid_delivery(delivery):
            return (isinstance(delivery, dict) and set(delivery) == {'feedback', 'progress'}
                    and type(delivery['feedback']) is int
                    and 0 <= delivery['feedback'] <= len(execution.operation_results)
                    and type(delivery['progress']) is int
                    and 0 <= delivery['progress'] <= len(execution.operation_progress))
        if (not isinstance(deliveries, dict) or any(not isinstance(key, str) or not key or not valid_delivery(value)
                for key, value in deliveries.items()) or pending is not None and not valid_delivery(pending['delivery'])):
            raise ValueError('Invalid captured Controller delivery boundaries')
        event = state['pending_adoption_event']
        if event is not None and (not isinstance(event, dict) or set(event) != {'adoption_id', 'controller_version'}
                or any(not isinstance(value, str) or not value for value in event.values())
                or event['controller_version'] != version.version_id):
            raise ValueError('Invalid pending Controller adoption event')
        if (not isinstance(state['archives'], list)
                or any(not isinstance(entry, dict) or set(entry) != {'version', 'state'}
                       or not isinstance(entry['version'], ControllerVersion)
                       for entry in state['archives'])
                or not isinstance(state['adopted'], dict)
                or any(not isinstance(key, str) or not key or not isinstance(ref, ArtifactRef)
                       for key, ref in state['adopted'].items())):
            raise ValueError('Invalid Controller version archive')
        # Retired state belongs to its port. Its checkpoint encoding, not a dict
        # shape specific to BuiltController, is the Host's storage contract.
        if self.context.durable:
            for entry in state['archives']:
                json_bytes(encode(entry['state']))
        archived_ids = {entry['version'].version_id for entry in state['archives']}
        used_ids = archived_ids | {version.version_id} | state['adopted'].keys()
        if (len(archived_ids) != len(state['archives']) or version.version_id in archived_ids
                or (pending is not None and pending['version'].version_id in used_ids)):
            raise ValueError('Controller version IDs cannot be reused')
        history = [entry['version'] for entry in state['archives']] + [version]
        initial = self.archives[0]['version'] if self.archives else self.current_version
        if controller_version_bytes(history[0]) != controller_version_bytes(initial):
            raise ValueError('Initial Controller version differs from its bootstrap')
        if state['adopted'].keys() != {item.version_id for item in history[1:]}:
            raise ValueError('Controller adoption inventory differs from version history')
        for item in history[1:]:
            artifact_version = load_controller_version(self.context.artifacts, _version_ref(state['adopted'][item.version_id]))
            if controller_version_bytes(artifact_version) != controller_version_bytes(item):
                raise ValueError('Adopted Controller version differs from its artifact')
        replacing = version.version_id != self.version_id
        if not replacing and controller_version_bytes(version) != controller_version_bytes(self.current_version):
            raise ValueError('Controller version ID is already bound to different content')
        from rsicomposer.loops.contracts.model_service import ModelRef
        prepared = state['prepared_models']
        if (not isinstance(prepared, dict) or any(not isinstance(model, ModelRef)
                or not isinstance(entry, dict) or set(entry) != {'result', 'activation_key'}
                or not isinstance(entry['result'], TrainingResult) or entry['result'].model != model
                or not isinstance(entry['activation_key'], str) or not entry['activation_key']
                for model, entry in prepared.items())):
            raise ValueError('Invalid prepared Controller model inventory')
        admitted = state['admitted_models']
        if (not isinstance(admitted, dict) or any(not isinstance(key, tuple) or len(key) != 2
                or any(not isinstance(part, str) or not part.strip() for part in key)
                or not isinstance(entry, dict) or set(entry) != {'result', 'roles', 'status'}
                or not isinstance(entry['result'], TrainingResult)
                or not isinstance(entry['roles'], tuple) or not entry['roles']
                or any(role not in _ADMISSION_ROLES or role not in entry['result'].candidate.affected_roles
                       for role in entry['roles'])
                or entry['status'] not in _MODEL_STATUSES
                for key, entry in admitted.items())):
            raise ValueError('Invalid admitted model inventory')
        for model, entry in prepared.items():
            _check_controller_training(entry['result'], model)
        for model, entry in prepared.items():
            self._activate_model(entry['result'], entry['activation_key'])
        # A queued admission is activated at the next boundary, not while restoring. A model whose retirement
        # is queued or in flight is never activated again: the boundary finishes its release.
        for (lab, model_id), entry in admitted.items():
            if entry['status'] == 'admitted':
                self._activate_model(entry['result'], _admission_key(lab, model_id))
        restored = deepcopy(state)
        candidate = self.build_controller(deepcopy(version)) if replacing else self.active
        execution = self.context.host_execution
        try:
            if replacing:
                self._validate_replacement(candidate)
            else:
                self._validate_execution(candidate.endpoint)
            candidate.restore(restored['active'])
            capabilities = self._prepare_capabilities(candidate)
            activation = execution.prepare_activation(candidate.endpoint, version.version_id, reset_delivery=False)
            validate_controller_requirements(candidate.endpoint, self.context.lab_execution)
            if self.context.durable:
                json_bytes(encode(deepcopy(candidate.capture())))
            self.learning.restore(restored['learning'])
        except BaseException as error:
            if replacing:
                self._close_rejected(candidate, error)
            raise
        execution.commit_activation(activation)
        self.capabilities = capabilities
        if replacing:
            self._retired.append(self.active)
        self.active, self.current_version = candidate, restored['current_version']
        self.bind_context_callbacks()
        self.pending, self.archives, self._adopted = restored['pending'], restored['archives'], restored['adopted']
        self.prepared_models = restored['prepared_models']
        self.admitted_models = restored['admitted_models']
        self._version_deliveries = restored['version_deliveries']
        self._pending_adoption_event = restored['pending_adoption_event']
        self._close_retired()

    def validate_snapshot(self):
        self.learning.validate_snapshot()
        self.active.validate_snapshot()
        if self._retired:
            raise RuntimeError('Controller cleanup must finish before a portable snapshot')
        if self._model_work_pending():
            raise RuntimeError('A model activation or release in flight forbids a portable snapshot')

    def _close_retired(self):
        failed, errors = [], []
        for instance in self._retired:
            try:
                instance.close()
            except BaseException as error:
                failed.append(instance)
                errors.append(error)
        self._retired = failed
        if errors:
            raise BaseExceptionGroup('Retired Controller cleanup failed', errors)

    def close(self):
        self.learning.close()
        self.context.host_execution.close()
        self._close_retired()
        self.active.close()


class ControllerLearning:
    def __init__(self, host, learner):
        self.host = host
        self.training = JobBook(learner)
        self.recorded, self.record_ids, self.candidates = set(), {}, {}
        self._closed = False

    def train(self, *, recipe_ref, experience_refs=(), data_refs=(), method='sft', idempotency_key):
        """Build a request against the active decision model for the training Lab."""
        request = DecisionTrainingRequest(self.host.active.endpoint.current_model(),
            tuple(experience_refs), recipe_ref, tuple(data_refs), method)
        return self.submit(request, idempotency_key=idempotency_key)

    def submit(self, request, *, idempotency_key):
        if self._closed:
            raise RuntimeError('Controller learning is closing; new training jobs are not admitted')
        if not isinstance(request, DecisionTrainingRequest):
            raise TypeError('Expected DecisionTrainingRequest')
        from rsicomposer.runtime.evidence.retrieval import controller_experience
        available = {row.record_id for row in controller_experience(self.host.context.experience).retrieve()}
        if any(ref not in available for ref in request.experience_refs):
            raise ValueError('Training references must identify visible experience records')
        return self.training.submit(request, idempotency_key=idempotency_key)

    @staticmethod
    def _check_result(request, result):
        if not isinstance(result, TrainingResult) or result.base != request.base:
            raise ValueError('Training result does not match the submitted base')
        result.require_target('decision_maker')
        try:
            validated_metrics(result.metrics, 'training metrics')
        except InvalidMetrics as error:
            raise ValueError('Invalid training metrics: expected nonempty names and finite numeric values') from error

    def _normalize(self, outcome):
        if outcome.status != JobStatus.SUCCEEDED:
            return outcome
        try:
            self._check_result(self.training.request(outcome.job), outcome.result)
        except ValueError as error:
            return replace(outcome, status=JobStatus.FAILED, result=None,
                simulated=outcome.simulated or (isinstance(outcome.result, TrainingResult) and outcome.result.simulated),
                error=str(error))
        return outcome

    def _record(self, outcome):
        request = self.training.request(outcome.job)
        result = outcome.result
        if outcome.terminal and outcome.job not in self.recorded:
            self.host.context.experience.record(ExperienceRecord(
                self.record_ids.setdefault(outcome.job, str(uuid4())), 'training_run', 'decision_maker', None,
                'Controller learning ' + outcome.status.value,
                outcome.simulated or bool(result and result.simulated),
                source_refs=request.experience_refs + tuple(ref.artifact_id for ref in request.data_refs)
                    + (tuple(ref.artifact_id for ref in result.candidate.changes.values()) if result else ()),
                details={'request': asdict(request), 'outcome': asdict(outcome),
                         'controller_version': self.host.version_id}))
            self.recorded.add(outcome.job)
        return outcome

    def poll(self, job):
        return self._record(self.training.poll(job, normalize=self._normalize))

    def cancel(self, job):
        return self._record(self.training.cancel(job, normalize=self._normalize))

    def candidate(self, job):
        """Publish a learned version; only an explicit host operation adopts it."""
        if job in self.candidates:
            return deepcopy(self.candidates[job])
        if self._closed:
            raise RuntimeError('Controller learning is closing; new candidates are not admitted')
        outcome = self.poll(job)
        if outcome.status != JobStatus.SUCCEEDED:
            raise RuntimeError('Training has no usable result: ' + outcome.status.value)
        result = outcome.result
        if self.host.active.endpoint.current_model() != result.base:
            raise ValueError('Training base is stale relative to the active Controller')
        if self.training.busy:
            raise RuntimeError('Cannot publish a model while another training job is active')
        version = self.host.version(version_id='trained-' + job.job_id, model=result.model)
        ref = save_controller_version(self.host.context.artifacts, version)
        self.candidates[job] = deepcopy(ref)
        return ref

    def training_result(self, ref):
        """Resolve only candidates published by this host's training service."""
        for job, candidate_ref in self.candidates.items():
            if candidate_ref == ref:
                return deepcopy(self.poll(job).result)
        return None

    def validate_snapshot(self):
        if self.training.busy:
            raise RuntimeError('Portable snapshots require Controller training jobs to finish')

    def close(self):
        """Cancel only jobs owned by this host, confirming every terminal outcome."""
        self._closed = True
        pending, errors = [], []
        for job in tuple(self.training._handles):
            try:
                # JobHandle emits cancellation once. A later close polls the
                # same request, retaining resources until completion is real.
                if not self.cancel(job).terminal:
                    pending.append(job)
            except BaseException as error:
                errors.append(error)
        if pending:
            errors.append(RuntimeError('Controller training cancellation is not yet confirmed: '
                                       + ', '.join(job.job_id for job in pending)))
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise BaseExceptionGroup('Controller learning cleanup failed', errors)

    def capture(self):
        from rsicomposer.runtime.state.job_books import _capture_book
        return {'schema': 2, 'training': deepcopy(_capture_book(self.training)), 'recorded': deepcopy(self.recorded),
                'record_ids': deepcopy(self.record_ids), 'candidates': deepcopy(self.candidates)}

    def restore(self, state):
        from rsicomposer.runtime.state.job_books import _restore_book
        if (not isinstance(state, dict) or set(state) != {'schema', 'training', 'recorded', 'record_ids', 'candidates'}
                or type(state['schema']) is not int or state['schema'] != 2):
            raise ValueError('Invalid Controller learning state')
        book = state['training']
        for job, (outcome, _) in book['handles'].items():
            if outcome is not None and outcome.status == JobStatus.SUCCEEDED:
                self._check_result(book['requests'][job], outcome.result)
        _restore_book(self.training, deepcopy(book))
        self.recorded, self.record_ids, self.candidates = deepcopy(state['recorded']), deepcopy(state['record_ids']), deepcopy(state['candidates'])
