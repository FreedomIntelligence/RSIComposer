"""Bounded transport between public loop endpoints; no policy or backend decisions."""

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from time import monotonic, sleep
from typing import Callable, Literal, Protocol
import warnings

from rsicomposer.loops.contracts.lifecycle import ExecutionStatus
from rsicomposer.loops.contracts.coordination import DecisionEndpoint, LoopStepResult
from rsicomposer.loops.contracts.jobs import JobRef
from rsicomposer.runtime.state.recovery import durable_mutation
from rsicomposer.runtime.observation import (observe_incumbents, report_decision_budget, report_host_model_calls,
                                             report_step, trigger_probe)
from rsicomposer.runtime.orchestration.run_policy import (RunPolicy, ResearcherRunPolicy, TimeRunPolicy, GoalRunPolicy,
                         RunContext, RunDecision, ExperimentOutcome, MetricGoal, positive)


@dataclass(frozen=True)
class RunResult:
    status: Literal["completed", "finished", "waiting", "step_limit"]
    rounds_completed: int
    decision_steps: int
    events: list[dict[str, object]]
    waiting_job: JobRef | None = None
    stop_reason: str | None = None
    shutdown_complete: bool | None = None


@dataclass(frozen=True)
class RunnerStep:
    kind: Literal['progressed', 'completed', 'waiting', 'finished']
    event: dict[str, object]
    decision_steps: int = 0
    job: JobRef | None = None


class RunObserver(Protocol):
    """Observes a completed tick; does not authorize or replay execution."""
    def on_step(self, result: RunnerStep) -> None: ...


_LOCAL_OPERATION_WAIT = 'Waiting for a local Lab operation'
_OPERATION_CHECKPOINT_WAIT = 'Lab job is paused for Controller checkpoint control'
_UNCERTAIN_OPERATION_WAIT = 'Lab operation dispatch outcome is unknown; automatic retry is disabled'


class _RunStopping(BaseException):
    """Internal control signal; tool-error recovery must not swallow a run stop."""
    decision_steps = 0


def _shutdown_error_details(error):
    details = {'error_type': type(error).__name__, 'message': str(error)}
    if isinstance(error, BaseExceptionGroup):
        details['errors'] = [_shutdown_error_details(child) for child in error.exceptions]
    return details


class Runner:
    def __init__(self, decision_making: DecisionEndpoint,
                 *, clock: Callable[[], float] = monotonic,
                 run_policy: RunPolicy | None = None, cleanup_timeout_seconds: float = 30,
                 execution_shutdown: Callable[[str], bool] | None = None,
                 finish_execution: Callable | None = None):
        self.host_budget = None
        self.run_policy = run_policy if run_policy is not None else ResearcherRunPolicy()
        if not callable(getattr(self.run_policy, 'evaluate', None)):
            raise TypeError('run_policy must implement evaluate(context)')
        positive(cleanup_timeout_seconds, 'cleanup_timeout_seconds')
        self.cleanup_timeout_seconds = cleanup_timeout_seconds
        if execution_shutdown is not None and not callable(execution_shutdown):
            raise TypeError('execution_shutdown must be callable')
        self._finish_execution = finish_execution
        self._monitor_execution = None
        self._monitor_incumbent = None
        self._finishing_complete = False
        self._execution_shutdown = execution_shutdown
        self._execution_shutdown_complete = False
        self._last_uncertain_dispatch = False
        self._execution_shutdown_error = None
        self._run_started = None
        self._decision_step_budget = None
        self._research_round = 1
        self._researcher_finished = False
        self._restart_at = None
        self._restart_context = None
        self._stop_decision = None
        self._stop_started = None
        self._terminal_step = None
        self._outcomes = {}
        self._quiescing = False
        self._guard_actions = type(self.run_policy) is not ResearcherRunPolicy
        self._action_guard = self._guard_run
        self._decision_finished = False
        self.decision_making = decision_making
        self._clock = clock
        self._observers = []

    def monitor_sealed(self, execution):
        """Measure each new incumbent on the sealed split between steps, for the run monitor only."""
        step, incumbent = (getattr(execution, name, None) for name in ('monitor_step', 'monitor_incumbent'))
        if not callable(step) or not callable(incumbent):
            raise ValueError('monitor_sealed requires Labs composed through LabGroup or the Registry')
        self._monitor_execution, self._monitor_incumbent = step, incumbent

    def _monitor_step(self, objective):
        """One sealed monitor measurement as a Host step that uses no decision, or None."""
        if self._monitor_execution is None:
            return None
        recovery = getattr(self, 'recovery', None)

        def before_execute(in_flight):
            self._guard_boundary(objective)
            if recovery is not None:
                read = getattr(self.decision_making, 'in_flight_operations', None)
                recovery.commit_in_flight([*(read() if callable(read) else ()), *in_flight])
                self._guard_boundary(objective)

        event = self._monitor_execution(before_execute)
        return RunnerStep('progressed', event) if event is not None else None

    def _guard_run(self, objective):
        if self._run_started is None:
            return
        if self._stop_decision is None:
            decision = self._evaluate_run(self._run_context(objective))
            if decision.action == 'stop':
                self._begin_stop(decision)
        if self._stop_decision is not None:
            raise _RunStopping('Run stopping before a new action')

    def _decision_step(self, objective):
        guarded = getattr(self.decision_making, 'step_guarded', None)
        if self._guard_actions and callable(guarded):
            return guarded(objective, lambda: self._action_guard(objective))
        return self.decision_making.step(objective)

    def _pending_records(self):
        pending = getattr(self.decision_making, 'pending_records', None)
        return pending() if callable(pending) else False

    def _classify_outcome(self, receipt, decision_id):
        return ExperimentOutcome(receipt)

    def _record_outcome(self, receipt, decision_id):
        if receipt.call_id is None:
            return
        outcome = self._classify_outcome(deepcopy(receipt), decision_id)
        previous = self._outcomes.get(receipt.call_id)
        if previous is not None and previous != outcome:
            prior = previous.receipt
            if not (prior.status == ExecutionStatus.FAILED
                    and prior.data.get('effects_uncertain') is True and prior.data.get('retryable') is True):
                raise ValueError('Conflicting delivered run outcome')
            # The legitimate new delivery supersedes intervening evaluations
            # of the same candidate/input set; preserve receipt delivery order.
            del self._outcomes[receipt.call_id]
        self._outcomes[receipt.call_id] = outcome

    def _run_context(self, objective):
        return RunContext(objective, max(0.0, self._clock() - self._run_started),
                          self._research_round, self._researcher_finished or self._decision_finished,
                          deepcopy(tuple(self._outcomes.values())))

    def _control_context(self, context):
        policy = self.run_policy
        seconds = policy.seconds if isinstance(policy, TimeRunPolicy) else getattr(policy, 'max_seconds', None)
        mode = ('researcher' if type(policy) is ResearcherRunPolicy else
                'time' if type(policy) is TimeRunPolicy else 'goal' if type(policy) is GoalRunPolicy else 'custom')
        return {'research_round': context.research_round, 'mode': mode,
                'elapsed_seconds': context.elapsed_seconds,
                'budget': self.host_budget.remaining() if self.host_budget is not None else {},
                'remaining_seconds': max(0.0, seconds - context.elapsed_seconds) if seconds is not None else None,
                'researcher_finish_ends_run': type(policy) is ResearcherRunPolicy,
                'goal': asdict(policy.goal) if isinstance(policy, GoalRunPolicy) and isinstance(policy.goal, MetricGoal) else None,
                **({'decision_steps': deepcopy(self._decision_step_budget)} if self._decision_step_budget is not None else {})}

    def _research_job(self):
        pending = getattr(self.decision_making, 'pending_research_job', None)
        return pending() if callable(pending) else None

    def _evaluate_run(self, context):
        if self.host_budget is not None:
            from rsicomposer.runtime.execution.budget import BudgetExhausted
            try:
                self.host_budget.check()
            except BudgetExhausted as exc:
                return RunDecision('stop', str(exc), shutdown='cancel')
        decision = self.run_policy.evaluate(context)
        if not isinstance(decision, RunDecision):
            raise TypeError('RunPolicy must return RunDecision')
        decision.__post_init__()
        if decision.action == 'restart' and not context.researcher_finished:
            raise ValueError('RunPolicy can restart only after researcher finish')
        return deepcopy(decision)

    def _begin_stop(self, decision):
        if self._stop_decision is None:
            self._stop_decision, self._stop_started = decision, self._clock()
        self._quiescing = True

    def _cleanup_expired(self):
        return self._clock() - self._stop_started >= self.cleanup_timeout_seconds

    def _stop_step(self, objective, original=None):
        mode = self._stop_decision.shutdown
        execution_complete = self._execution_shutdown is None or self._execution_shutdown_complete
        execution_error = None
        result = None
        research_job = self._research_job()
        # Trusted teardown/poll callbacks are synchronous and must cooperate.
        # The deadline bounds starting another cleanup action, not the duration
        # of a callback already entered or eventual Application.close().
        if not self._cleanup_expired() and research_job is not None:
            research = getattr(self.decision_making, mode + '_research', None)
            if callable(research):
                research()
                research_job = self._research_job()  # Cancellation acknowledgement is not settlement.
        if not self._cleanup_expired() and self._execution_shutdown is not None:
            try:
                execution_complete = self._execution_shutdown(mode)
                if type(execution_complete) is not bool:
                    raise TypeError('Execution shutdown must return bool confirming owned work has exited')
                self._execution_shutdown_complete = execution_complete
            except Exception as exc:
                execution_complete = False
                self._execution_shutdown_complete = False
                execution_error = exc
                self._execution_shutdown_error = _shutdown_error_details(exc)
        if not self._cleanup_expired() and self._pending_records():
            flush = getattr(self.decision_making, 'flush_pending_records', None)
            if callable(flush):
                flushed = flush()
                if isinstance(flushed, LoopStepResult):
                    result = self._loop_result(flushed)
        if result is None and not self._cleanup_expired():
            # A stopping run can finish already committed bookkeeping, but it
            # must never run a pending Controller swap or its per-job policy.
            result = self._checkpoint_step(stopping=True)
        if result is None and not self._cleanup_expired() and self.busy:
            drain = getattr(self.decision_making, 'drain_operations', None)
            drained = drain(mode) if callable(drain) else None
            if drained is not None:
                result = self._loop_result(drained)
                self._last_uncertain_dispatch = (result.event.get('reason') == _UNCERTAIN_OPERATION_WAIT
                                                 or self._last_uncertain_dispatch)
        busy, pending_records = self.busy, self._pending_records()
        checkpoint_pending = getattr(self.decision_making, 'pending_stop_checkpoint', None)
        unresolved_checkpoint = callable(checkpoint_pending) and bool(checkpoint_pending())
        complete = (not busy and research_job is None and not pending_records
                    and not unresolved_checkpoint and execution_complete)
        expired = self._cleanup_expired()
        stop = {'reason': self._stop_decision.reason, 'shutdown': mode,
                'evidence_refs': list(self._stop_decision.evidence_refs),
                'shutdown_complete': complete, 'cleanup_timed_out': bool(expired and not complete),
                'unresolved_operations': busy,
                'unresolved_research_job': asdict(research_job) if research_job else None,
                'unresolved_execution': not execution_complete,
                'unresolved_records': bool(pending_records),
                'unresolved_checkpoint': unresolved_checkpoint}
        if self._execution_shutdown_error is not None:
            stop['execution_shutdown_error'] = {**self._execution_shutdown_error, 'resolved': execution_complete}
        if complete or expired:
            event = {'run_stop': stop}
            if expired and busy and self._last_uncertain_dispatch:
                event['reason'] = _UNCERTAIN_OPERATION_WAIT
            if result is not None and result.kind != 'waiting':
                # Deliver the final receipt once, then expose the terminal stop on
                # the next tick. Re-reading a stopped run does not resend it.
                self._terminal_step = RunnerStep('finished', event)
            elif original is not None and original.kind == 'completed':
                self._terminal_step = RunnerStep('finished', event)
                return replace(original, event={**original.event, **event})
            else:
                self._terminal_step = RunnerStep('finished', {**(original.event if original else {}), **event},
                                                original.decision_steps if original else 0)
                return deepcopy(self._terminal_step)
        if result is not None:
            if result.kind == 'waiting' and original is not None and original.kind != 'waiting':
                return replace(original, event={**original.event, 'run_stop': stop})
            event = {**result.event, 'run_stop': stop}
            if original is not None:
                event['preceding_step'] = original.event
            return replace(result, event=event, decision_steps=result.decision_steps +
                           (original.decision_steps if original else 0))
        if execution_error is not None:
            raise execution_error
        if original is not None:
            return replace(original, event={**original.event, 'run_stop': stop})
        return RunnerStep('waiting', {'run_stop': stop}, job=research_job)

    def add_observer(self, observer: RunObserver):
        if not callable(getattr(observer, 'on_step', None)):
            raise TypeError('RunObserver needs on_step(result)')
        self._observers.append(observer)
        def detach():
            if observer in self._observers:
                self._observers.remove(observer)
        return detach

    def step(self, objective: str) -> RunnerStep:
        listen = self._monitor_incumbent
        with observe_incumbents(listen) if listen is not None else nullcontext():
            result = self._step(objective)
        for observer in tuple(self._observers):
            try:
                observer.on_step(deepcopy(result))
            except Exception as error:
                warnings.warn(f'Run observation failed ({type(error).__name__})', RuntimeWarning)
        return result

    @durable_mutation
    def _step(self, objective: str) -> RunnerStep:
        """Apply external run control around one bounded transport tick; never sleep."""
        if self._terminal_step is not None:
            return deepcopy(self._terminal_step)
        if self._run_started is None:
            self._run_started = self._clock()
        if self._stop_decision is not None:
            return self._stop_step(objective)
        context = self._run_context(objective)
        decision = self._evaluate_run(context)
        if self._stop_before_finish(decision):
            self._begin_stop(decision)
            return self._stop_step(objective)
        if not self._should_finish(decision):
            try:
                monitored = self._monitor_step(objective)
            except _RunStopping:
                return self._stop_step(objective)
            if monitored is not None:
                return monitored
        if self._decision_step_budget is not None and self._decision_step_budget['remaining'] == 0:
            self._update_run_hints(context)
            return self._settle_admitted_step(objective)
        if self._should_finish(decision):
            finished = self._finish_step(objective)
            if finished is not None:
                return finished
        if decision.action == 'stop':
            self._begin_stop(decision)
            return self._stop_step(objective)
        try:
            boundary = self._checkpoint_step(guard=lambda: self._guard_boundary(objective))
        except _RunStopping:
            return self._stop_step(objective)
        if boundary is not None:
            return boundary
        if context.researcher_finished and not self.busy and self._research_job() is None:
            if decision.action != 'restart':
                return RunnerStep('waiting', {'run_control': 'researcher_finished'})
            if self._restart_at is None:
                self._restart_at = self._clock() + decision.restart_delay_seconds
            if self._clock() < self._restart_at:
                return RunnerStep('waiting', {'run_control': 'restart_wait',
                    'retry_after_seconds': self._restart_at - self._clock()})
            restart = self._control_method('restart_research')
            if not callable(restart):
                raise NotImplementedError('Continued research requires restart_research(context)')
            if self._restart_context is None:
                self._restart_context = self._control_context(replace(context, research_round=self._research_round + 1))
            restart(deepcopy(self._restart_context))
            self._research_round += 1
            self._researcher_finished = self._decision_finished = False
            self._restart_at = self._restart_context = None
            return RunnerStep('progressed', {'run_control': 'research_restarted', 'research_round': self._research_round})
        self._update_run_hints(context)
        try:
            result = self._transport_step(objective)
        except _RunStopping as stop:
            return self._stop_step(objective, RunnerStep('waiting',
                {'run_control': 'stopping_before_action'}, decision_steps=stop.decision_steps))
        if result.kind == 'finished' or self._decision_finished:
            self._researcher_finished = True
        decision = self._evaluate_run(self._run_context(objective))
        if self._stop_before_finish(decision):
            self._begin_stop(decision)
            return self._stop_step(objective, result)
        if self._should_finish(decision):
            finished = self._finish_step(objective, result)
            if finished is not None:
                return finished
        if decision.action == 'stop':
            self._begin_stop(decision)
            return self._stop_step(objective, result)
        if result.kind == 'finished':
            if decision.action == 'restart' and self._restart_at is None:
                self._restart_at = self._clock() + decision.restart_delay_seconds
            return replace(result, kind='waiting', event={**result.event, 'run_control': 'researcher_finished'})
        return result

    def _should_finish(self, decision):
        # Only the default researcher's terminal finish authorizes sealed work.
        # A parked or restarting run may still make research decisions later;
        # budget exhaustion and other hard stops never open the sealed split.
        return (not self._finishing_complete and decision.action == 'stop'
                and type(self.run_policy) is ResearcherRunPolicy
                and decision.reason == 'researcher_finished')

    def _stop_before_finish(self, decision):
        return decision.action == 'stop' and not self._should_finish(decision)

    def _guard_boundary(self, objective):
        decision = self._evaluate_run(self._run_context(objective))
        if self._stop_before_finish(decision):
            self._begin_stop(decision)
            raise _RunStopping('Run stopping at a checkpoint boundary')

    def _finish_step(self, objective, original=None):
        steps = original.decision_steps if original is not None else 0
        recovery = getattr(self, 'recovery', None)

        def guard():
            self._guard_boundary(objective)

        def before_execute(in_flight):
            guard()
            if recovery is not None:
                recovery.commit_in_flight(in_flight)
                guard()

        try:
            boundary = self._checkpoint_step(guard=guard)
            if boundary is not None:
                return replace(boundary, decision_steps=boundary.decision_steps + steps)
            guard()
            # Incumbents queued in the Controller's last steps are measured before the final plan starts.
            monitored = self._monitor_step(objective)
            if monitored is not None:
                return replace(monitored, decision_steps=steps)
            event = self._finish_execution(before_execute) if self._finish_execution is not None else None
        except _RunStopping:
            return self._stop_step(objective, original)
        if event is not None:
            return RunnerStep('progressed', event, steps)
        self._finishing_complete = True
        return None

    def _checkpoint_step(self, *, stopping=False, guard=None):
        guarded = getattr(self.decision_making, 'checkpoint_boundary_guarded', None) if guard is not None else None
        if callable(guarded):
            adopted = guarded(guard)
        else:
            name = 'stop_checkpoint_boundary' if stopping else 'checkpoint_boundary'
            boundary = getattr(self.decision_making, name, None)
            adopted = boundary() if callable(boundary) else None
        if adopted is None:
            return None
        if adopted.operation_result is not None:
            self._record_outcome(adopted.operation_result, adopted.decision_id)
        return RunnerStep(adopted.kind, asdict(adopted), adopted.decision_steps, adopted.job)

    def _update_run_hints(self, context):
        update = self._control_method('update_run_control')
        if callable(update) and (type(self.run_policy) is not ResearcherRunPolicy
                                 or self._decision_step_budget is not None or self.host_budget is not None):
            update(self._control_context(context))

    def _control_method(self, name):
        capabilities = getattr(self.decision_making, 'run_control_capabilities', None)
        if callable(capabilities) and name not in capabilities():
            return None
        method = getattr(self.decision_making, name, None)
        return method if callable(method) else None

    @property
    def busy(self) -> bool:
        pending = getattr(self.decision_making, 'in_flight_operations', None)
        return bool(pending()) if callable(pending) else False

    def _loop_result(self, result):
        if result.operation_result is not None:
            self._record_outcome(result.operation_result, result.decision_id)
        return RunnerStep(result.kind, asdict(result), result.decision_steps, result.job)

    def _transport_step(self, objective: str) -> RunnerStep:
        """One bounded Controller/Lab scheduling tick."""
        return self._loop_result(self._decision_step(objective))

    def _settle_admitted_step(self, objective):
        """At the decision cap only advance accepted Lab operations, not a Controller.

        Ordinary dispatch would offer an adoption/restart checkpoint, and a
        generic endpoint need not honor zero-remaining decision hints.
        """
        settle = self._control_method('settle_admitted_operations')
        try:
            settled = settle(lambda: self._guard_boundary(objective))
        except _RunStopping:
            return self._stop_step(objective)
        if settled.decision_steps != 0:
            raise ValueError('Admitted operation settlement cannot consume a decision step')
        result = self._loop_result(settled)
        decision = self._evaluate_run(self._run_context(objective))
        if self._stop_before_finish(decision):
            self._begin_stop(decision)
            return self._stop_step(objective, result)
        return result

    def _has_admitted_work(self):
        return self._control_method('settle_admitted_operations') is not None and self.busy

    def _managed_wait(self, result):
        if result.kind != 'waiting' or result.event.get('reason') == _OPERATION_CHECKPOINT_WAIT:
            return False
        stop = result.event.get('run_stop', {})
        if result.job is not None:
            can_poll = getattr(self.decision_making, 'can_poll_job', None)
            if not callable(can_poll):
                return False
            if can_poll(result.job):
                return True
            # An opaque Lab job must not mask separately owned research work
            # that can still progress toward shutdown.
            research_job = self._research_job() if stop.get('unresolved_research_job') else None
            return research_job is not None and can_poll(research_job)
        if result.event.get('reason') == _UNCERTAIN_OPERATION_WAIT:
            return 'run_stop' in result.event
        if result.event.get('reason') == _LOCAL_OPERATION_WAIT:
            return True
        return bool((stop.get('unresolved_execution') or stop.get('unresolved_checkpoint'))
                    and not stop.get('unresolved_operations') and not stop.get('unresolved_research_job'))

    def _wait_for_progress(self):
        # Sit outside the durable mutation. Do not spin or oversleep a known
        # time/cleanup boundary merely because there is no backend JobRef yet.
        delay = .1
        if self._stop_started is not None:
            delay = min(delay, self.cleanup_timeout_seconds - (self._clock() - self._stop_started))
        else:
            seconds = getattr(self.run_policy, 'seconds', None) if isinstance(self.run_policy, TimeRunPolicy) else (
                self.run_policy.max_seconds if isinstance(self.run_policy, GoalRunPolicy) else None)
            if seconds is not None:
                delay = min(delay, seconds - (self._clock() - self._run_started))
        if delay > 0:
            sleep(delay)

    def run(self, objective: str, rounds: int, *, max_decision_steps: int | None = None,
            wait_for_jobs: bool = False) -> RunResult:
        if type(wait_for_jobs) is not bool:
            raise TypeError('wait_for_jobs must be boolean')
        if type(rounds) is not int or rounds < 1:
            raise ValueError('rounds must be a positive integer')
        limit = rounds * 8 if max_decision_steps is None else max_decision_steps
        if type(limit) is not int or limit < 1:
            raise ValueError('max_decision_steps must be a positive integer')
        events, completed, decision_steps = [], 0, 0
        previous_budget = self._decision_step_budget
        def can_advance():
            return decision_steps < limit or (wait_for_jobs and (self._quiescing or self._has_admitted_work()))

        report_decision_budget(decision_steps, limit)
        try:
            while can_advance():
                self._decision_step_budget = {'scope': 'this_run_invocation', 'limit': limit,
                                              'used': decision_steps, 'remaining': max(0, limit - decision_steps)}
                result = self.step(objective)
                managed_wait = wait_for_jobs and self._managed_wait(result)
                if managed_wait and result.decision_steps == 0:
                    if can_advance():
                        self._wait_for_progress()
                    continue  # Idle polls do not inflate events or decision budgets.
                events.append(result.event)
                decision_steps += result.decision_steps
                # Budgets first, so the step's publish carries them.
                report_decision_budget(decision_steps, limit)
                report_host_model_calls(self.host_budget)
                report_step(result.event)
                trigger_probe('step', result.event)
                if result.event.get('operation_result') or result.event.get('feedback'):
                    trigger_probe('feedback', result.event)
                if result.kind == 'finished' and 'feedback' in result.event:
                    completed += 1
                if managed_wait:
                    if can_advance():
                        self._wait_for_progress()
                    continue
                if result.kind in ('waiting', 'finished'):
                    return RunResult(result.kind, completed, decision_steps, events, result.job,
                                     result.event.get('run_stop', {}).get('reason'),
                                     result.event.get('run_stop', {}).get('shutdown_complete'))
                if result.kind == 'completed':
                    completed += 1
                    if completed == rounds:
                        return RunResult('completed', completed, decision_steps, events)
            return RunResult('step_limit', completed, decision_steps, events)
        finally:
            self._decision_step_budget = previous_budget
            update = self._control_method('update_run_control')
            if callable(update) and self._run_started is not None:
                update(self._control_context(self._run_context(objective)))
