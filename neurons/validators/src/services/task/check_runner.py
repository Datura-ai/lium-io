"""Exercise the scheduling path while the pipeline still consumes every live result."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections.abc import Coroutine
from dataclasses import dataclass, replace
from typing import Any, Protocol, cast

import orjson
from services.redis_service import create_started_at_key

from core.utils import _m

from .check_schedule import (
    Action,
    CheckSchedule,
    Decision,
    DecisionInput,
    Reason,
    Reservation,
    Snapshot,
    SnapshotStore,
    Status,
)
from .messages import (
    LiumdVerifyMessages,
    MessageTemplate,
    TenantEnforcementMessages,
    render_message,
)
from .pipeline import Check, CheckResult, Context

logger = logging.getLogger(__name__)
_RESTORED = MessageTemplate("Saved check result", "SAVED_CHECK_RESULT", "info", "validation", "")


class CachedVerdict(Protocol):
    def cached_status(self, ctx: Context, cached: CheckResult) -> Status: ...


class ScheduledCheck(Check, Protocol):
    schedule: CheckSchedule

    def schedule_configuration(self, ctx: Context) -> tuple | None: ...

    def schedule_status(self, measured: CheckResult, verdict: CheckResult) -> Status: ...


def _node_key(ctx: Context) -> str:
    return f"schedule:v1:{ctx.miner_hotkey}:{ctx.executor.uuid}"


def _busy(ctx: Context) -> bool:
    rentals = ctx.state.rented_data
    if rentals is None:
        return True
    uuid = ctx.executor.uuid
    rental = rentals.executors.get(uuid)
    return bool(
        ctx.rented or (rental and rental.pods)
        or rentals.get_filler_container(uuid) or rentals.get_filler_ports(uuid)
    )


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)


def _project(schedule: CheckSchedule, measured: CheckResult) -> dict[str, Any]:
    # A measured False is evidence even when the scrape also said False.
    if measured.all_cards is not None:
        return {"all_cards": measured.all_cards}
    state = measured.updates["state"]
    selected = {name: getattr(state, name) for name in schedule.state_fields}
    specs = {key: state.specs[key] for key in schedule.spec_keys}
    if schedule.network_keys:
        network = state.specs["network"]
        specs["network"] = {key: network[key] for key in schedule.network_keys if key in network}
    return {"state": selected, "specs": specs}


def restore(check_id: str, ctx: Context, snapshot: Snapshot) -> CheckResult:
    # Rebuild only the declared outputs on this run's context. Never replay log context or commands.
    event = render_message(_RESTORED, ctx=ctx, check_id=check_id, what={"measured_at": snapshot.measured_at})
    if "all_cards" in snapshot.updates:
        return CheckResult(passed=snapshot.status == Status.PASS, event=event, all_cards=snapshot.updates["all_cards"])
    fields = dict(snapshot.updates["state"])
    if "verified_port_pairs" in fields:
        fields["verified_port_pairs"] = [tuple(pair) for pair in fields["verified_port_pairs"]]
    specs = {**ctx.state.specs, **snapshot.updates["specs"]}
    if "network" in snapshot.updates["specs"]:
        specs["network"] = {**(ctx.state.specs.get("network") or {}), **specs["network"]}
    state = replace(ctx.state, **fields, specs=specs)
    return CheckResult(passed=snapshot.status == Status.PASS, event=event, updates={"state": state})


@dataclass
class Observation:
    check: ScheduledCheck
    reservation: Reservation
    inputs: DecisionInput
    decision: Decision
    cached: CheckResult | None
    read_ms: float
    overhead_ms: float
    elapsed_ms: float | None = None

    @classmethod
    def plan(
        cls, check: ScheduledCheck, ctx: Context, reservation: Reservation,
        configuration: str, read_ms: float, started: float,
    ) -> Observation:
        previous = reservation.previous
        inputs = DecisionInput(previous, time.time(), configuration, reservation.invalidated_at)
        decision = check.schedule.decide(inputs)
        cached = None
        if previous and decision.action == Action.SKIP:
            cached = restore(check.schedule.measurement_id or check.check_id, ctx, previous)
        return cls(check, reservation, inputs, decision, cached, read_ms, _ms(started))

    def comparison(
        self, ctx: Context, judge: Check, status: Status, selected: dict[str, Any]
    ) -> dict[str, Any]:
        fields: dict[str, Any] = {"actual_status": status}
        previous = self.inputs.snapshot
        if previous:
            fields["age_seconds"] = int(self.inputs.now - previous.measured_at)
        if not self.cached or status == Status.UNKNOWN:
            return fields
        cached_status = Status.PASS if self.cached.passed else Status.FAIL
        if self.check.schedule.verdict_check_id:
            cached_status = cast(CachedVerdict, judge).cached_status(ctx, self.cached)
            fields["updates_match"] = _project(self.check.schedule, self.cached) == selected if selected else None
        fields["cached_status"] = cached_status
        if cached_status != Status.UNKNOWN:
            fields["match"] = status == cached_status
            fields["would_miss_failure"] = cached_status == Status.PASS and status == Status.FAIL
        return fields

    def timing(self, measured: CheckResult) -> dict[str, float | bool | None]:
        # The consuming check does not time a probe already completed by liumd.
        precomputed = measured.event.what_we_saw.get("transport") == "liumd"
        duration = None if precomputed else self.elapsed_ms
        if self.check.schedule.measurement_id:
            proof = measured.all_cards
            duration = round(proof.elapsed_seconds * 1000, 3) if proof else None
        return {"precomputed": precomputed, "check_duration_ms": duration}

    def next_snapshot(
        self, status: Status, updates: dict[str, Any], verdict: CheckResult
    ) -> Snapshot:
        # A failed primary forces the next proof even when we would have skipped this one.
        if self.check.schedule.measurement_id and not verdict.passed and status != Status.FAIL:
            status, updates = Status.FAIL, {}
        elif self.cached and self.inputs.snapshot:
            return self.inputs.snapshot

        previous = self.inputs.snapshot
        now = self.inputs.now
        return Snapshot(
            measured_at=now,
            configuration=self.inputs.configuration,
            status=status,
            last_success_at=now if status == Status.PASS else (previous and previous.last_success_at),
            last_failure_at=now if status == Status.FAIL else (previous and previous.last_failure_at),
            updates=updates,
        )


@dataclass
class Attempt:
    plan: asyncio.Task[Observation | None]
    planned_before_start: bool | None = None
    measured: CheckResult | None = None
    elapsed_ms: float | None = None


# Retain writes even when the pipeline that started them has already returned.
_background: set[asyncio.Task] = set()


class CheckRunner:
    """One per pipeline. A measurement may need the immediately following check's verdict."""

    def __init__(self, store: SnapshotStore):
        self.store = store
        self.pending: dict[str, Attempt] = {}
        self.writes: set[asyncio.Task] = set()

    def _submit(self, operation: Coroutine[Any, Any, None]) -> None:
        task = asyncio.create_task(operation)
        self.writes.add(task)
        _background.add(task)
        task.add_done_callback(self.writes.discard)
        task.add_done_callback(_background.discard)

    def prepare(self, check: Check, ctx: Context) -> None:
        # Start the read one step ahead. A slow Redis must never consume a live check's budget.
        if ctx.config.first_pass:
            return
        targets = getattr(check, "schedule_targets", ()) or (check,)
        for target in targets:
            if target.check_id in self.pending or not isinstance(getattr(target, "schedule", None), CheckSchedule):
                continue
            plan = asyncio.create_task(self._begin(cast(ScheduledCheck, target), ctx))
            self.pending[target.check_id] = Attempt(plan)

    def _start(self, check: Check, ctx: Context) -> Attempt | None:
        # Joint transport starts both measurements before their individual consumers run.
        self.prepare(check, ctx)
        for target in getattr(check, "schedule_targets", ()) or (check,):
            attempt = self.pending.get(target.check_id)
            if attempt and attempt.planned_before_start is None:
                attempt.planned_before_start = attempt.plan.done()
        return self.pending.pop(check.check_id, None)

    async def run(self, check: Check, ctx: Context) -> CheckResult:
        attempt = self._start(check, ctx)
        started = time.perf_counter()
        try:
            actual = await check.run(ctx)
        except BaseException:
            if attempt:
                self._submit(self._abandon(ctx, attempt))
            raise

        if attempt:
            self._record(ctx, attempt, check, actual, _ms(started))
        elif actual.event.reason_code in (
            TenantEnforcementMessages.RENTED_SINCE_CYCLE_START.reason,
            LiumdVerifyMessages.ENFORCE_FAILED.reason,
        ):
            self._submit(self._invalidate(ctx))
        return actual

    def _record(
        self, ctx: Context, attempt: Attempt, check: Check, actual: CheckResult, elapsed_ms: float
    ) -> None:
        # Keep the reservation across the probe and its separate verdict.
        if attempt.measured is None:
            attempt.elapsed_ms = elapsed_ms
            attempt.measured = actual
            verdict_id = cast(ScheduledCheck, check).schedule.verdict_check_id
            if verdict_id and not (actual.fatal or actual.halt):
                self.pending[verdict_id] = attempt
                return
        self._submit(self._finish(ctx, attempt, check, actual))

    async def _invalidate(self, ctx: Context) -> None:
        try:
            await self.store.invalidate(_node_key(ctx))
        except Exception as exc:
            logger.warning(_m("Schedule invalidation failed", extra={
                "pipeline_id": ctx.pipeline_id, "error": type(exc).__name__,
            }))

    async def _begin(self, check: ScheduledCheck, ctx: Context) -> Observation | None:
        started = time.perf_counter()
        reservation = None
        try:
            node = _node_key(ctx)
            if _busy(ctx):
                await self._invalidate(ctx)
                self._log(ctx, check, Decision(Action.RUN, Reason.BUSY), overhead_ms=_ms(started))
                return None
            identity = check.schedule_configuration(ctx)
            if identity is None:
                return None
            measurement_id = check.schedule.measurement_id or check.check_id
            configuration = hashlib.sha256(orjson.dumps(identity)).hexdigest()
            read_start = time.perf_counter()
            reservation = await self.store.reserve(
                f"{node}:{measurement_id}", node,
                create_started_at_key(ctx.miner_hotkey, ctx.executor.uuid),
            )
            read_ms = _ms(read_start)
            if reservation is None:
                self._log(ctx, check, Decision(Action.SKIP, Reason.IN_PROGRESS), overhead_ms=_ms(started))
                return None
            return Observation.plan(check, ctx, reservation, configuration, read_ms, started)
        except Exception as exc:
            await self.store.release(reservation)
            self._log(
                ctx, check, Decision(Action.RUN, Reason.UNAVAILABLE),
                error=type(exc).__name__, overhead_ms=_ms(started),
            )
            return None

    async def _finish(
        self, ctx: Context, attempt: Attempt, judge: Check, verdict: CheckResult
    ) -> None:
        observation = await attempt.plan
        if observation is None:
            return
        observation.elapsed_ms = attempt.elapsed_ms
        started = time.perf_counter()
        check = observation.check
        measured = attempt.measured or verdict
        fields: dict[str, Any] = {
            "read_ms": observation.read_ms,
            "planned_before_start": attempt.planned_before_start,
            "saved": False,
        }
        try:
            status = check.schedule_status(measured, verdict)
            selected = _project(check.schedule, measured) if status == Status.PASS else {}
            fields.update(observation.comparison(ctx, judge, status, selected))
            fields["verdict_passed"] = verdict.passed
            fields.update(observation.timing(measured))
            snapshot = observation.next_snapshot(status, selected, verdict)
            write_start = time.perf_counter()
            fields["saved"] = await self.store.commit(observation.reservation, snapshot)
            fields["write_ms"] = _ms(write_start)
        except asyncio.CancelledError:
            await self._abandon(ctx, attempt)
            raise
        except Exception as exc:
            fields["error"] = type(exc).__name__
            await self.store.release(observation.reservation)
        fields["overhead_ms"] = round(observation.overhead_ms + _ms(started), 3)
        self._log(ctx, check, observation.decision, **fields)

    async def _abandon(self, ctx: Context, attempt: Attempt) -> None:
        observation = await attempt.plan
        if not observation:
            return
        previous = observation.inputs.snapshot if attempt.planned_before_start is None else None
        try:
            await self.store.commit(observation.reservation, previous)
        except Exception:
            await self.store.release(observation.reservation)
        self._log(ctx, observation.check, observation.decision, actual_status=Status.UNKNOWN,
                  saved=False, verdict_missing=True)

    def close(self, ctx: Context) -> None:
        for attempt in self.pending.values():
            self._submit(self._abandon(ctx, attempt))
        self.pending.clear()

    async def drain(self) -> None:
        if self.writes:
            await asyncio.gather(*tuple(self.writes))

    @staticmethod
    def _log(ctx: Context, check: ScheduledCheck, decision: Decision, **fields: Any) -> None:
        logger.info(_m("Check schedule", extra={
            "pipeline_id": ctx.pipeline_id, "executor_uuid": ctx.executor.uuid,
            "job_batch_id": ctx.config.job_batch_id, "check_id": check.schedule.measurement_id or check.check_id,
            "action": decision.action, "reason": decision.reason, "observe_only": True,
            "gpu_count": ctx.state.gpu_count, "saved": False, **fields,
        }))
