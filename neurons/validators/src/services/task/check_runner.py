"""Exercise the scheduling path while the pipeline still consumes every live result."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections.abc import Coroutine
from dataclasses import dataclass, field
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
    Snapshot,
    SnapshotStore,
    Status,
)
from .messages import (
    LiumdVerifyMessages,
    TenantEnforcementMessages,
)
from .pipeline import Check, CheckResult, Context

logger = logging.getLogger(__name__)


class ScheduledCheck(Check, Protocol):
    schedule: CheckSchedule


def _node_key(ctx: Context) -> str:
    return f"schedule:v1:{ctx.miner_hotkey}:{ctx.executor.uuid}"


def _busy(ctx: Context) -> bool:
    rentals = ctx.state.rented_data
    if rentals is None:
        return True
    uuid = ctx.executor.uuid
    rental = rentals.executors.get(uuid)
    return bool(
        ctx.rented or (rental and rental.pods) or rentals.get_filler_container(uuid) or rentals.get_filler_ports(uuid)
    )


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)


@dataclass
class LiveCheck:
    # The pipeline owns execution. Only the observer waits on its verdict.
    verdict_id: str | None
    verdict: asyncio.Future[CheckResult | None] = field(default_factory=asyncio.Future)
    started: bool = False
    measured: CheckResult | None = None
    elapsed_ms: float | None = None

    def record(self, actual: CheckResult, elapsed_ms: float) -> None:
        # A port probe needs the count verdict unless it stopped the pipeline.
        if self.verdict.done():
            return
        if self.measured is None:
            self.measured, self.elapsed_ms = actual, elapsed_ms
            if self.verdict_id and not (actual.fatal or actual.halt):
                return
        self.verdict.set_result(actual)


_background: set[asyncio.Task] = set()


class CheckRunner:
    def __init__(self, store: SnapshotStore):
        self.store = store
        self.pending: dict[str, LiveCheck] = {}
        self.tasks: set[asyncio.Task] = set()

    async def run(self, check: Check, ctx: Context) -> CheckResult:
        # Stamp the joint transport before it starts either probe.
        started = time.perf_counter()
        for target in self.prepare(check, ctx):
            target.started = True

        live = self.pending.pop(check.check_id, None)
        try:
            actual = await check.run(ctx)
        except BaseException:
            if live and not live.verdict.done():
                live.verdict.set_result(None)
            raise

        if live:
            live.record(actual, _ms(started))
        elif actual.event.reason_code in (
            TenantEnforcementMessages.RENTED_SINCE_CYCLE_START.reason,
            LiumdVerifyMessages.ENFORCE_FAILED.reason,
        ):
            self._submit(self._invalidate(ctx))
        return actual

    async def observe(self, check: ScheduledCheck, ctx: Context, live: LiveCheck) -> None:
        # A simulated skip keeps the original measurement until its window expires.
        schedule = check.schedule
        node = _node_key(ctx)
        check_id = schedule.measurement_id or check.check_id
        created = create_started_at_key(ctx.miner_hotkey, ctx.executor.uuid)
        decision = None
        fields: dict[str, Any] = {"saved": False}
        try:
            if _busy(ctx):
                decision = Decision(Action.RUN, Reason.BUSY)
                await self.store.invalidate(node)
                return
            identity = schedule.configuration(ctx)
            if identity is None:
                return
            configuration = hashlib.sha256(orjson.dumps(identity)).hexdigest()
            started = time.perf_counter()
            async with self.store.reserve(f"{node}:{check_id}", node, created) as reservation:
                fields["read_ms"] = _ms(started)
                if reservation is None:
                    decision = Decision(Action.SKIP, Reason.IN_PROGRESS)
                    return
                snapshot = reservation.previous
                inputs = DecisionInput(snapshot, time.time(), configuration, reservation.invalidated_at)
                decision = schedule.decide(inputs)
                cached = snapshot.restore(ctx, check_id) if snapshot and decision.action == Action.SKIP else None
                fields["planned_before_start"] = not live.started
                planning_ms = _ms(started)

                verdict = await live.verdict
                if verdict is None or live.measured is None:
                    fields.update(verdict_missing=True, actual_status=Status.UNKNOWN)
                    await self.store.commit(reservation, snapshot if not live.started else None)
                    return

                started = time.perf_counter()
                actual = Snapshot.from_result(inputs, schedule, live.measured, verdict)
                fields.update(self.comparison(ctx, schedule, inputs, cached, actual))
                fields.update(self.timing(schedule, live.measured, live.elapsed_ms))
                fields["verdict_passed"] = verdict.passed
                updated = schedule.snapshot_to_save(inputs, actual, verdict, decision)
                write_start = time.perf_counter()
                fields["saved"] = await self.store.commit(reservation, updated)
                fields["write_ms"] = _ms(write_start)
                fields["overhead_ms"] = round(planning_ms + _ms(started), 3)
        except Exception as exc:
            decision = decision or Decision(Action.RUN, Reason.UNAVAILABLE)
            fields["error"] = type(exc).__name__
        finally:
            if decision:
                self._log(ctx, check, decision, **fields)

    @staticmethod
    def comparison(
        ctx: Context,
        schedule: CheckSchedule,
        inputs: DecisionInput,
        cached: CheckResult | None,
        actual: Snapshot,
    ) -> dict[str, Any]:
        status = actual.status
        fields: dict[str, Any] = {"actual_status": status}
        previous = inputs.snapshot
        if previous:
            fields["age_seconds"] = int(inputs.now - previous.measured_at)
        if not cached or status == Status.UNKNOWN:
            return fields
        cached_status = schedule.cached_status(ctx, cached)
        if schedule.verdict_check_id:
            fields["updates_match"] = schedule.updates(cached) == actual.updates if actual.updates else None
        fields["cached_status"] = cached_status
        if cached_status != Status.UNKNOWN:
            fields["match"] = status == cached_status
            fields["would_miss_failure"] = cached_status == Status.PASS and status == Status.FAIL
        return fields

    @staticmethod
    def timing(
        schedule: CheckSchedule, measured: CheckResult, elapsed_ms: float | None
    ) -> dict[str, float | bool | None]:
        # The consuming check does not time a probe already completed by liumd.
        precomputed = measured.event.what_we_saw.get("transport") == "liumd"
        duration = None if precomputed else elapsed_ms
        if schedule.measurement_id:
            proof = measured.all_cards
            duration = round(proof.elapsed_seconds * 1000, 3) if proof else None
        return {"precomputed": precomputed, "check_duration_ms": duration}

    def _submit(self, operation: Coroutine[Any, Any, None]) -> None:
        task = asyncio.create_task(operation)
        self.tasks.add(task)
        _background.add(task)
        task.add_done_callback(self.tasks.discard)
        task.add_done_callback(_background.discard)

    def prepare(self, check: Check, ctx: Context) -> list[LiveCheck]:
        # Start the read one step ahead. A slow Redis must never consume a live check's budget.
        if ctx.config.first_pass:
            return []
        targets = getattr(check, "schedule_targets", ()) or (check,)
        for target in targets:
            schedule = getattr(target, "schedule", None)
            if not isinstance(schedule, CheckSchedule) or target.check_id in self.pending:
                continue
            live = LiveCheck(schedule.verdict_check_id)
            self.pending[target.check_id] = live
            if live.verdict_id:
                self.pending[live.verdict_id] = live
            self._submit(self.observe(cast(ScheduledCheck, target), ctx, live))
        return [self.pending[target.check_id] for target in targets if target.check_id in self.pending]

    async def _invalidate(self, ctx: Context) -> None:
        try:
            await self.store.invalidate(_node_key(ctx))
        except Exception as exc:
            logger.warning(
                _m(
                    "Schedule invalidation failed",
                    extra={
                        "pipeline_id": ctx.pipeline_id,
                        "error": type(exc).__name__,
                    },
                )
            )

    def close(self) -> None:
        for live in self.pending.values():
            if not live.verdict.done():
                live.verdict.set_result(None)
        self.pending.clear()

    async def drain(self) -> None:
        if self.tasks:
            await asyncio.gather(*tuple(self.tasks))

    @staticmethod
    def _log(ctx: Context, check: ScheduledCheck, decision: Decision, **fields: Any) -> None:
        logger.info(
            _m(
                "Check schedule",
                extra={
                    "pipeline_id": ctx.pipeline_id,
                    "executor_uuid": ctx.executor.uuid,
                    "job_batch_id": ctx.config.job_batch_id,
                    "check_id": check.schedule.measurement_id or check.check_id,
                    "action": decision.action,
                    "reason": decision.reason,
                    "observe_only": True,
                    "gpu_count": ctx.state.gpu_count,
                    "saved": False,
                    **fields,
                },
            )
        )
