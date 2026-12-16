"""Run checks through their schedule: publish a fresh saved measurement, or run live and save a new one."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import fields
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

import redis.exceptions

from core.config import settings
from core.log_message import StructuredLogger
from services.redis_service import create_started_at_key

from .check_schedule import (
    Action,
    CheckSchedule,
    Decision,
    DecisionInput,
    Reason,
    Snapshot,
    SnapshotStore,
)
from .checks.rented_mid_cycle import RENT_MARK_READ_TIMEOUT_SECONDS
from .messages import (
    CheckScheduleMessages,
    LiumdVerifyMessages,
    TenantEnforcementMessages,
    render_message,
)
from .pipeline import Check, CheckResult, Context, ContextState

logger = logging.getLogger(__name__)

RENTAL_STARTED_REASONS = (
    TenantEnforcementMessages.RENTED_SINCE_CYCLE_START.reason,
    LiumdVerifyMessages.ENFORCE_FAILED.reason,
)


@runtime_checkable
class ScheduledCheck(Protocol):
    check_id: str
    schedule: CheckSchedule

    async def run(self, ctx: Context) -> CheckResult: ...

    def updates_from_measurement(self, ctx: Context, measurement: Any) -> dict[str, Any] | None:
        """The updates a pass with this measurement makes to this cycle's context; None when it cannot stand now."""
        ...


def _node_key(ctx: Context) -> str:
    return f"{ctx.miner_hotkey}:{ctx.executor.uuid}"


def _busy(ctx: Context) -> bool:
    rentals = ctx.state.rented_data
    if rentals is None:
        return True
    uuid = ctx.executor.uuid
    rental = rentals.executors.get(uuid)
    return bool(
        ctx.rented or (rental and rental.pods) or rentals.get_filler_container(uuid) or rentals.get_filler_ports(uuid)
    )


async def _pod_created_at(ctx: Context) -> float:
    # A rental that started and ended between cycles leaves only this mark; unreadable counts as none.
    try:
        async with asyncio.timeout(RENT_MARK_READ_TIMEOUT_SECONDS):
            stamp = await ctx.services.redis.get(create_started_at_key(ctx.miner_hotkey, ctx.executor.uuid))
        return float(stamp) if stamp else 0.0
    except (redis.exceptions.RedisError, TimeoutError, ValueError):
        return 0.0


class CheckRunner:
    def __init__(self, store: SnapshotStore):
        self.store = store
        self.log = StructuredLogger(logger)
        # one runner per node run: the mark is read once, not before every scheduled check
        self.pod_created_at: float | None = None

    async def run(self, check: Check, ctx: Context) -> CheckResult:
        if not isinstance(check, ScheduledCheck) or ctx.config.first_pass:
            actual = await check.run(ctx)
            if actual.event.reason_code in RENTAL_STARTED_REASONS:
                self.store.invalidate(_node_key(ctx))
            return actual

        check_id = check.check_id
        node = _node_key(ctx)
        if _busy(ctx):
            self.store.invalidate(node)
            self._log(ctx, check_id, Decision(Action.RUN, Reason.BUSY))
            return await check.run(ctx)

        # one snapshot per node and check; a skip keeps it untouched until its window expires
        key = f"{node}:{check_id}"
        if self.pod_created_at is None:
            self.pod_created_at = await _pod_created_at(ctx)
        invalidated_at = max(self.pod_created_at, self.store.invalidated_at(node))
        if self.store.is_measuring(key):
            self._log(ctx, check_id, Decision(Action.RUN, Reason.IN_PROGRESS))
            return await check.run(ctx)

        with self.store.reserve(key) as previous:
            now = time.time()
            decision = check.schedule.decide(DecisionInput(previous, now, invalidated_at))
            reused = None
            if previous and decision.action == Action.SKIP:
                reused = _result_from_measurement(check, ctx, previous)
                if reused is None:
                    decision = Decision(Action.RUN, Reason.NOT_REUSABLE_THIS_CYCLE)

            if previous and reused:
                age_seconds = int(now - previous.measured_at)
                if settings.CHECK_SCHEDULE_SKIP_ENABLED:
                    self._log(ctx, check_id, decision, age_seconds=age_seconds, skipped=True)
                    return reused
                # observation: the live result is returned and the saved measurement keeps its window
                actual = await check.run(ctx)
                comparison = _compare_reused_with_live(ctx, reused, actual)
                self._log(ctx, check_id, decision, age_seconds=age_seconds, skipped=False, **comparison)
                return actual

            actual = await check.run(ctx)
            if actual.measurement is None:
                self.store.drop(key)
            else:
                self.store.save(key, Snapshot(now, actual.measurement))
            self._log(ctx, check_id, decision, passed=actual.passed, measured=actual.measurement is not None)
            return actual

    def _log(self, ctx: Context, check_id: str, decision: Decision, **fields: Any) -> None:
        # merged, not passed as keywords: a key the run context already carries must not raise
        self.log.info(
            "Check schedule",
            **{
                **ctx.default_extra,
                "pipeline_id": ctx.pipeline_id,
                "check_id": check_id,
                "action": decision.action,
                "reason": decision.reason,
                "gpu_count": ctx.state.gpu_count,
                **fields,
            },
        )


def _result_from_measurement(check: ScheduledCheck, ctx: Context, saved: Snapshot) -> CheckResult | None:
    # the pass a skip returns: the check's updates on this cycle's context, under an event of this cycle
    updates = check.updates_from_measurement(ctx, saved.measurement)
    if updates is None:
        return None
    event = render_message(
        CheckScheduleMessages.MEASUREMENT_REUSED,
        ctx=ctx,
        check_id=check.check_id,
        what={"measured_at": datetime.fromtimestamp(saved.measured_at, UTC).isoformat()},
    )
    return CheckResult(passed=True, event=event, updates=updates)


_ABSENT = object()


def _compare_reused_with_live(ctx: Context, reused: CheckResult, live: CheckResult) -> dict[str, object]:
    # what a skip would have published, against the live run on the same context
    reused_state: ContextState = reused.updates.get("state", ctx.state)
    live_state: ContextState = live.updates.get("state", ctx.state)
    changed = [
        state_field.name
        for state_field in fields(ContextState)
        if state_field.name != "specs"
        and getattr(reused_state, state_field.name) != getattr(live_state, state_field.name)
    ]
    changed += [
        f"specs.{key}"
        for key in reused_state.specs.keys() | live_state.specs.keys()
        if reused_state.specs.get(key, _ABSENT) != live_state.specs.get(key, _ABSENT)
    ]
    return {
        "would_miss_failure": not live.passed,
        "live_measured": live.measurement is not None,
        "changed": sorted(changed),
    }
