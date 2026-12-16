"""Run checks through their schedule: decide from the saved snapshot, run live, compare and save."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import redis.exceptions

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
    Status,
)
from .checks.rented_mid_cycle import RENT_MARK_READ_TIMEOUT_SECONDS
from .messages import (
    LiumdVerifyMessages,
    TenantEnforcementMessages,
)
from .pipeline import Check, CheckResult, Context

logger = logging.getLogger(__name__)

RENTAL_STARTED_REASONS = (
    TenantEnforcementMessages.RENTED_SINCE_CYCLE_START.reason,
    LiumdVerifyMessages.ENFORCE_FAILED.reason,
)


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
    def __init__(self, store: SnapshotStore, observe_only: bool = True):
        self.store = store
        self.observe_only = observe_only
        self.log = StructuredLogger(logger)
        # one runner per node run: the mark is read once, not before every scheduled check
        self.pod_created_at: float | None = None

    async def run(self, check: Check, ctx: Context) -> CheckResult:
        schedule: CheckSchedule | None = getattr(check, "schedule", None)
        configuration = schedule.configuration(ctx) if schedule and not ctx.config.first_pass else None
        if schedule is None or configuration is None:
            actual = await check.run(ctx)
            if actual.event.reason_code in RENTAL_STARTED_REASONS:
                self.store.invalidate(_node_key(ctx))
            return actual

        check_id = schedule.measurement_id or check.check_id
        if _busy(ctx):
            self.store.invalidate(_node_key(ctx))
            self._log(ctx, check_id, Decision(Action.RUN, Reason.BUSY))
            return await check.run(ctx)

        return await self.run_scheduled(check, schedule, check_id, configuration, ctx)

    async def run_scheduled(
        self, check: Check, schedule: CheckSchedule, check_id: str, configuration: tuple, ctx: Context
    ) -> CheckResult:
        # one snapshot per node and check; a skip keeps it untouched until its window expires
        node = _node_key(ctx)
        key = f"{node}:{check_id}"
        if self.pod_created_at is None:
            self.pod_created_at = await _pod_created_at(ctx)
        invalidated_at = max(self.pod_created_at, self.store.invalidated_at(node))
        if self.store.is_measuring(key):
            self._log(ctx, check_id, Decision(Action.RUN, Reason.IN_PROGRESS))
            return await check.run(ctx)

        with self.store.reserve(key) as previous:
            inputs = DecisionInput(previous, time.time(), configuration, invalidated_at)
            decision = schedule.decide(inputs)

            reused = previous if decision.action == Action.SKIP else None
            if reused and not self.observe_only:
                self._log(ctx, check_id, decision)
                return reused.restore(ctx, check_id)

            actual = await check.run(ctx)
            status = schedule.status(ctx, actual)

            if reused:
                # A skip follows only a saved pass, so the live status alone says whether it was right.
                comparison = {} if status == Status.UNKNOWN else {
                    "match": status == Status.PASS,
                    "would_miss_failure": status == Status.FAIL,
                }
                age_seconds = int(inputs.now - reused.measured_at)
                self._log(ctx, check_id, decision, actual_status=status, age_seconds=age_seconds, **comparison)
            else:
                # Only a pass is ever restored: after a fail or unknown the next run measures again.
                updates = schedule.updates(actual) if status == Status.PASS else {}
                self.store.save(key, Snapshot.from_result(inputs, status, updates))
                self._log(ctx, check_id, decision, actual_status=status)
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
