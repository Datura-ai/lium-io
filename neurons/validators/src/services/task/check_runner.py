"""Run checks through their schedule: decide from the saved snapshot, run live, compare and save."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from typing import Any

import orjson
import redis.exceptions

from core.utils import _m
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
    except (redis.exceptions.RedisError, TimeoutError):
        return 0.0
    return float(stamp) if stamp else 0.0


class CheckRunner:
    def __init__(self, store: SnapshotStore, observe_only: bool = True):
        self.store = store
        self.observe_only = observe_only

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

        fingerprint = hashlib.sha256(orjson.dumps(configuration)).hexdigest()
        return await self.run_scheduled(check, schedule, check_id, fingerprint, ctx)

    async def run_scheduled(
        self, check: Check, schedule: CheckSchedule, check_id: str, configuration: str, ctx: Context
    ) -> CheckResult:
        # one snapshot per node and check; a skip keeps it untouched until its window expires
        node = _node_key(ctx)
        pod_created_at = await _pod_created_at(ctx)
        with self.store.reserve(f"{node}:{check_id}", node, pod_created_at) as reservation:
            if reservation is None:
                self._log(ctx, check_id, Decision(Action.RUN, Reason.IN_PROGRESS))
                return await check.run(ctx)

            previous = reservation.previous
            inputs = DecisionInput(previous, time.time(), configuration, reservation.invalidated_at)
            decision = schedule.decide(inputs)

            if decision.action == Action.SKIP:
                cached = previous.restore(ctx, check_id)
                if not self.observe_only:
                    self._log(ctx, check_id, decision)
                    return cached

            actual = await check.run(ctx)
            status = schedule.status(ctx, actual)

            if decision.action == Action.SKIP:
                comparison = self.compare(ctx, schedule, cached, status)
                age_seconds = int(inputs.now - previous.measured_at)
                self._log(ctx, check_id, decision, actual_status=status, age_seconds=age_seconds, **comparison)
            else:
                # Only a pass is ever restored: after a fail or unknown the next run measures again.
                updates = schedule.updates(actual) if status == Status.PASS else {}
                self.store.save(reservation, Snapshot.from_result(inputs, status, updates))
                self._log(ctx, check_id, decision, actual_status=status)
            return actual

    @staticmethod
    def compare(ctx: Context, schedule: CheckSchedule, cached: CheckResult, status: Status) -> dict[str, Any]:
        cached_status = schedule.status(ctx, cached)
        fields: dict[str, Any] = {"cached_status": cached_status}
        if Status.UNKNOWN not in (cached_status, status):
            fields["match"] = status == cached_status
            fields["would_miss_failure"] = cached_status == Status.PASS and status == Status.FAIL
        return fields

    def _log(self, ctx: Context, check_id: str, decision: Decision, **fields: Any) -> None:
        logger.info(
            _m(
                "Check schedule",
                extra={
                    "pipeline_id": ctx.pipeline_id,
                    "executor_uuid": ctx.executor.uuid,
                    "job_batch_id": ctx.config.job_batch_id,
                    "check_id": check_id,
                    "action": decision.action,
                    "reason": decision.reason,
                    "observe_only": self.observe_only,
                    "gpu_count": ctx.state.gpu_count,
                    **fields,
                },
            )
        )
