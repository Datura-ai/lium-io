"""Run checks through their schedule: publish a fresh saved measurement, or run live and save a new one."""

from __future__ import annotations

import logging
import time
from dataclasses import fields
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from core.config import settings
from core.log_message import StructuredLogger

from .check_schedule import (
    Action,
    CheckSchedule,
    Decision,
    Measurement,
    Snapshot,
    SnapshotStore,
)
from .checks.gpu_fingerprint import split_uuids
from .checks.machine_spec_scrape import MachineSpecScrapeCheck
from .checks.port_connectivity import PortConnectivityCheck, scrape_measured_sysbox_down
from .checks.verifyx import stored_network_ema
from .invalidation import CycleFacts, InvalidationReason, NodeState, invalidation_reason, updated_node_state
from .messages import CheckScheduleMessages, render_message
from .pipeline import Check, CheckResult, Context, ContextState

logger = logging.getLogger(__name__)

@runtime_checkable
class ScheduledCheck(Protocol):
    check_id: str
    schedule: CheckSchedule

    async def run(self, ctx: Context) -> CheckResult: ...

    def updates_from_measurement(self, ctx: Context, measurement: Measurement) -> dict[str, Any]:
        """The updates a pass with this measurement makes to this cycle's context."""
        ...


def _node_key(ctx: Context) -> str:
    return f"{ctx.miner_hotkey}:{ctx.executor.uuid}"


def _node_state_seen_now(ctx: Context, last_seen: NodeState | None, now: float) -> NodeState:
    return updated_node_state(
        last_seen,
        # the scrape may read a card twice or in another order: that is no change of cards
        gpu_uuids=",".join(split_uuids(ctx.state.gpu_uuids or "")),
        port_setup=PortConnectivityCheck.port_setup_fingerprint(ctx),
        boot_id=str((ctx.state.specs or {}).get("boot_id") or ""),
        now=now,
    )


def _cycle_facts(ctx: Context) -> CycleFacts:
    network_ema = stored_network_ema(ctx)
    return CycleFacts(
        sysbox_down=scrape_measured_sysbox_down(ctx.state.specs),
        saved_download_speed=network_ema.ema_verifyx_download_speed if network_ema else None,
    )


class CheckRunner:
    def __init__(self, store: SnapshotStore):
        self.store = store
        self.log = StructuredLogger(logger)

    async def run(self, check: Check, ctx: Context) -> CheckResult:
        if isinstance(check, MachineSpecScrapeCheck):
            scraped = await check.run(ctx)
            if scraped.passed:
                self._remember_node_state(ctx.model_copy(update=scraped.updates))
            return scraped
        if not isinstance(check, ScheduledCheck):
            return await check.run(ctx)

        check_id = check.check_id
        # one snapshot per node and check; a skip keeps it untouched until its window expires
        key = f"{_node_key(ctx)}:{check_id}"
        if ctx.config.first_pass:
            # live with right-sized probes, so nothing is saved; what an earlier cycle saved must not outlive
            # a pass that may have found the node worse, so the next cycle measures it again
            self.store.drop(key)
            return await check.run(ctx)
        previous = self.store.last_snapshot(key)
        now = time.time()
        invalidated = self._invalidation_reason(check, ctx, previous) if previous else None
        reused = self._result_from_measurement(check, ctx, previous) if previous else None
        decision = check.schedule.decide(previous, now, invalidated, reusable=reused is not None)

        # a skip is decided only with both at hand; naming them narrows their types
        if decision.action == Action.SKIP and previous and reused:
            age_seconds = int(now - previous.measured_at)
            if settings.CHECK_SCHEDULE_SKIP_ENABLED:
                self._log(ctx, check_id, decision, age_seconds=age_seconds, skipped=True)
                return reused
            # observation: the live result is returned and the saved measurement keeps its window
            actual = await check.run(ctx)
            comparison = self._comparison_with_live(ctx, check_id, reused, actual)
            self._log(ctx, check_id, decision, age_seconds=age_seconds, skipped=False, **comparison)
            return actual

        # dropped first: a live run that raises or measures nothing leaves no measurement to stand for it
        self.store.drop(key)
        actual = await check.run(ctx)
        if actual.measurement is not None:
            self.store.save(key, Snapshot(now, actual.measurement))
        self._log(ctx, check_id, decision, passed=actual.passed, measured=actual.measurement is not None)
        return actual

    def _remember_node_state(self, ctx: Context) -> None:
        # once a cycle, on the context the scrape has just filled; no later check changes it
        node_key = _node_key(ctx)
        try:
            last_seen = self.store.node_states.get(node_key)
            self.store.node_states[node_key] = _node_state_seen_now(ctx, last_seen, time.time())
        except Exception as exc:  # the schedule's own code never fails the live check
            self.store.node_states.pop(node_key, None)
            self._log_failure(ctx, MachineSpecScrapeCheck.check_id, "remember_node_state", exc)

    def _invalidation_reason(
        self, check: ScheduledCheck, ctx: Context, saved: Snapshot
    ) -> InvalidationReason | None:
        try:
            node = self.store.node_states[_node_key(ctx)]
            return invalidation_reason(check.schedule.invalidate_rule, saved.measured_at, node, _cycle_facts(ctx))
        except Exception as exc:  # the schedule's own code never fails the live check
            self._log_failure(ctx, check.check_id, "invalidation_reason", exc)
            return InvalidationReason.RULE_FAILED

    def _result_from_measurement(self, check: ScheduledCheck, ctx: Context, saved: Snapshot) -> CheckResult | None:
        # The pass a skip returns: the check's updates on this cycle's context, under an event of this cycle.
        # The schedule's own code never fails the check it wraps: a measurement that cannot be published runs live.
        try:
            updates = check.updates_from_measurement(ctx, saved.measurement)
            event = render_message(
                CheckScheduleMessages.MEASUREMENT_REUSED,
                ctx=ctx,
                check_id=check.check_id,
                what={"measured_at": datetime.fromtimestamp(saved.measured_at, UTC).isoformat()},
            )
            return CheckResult(passed=True, event=event, updates=updates)
        except Exception as exc:  # the schedule's own code never fails the live check
            self._log_failure(ctx, check.check_id, "result_from_measurement", exc)
            return None

    def _comparison_with_live(
        self, ctx: Context, check_id: str, reused: CheckResult, live: CheckResult
    ) -> dict[str, object]:
        # the live result is already at hand: a comparison that fails costs only its log fields
        try:
            return _compare_reused_with_live(ctx, reused, live)
        except Exception as exc:  # the schedule's own code never fails the live check
            self._log_failure(ctx, check_id, "comparison_with_live", exc)
            return {}

    def _log_failure(self, ctx: Context, check_id: str, step: str, exc: Exception) -> None:
        self.log.error(
            "Check schedule failed",
            exc_info=True,
            **{
                **ctx.default_extra,
                "pipeline_id": ctx.pipeline_id,
                "check_id": check_id,
                "step": step,
                "error": repr(exc)[:300],
            },
        )

    def _log(self, ctx: Context, check_id: str, decision: Decision, **decision_fields: Any) -> None:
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
                **decision_fields,
            },
        )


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
