"""DAH-4709: a node inside its provider maintenance window fails PROVIDER_MAINTENANCE (score 0).

A node is in its window when the cycle's backend snapshot lists it in maintenance_executor_ids,
the same gate that zeroes its incentive. The cycle runs about one cycle behind its job_batch_id
label, so the label is not compared with the window: a window the provider finished before the
snapshot no longer applies. Verification is kept: the node is not re-verified after the window.
A rented node is judged inside TenantEnforcementCheck, after its pod states are read; this
check fails an idle node before any probe runs on a machine the provider is working on.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from protocol.vc_protocol.compute_requests import MaintenanceWindow

from ..messages import ProviderMaintenanceMessages as Msg, render_message
from ..pipeline import CheckResult, Context
from .rental_owner import listed_under_another_miner, rental_of_this_node

JOB_BATCH_ID_FORMAT = "%Y-%m-%d %H:%M:%S"


def _utc(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def cycle_started_at(job_batch_id: str | None) -> datetime:
    """The cycle start, read from job_batch_id as the settlement does; the clock when it does not parse."""
    try:
        return datetime.strptime(job_batch_id or "", JOB_BATCH_ID_FORMAT).replace(tzinfo=UTC)
    except ValueError:
        return datetime.now(UTC)


def _node_anchoring_every_card(ctx: Context) -> str | None:
    """The node of this miner whose anchor holds every card listed here (this one, once anchored), else None."""
    holders = set((ctx.gpu_anchor_holders_seen or {}).values())
    hotkey, _, executor_id = ((holders.pop() if len(holders) == 1 else None) or "").rpartition(":")
    return executor_id if hotkey == ctx.miner_hotkey else None


def maintenance_window_at_cycle_start(ctx: Context) -> MaintenanceWindow | None:
    """The executor's maintenance window when it was running at the cycle's snapshot, else None. It is read under
    the reported UUID, unless another miner's node is listed there, and under the node the cards are anchored to."""
    rented_data = ctx.state.rented_data
    if not rented_data:
        return None
    for executor_id in (str(ctx.executor.uuid), _node_anchoring_every_card(ctx)):
        if executor_id in rented_data.maintenance_executor_ids and not listed_under_another_miner(
            rented_data, executor_id, ctx.miner_hotkey
        ):
            return rented_data.maintenance_windows_by_executor.get(executor_id)
    return None


def maintenance_failure(
    ctx: Context,
    check_id: str,
    window: MaintenanceWindow,
    extra: dict[str, Any] | None = None,
    **updates: Any,
) -> CheckResult:
    # no clear_verified_job_info: the node keeps its verification through the window
    event = render_message(
        Msg.IN_WINDOW,
        ctx=ctx,
        check_id=check_id,
        what={
            "executor_uuid": ctx.executor.uuid,
            "cycle_started_at": cycle_started_at(ctx.config.job_batch_id).isoformat(),
            "starting_at": _utc(window.starting_at).isoformat(),
            "expiring_at": _utc(window.expiring_at).isoformat(),
        },
        extra=extra,
    )
    return CheckResult(passed=False, event=event, updates=updates)


class ProviderMaintenanceCheck:
    """Fail an idle node inside its maintenance window before VerifyX, the registry pull, the
    download-speed probe and the rental probe; a node with a rental passes to TenantEnforcementCheck."""

    check_id = "executor.validate.provider_maintenance"
    replays_after_session_drop = True
    fatal = True

    async def run(self, ctx: Context) -> CheckResult:
        window = maintenance_window_at_cycle_start(ctx)
        rented_executor = rental_of_this_node(ctx) if window else None
        if window is None or (rented_executor and rented_executor.pods):
            event = render_message(
                Msg.NONE, ctx=ctx, check_id=self.check_id, what={"executor_uuid": ctx.executor.uuid}
            )
            return CheckResult(passed=True, event=event)
        return maintenance_failure(ctx, self.check_id, window)
