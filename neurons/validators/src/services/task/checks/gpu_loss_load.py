from __future__ import annotations

import logging
from typing import Any

from core.utils import _m, get_extra_info

from ..messages import PostRentalGpuRecheckMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .gpu_fault_probe import GpuFaultProbeCheck
from .post_rental_gpu_recheck import GPU_LOSS_LOAD_SECONDS, load_that_fits
from .rented_mid_cycle import renter_pod_created_since_cycle_start

logger = logging.getLogger(__name__)


class GpuLossLoadCheck:
    """DAH-8759: with GPU_LOSS_LOAD_ENFORCE_ENABLED off, one cycle's load on every card of a node that just passed its
    recheck after a GPU dropout. Only logged: how often a card fails it is not known yet. After every scored check: it
    takes the task time that is left, and RentalProbeCheck needs 270 to 360 s of it."""

    check_id = "gpu.validate.gpu_loss_load"
    replays_after_session_drop = False
    fatal = False

    async def run(self, ctx: Context) -> CheckResult:
        what = await self._measure(ctx) if ctx.state.gpu_loss_load_due else {"skipped": "not due"}
        if ctx.state.gpu_loss_load_due:
            logger.info(_m("GPU_LOSS_LOAD_MEASURED", extra=get_extra_info({**ctx.default_extra, **what})))
        return CheckResult(
            passed=True, event=render_message(Msg.LOAD_MEASURED, ctx=ctx, check_id=self.check_id, what=what)
        )

    @staticmethod
    async def _measure(ctx: Context) -> dict[str, Any]:
        seconds = load_that_fits(ctx, GPU_LOSS_LOAD_SECONDS)
        if not seconds:
            return {"skipped": "no time left"}
        # the recheck before it passes no node rented at cycle start, so only a create since then counts
        if await renter_pod_created_since_cycle_start(ctx, unread="unknown"):
            return {"skipped": "rented"}
        try:
            probe = await GpuFaultProbeCheck(is_post_rental_recheck=True, heat_seconds=seconds).run(ctx)
        except Exception as exc:  # noqa: BLE001 — only a measurement: the cycle's verdict stands
            return {"seconds": seconds, "error": str(exc)}
        return {"seconds": seconds, "reason": probe.event.reason_code, **probe.event.what_we_saw}
