from __future__ import annotations

from incentive.config import BASE_GPU_MAP

from ..messages import GraceHostArchMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .banned_provider import has_live_rental

GRACE_MODULE_GPU_FAMILIES = frozenset({"GB200", "GB300"})


class GraceHostArchCheck:
    """GB200/GB300 are Grace modules, so their host is aarch64. Pure data, before the rented short-circuit.
    Fatal on an idle node and takes it off the market; under a live rental only reported, so the renter's pod is not touched."""

    check_id = "gpu.validate.grace_host_arch"
    fatal = True

    async def run(self, ctx: Context) -> CheckResult:
        gpu_model = ctx.state.gpu_model
        machine_arch = (ctx.state.specs or {}).get("machine_arch")
        what = {"gpu_model": gpu_model, "machine_arch": machine_arch}
        if (
            BASE_GPU_MAP.get(gpu_model) not in GRACE_MODULE_GPU_FAMILIES
            or machine_arch == "aarch64"
        ):
            event = render_message(Msg.OK, ctx=ctx, check_id=self.check_id, what=what)
            return CheckResult(passed=True, event=event)
        if has_live_rental(ctx):
            event = render_message(
                Msg.REJECTED_WHILE_RENTED, ctx=ctx, check_id=self.check_id, what=what
            )
            return CheckResult(passed=True, event=event)
        event = render_message(Msg.REJECTED, ctx=ctx, check_id=self.check_id, what=what)
        return CheckResult(
            passed=False, event=event, updates={"clear_verified_job_info": True}
        )
