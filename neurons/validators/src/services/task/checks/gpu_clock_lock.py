"""DAH-4663: a renter's GPU clock lock left behind on an idle node is reset here or takes the node out of listing.

A lock record (``gpu_clock_lock:<uuid>``) never expires: it goes only once an ``-rgc`` succeeded, and while it
stays every create on that GPU is refused (docker_service). Without this check a GPU whose reset keeps failing
would stay listed but unrentable. On a node that is not rented (after TenantEnforcementCheck), a record that
names no live pod of this executor and is older than the backend snapshot's lag is retried with ``-rgc``; a GPU
still locked after that fails the node (fatal, score 0) until a later cycle's reset succeeds.

DAH-8763: the lock of a running PEARL filler (a GPU without a settable power limit) is kept, and set again when the
card runs above it: a host reboot drops the lock while docker restarts the filler.
"""

from __future__ import annotations

import json
import logging
import time

from services.const import FILLER_CONTAINER_PREFIX
from services.gpu_clocks import CLOCK_LOCK_KEY_PREFIX, relock_filler_gpu, reset_leftover_clock_locks

from core.utils import _m, get_extra_info

from ..messages import GpuClockLockMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context

logger = logging.getLogger(__name__)

# A pod rented since the cycle's backend snapshot may already hold a lock; same lag as the filler power caps.
STALE_LOCK_GRACE_SECONDS = 30 * 60
# Stable log line for a Loki alert (as nvidia_devices.py's kernel_gpu_verdict lines).
STUCK_LOCK_LOG_MSG = "gpu_clock_lock: stuck lock record, GPU unrentable until its clock reset succeeds"


class GpuClockLockCheck:
    check_id = "gpu.validate.clock_lock"
    fatal = True

    async def run(self, ctx: Context) -> CheckResult:
        clocks = {d["uuid"]: d.get("graphics_speed") for d in ctx.state.gpu_details or [] if d.get("uuid")}
        rented_data = ctx.state.rented_data
        rented = rented_data.executors.get(ctx.executor.uuid) if rented_data else None
        live_pods = {pod.pod_id for pod in rented.pods} if rented else set()
        # a filler has no pod in `executors`
        filler_names = rented_data.get_filler_containers(ctx.executor.uuid) if rented_data else []
        fillers = {name.removeprefix(FILLER_CONTAINER_PREFIX) for name in filler_names}
        stale: dict[str, str] = {}
        try:
            for uuid, clock in clocks.items():
                raw = await ctx.services.redis.get(f"{CLOCK_LOCK_KEY_PREFIX}{uuid}")
                if not isinstance(raw, (str, bytes)):
                    continue
                record = json.loads(raw)
                if record.get("pod_id") in fillers:
                    if clock and clock > record["max_mhz"]:
                        await relock_filler_gpu(ctx.runner, ctx.services.redis, uuid, raw)
                elif record.get("pod_id") not in live_pods and time.time() - record.get("locked_at", 0) >= STALE_LOCK_GRACE_SECONDS:
                    stale[uuid] = raw
        except Exception:
            stale = {}  # Redis down: the create path still refuses a recorded GPU; judged next cycle
        if not stale:
            return CheckResult(passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id))

        # only a record still the one read here is reset: a renter's lock since then is theirs (review F-83)
        still_locked = await reset_leftover_clock_locks(ctx.runner, ctx.services.redis, list(stale), expected=stale)
        what = {"stale_gpu_uuids": list(stale), "still_locked_gpu_uuids": still_locked}
        if not still_locked:
            return CheckResult(passed=True, event=render_message(Msg.RESET, ctx=ctx, check_id=self.check_id, what=what))
        logger.error(_m(STUCK_LOCK_LOG_MSG, extra=get_extra_info({**ctx.default_extra, **what})))
        return CheckResult(
            passed=False,
            event=render_message(Msg.STUCK, ctx=ctx, check_id=self.check_id, what=what),
            updates={"score": 0.0, "job_score": 0.0, "score_warning": " WARNING: GPU clocks could not be reset"},
        )
