"""A node whose host's system disk fails is not listed.

Docker's root is often on another disk, so DiskHealthCheck reads "ok" while the host's own files answer with I/O errors.
Runs before the scrape, which fails on such a host and ends the cycle. An idle node scores 0; a running rental is kept and checked on.
"""

from __future__ import annotations

from ..availability import ReachSource, ReachTarget
from ..messages import SystemDiskMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .banned_provider import has_live_rental
from .host_read import read_freeing_the_session

READ_TIMEOUT_SECONDS = 15
# the error of reading a host file, then the host's mounts of /
READ_COMMAND = "cat /proc/1/root/etc/hosts 2>&1 >/dev/null; grep ' / ' /proc/1/mounts"


def system_disk_fault(answer: str) -> str | None:
    if "input/output error" in answer.lower():
        return "io_error"
    mounts = [fields for line in answer.splitlines() if len(fields := line.split()) >= 4 and fields[1] == "/"]
    options = mounts[-1][3].split(",") if mounts else []
    # only a disk the kernel itself turned read-only: some systems mount / read-only on purpose
    if "emergency_ro" in options or {"ro", "errors=remount-ro"} <= set(options):
        return "read_only"
    return None


class SystemDiskCheck:
    check_id = "executor.validate.system_disk"
    replays_after_session_drop = True
    fatal = False

    async def run(self, ctx: Context) -> CheckResult:
        what: dict = {"executor_uuid": ctx.executor.uuid}
        if ctx.runner is None:
            return CheckResult(passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id, what=what))
        result = await read_freeing_the_session(ctx, READ_COMMAND, READ_TIMEOUT_SECONDS, self.check_id, what)
        if isinstance(result, CheckResult):
            return result
        if result is None:
            return CheckResult(
                passed=True, event=render_message(Msg.NOT_READ, ctx=ctx, check_id=self.check_id, what=what)
            )
        fault = system_disk_fault(str(result.stdout or ""))
        if fault is None:
            return CheckResult(passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id, what=what))
        what.update(
            {"fault": fault, "reach_source": str(ReachSource.VALIDATOR), "reach_target": str(ReachTarget.NODE)}
        )
        event = render_message(Msg.FAILED, ctx=ctx, check_id=self.check_id, what=what)
        return CheckResult(passed=False, event=event, fatal=not has_live_rental(ctx))
