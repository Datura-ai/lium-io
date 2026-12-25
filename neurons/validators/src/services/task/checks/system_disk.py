"""A node whose host's system disk fails is not listed.

Docker's root is often on another disk, so DiskHealthCheck reads "ok" while the host's own files answer with I/O errors.
Runs before the scrape, which fails on such a host and ends the cycle. The run ends here with score 0. On a rented node the backend is
told to turn it inactive; the pod runs on. The next clean check brings the node back.
"""

from __future__ import annotations

import re

from ..availability import ReachSource, ReachTarget
from ..host_disk import SYSTEM_DISK_DEVICES
from ..messages import SystemDiskMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .banned_provider import has_live_rental
from .host_read import read_freeing_the_session

READ_TIMEOUT_SECONDS = 15
# recorded only: how many I/O errors of the devices in $dv the kernel log holds
COUNT_KERNEL_IO_ERRORS = (
    '[ -n "$dv" ] && k=$(timeout 5 dmesg -k 2>/dev/null) && echo "kernel_io_errors=$(printf \'%s\\n\' "$k" '
    "| grep -E '(I/O|medium) error' | grep -cwE \"$(echo $dv | tr ' ' '|')\")\""
)
# the error of reading a host file, then the host's mounts of /
READ_COMMAND = (
    "cat /proc/1/root/etc/hosts 2>&1 >/dev/null; grep ' / ' /proc/1/mounts; "
    + SYSTEM_DISK_DEVICES
    + COUNT_KERNEL_IO_ERRORS
)


def system_disk_fault(answer: str) -> str | None:
    if "input/output error" in answer.lower():
        return "io_error"
    mounts = [fields for line in answer.splitlines() if len(fields := line.split()) >= 4 and fields[1] == "/"]
    options = mounts[-1][3].split(",") if mounts else []
    # only a disk the kernel itself turned read-only: some systems mount / read-only on purpose
    if "emergency_ro" in options or {"ro", "errors=remount-ro"} <= set(options):
        return "read_only"
    return None


def kernel_io_errors(answer: str) -> int | None:
    count = re.search(r"^kernel_io_errors=(\d+)$", answer, re.MULTILINE)
    return int(count.group(1)) if count else None


class SystemDiskCheck:
    check_id = "executor.validate.system_disk"
    replays_after_session_drop = True
    fatal = True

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
        answer = str(result.stdout or "")
        what["kernel_io_errors"] = kernel_io_errors(answer)
        fault = system_disk_fault(answer)
        if fault is None:
            return CheckResult(passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id, what=what))
        what.update(
            {"fault": fault, "reach_source": str(ReachSource.VALIDATOR), "reach_target": str(ReachTarget.NODE)}
        )
        event = render_message(Msg.FAILED, ctx=ctx, check_id=self.check_id, what=what)
        updates = {"clear_verified_job_info": True, "clear_verified_job_evidence": {"fault": fault}}
        return CheckResult(passed=False, event=event, updates=updates if has_live_rental(ctx) else {})
