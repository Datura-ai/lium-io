from __future__ import annotations

from ..messages import PidHostRequiredMessages as Msg
from ..messages import MessageTemplate, render_message
from ..pipeline import CheckResult, Context
from .rental_owner import rental_of_this_node


def pid_host_message(pid_mode: object, is_rented: bool) -> tuple[MessageTemplate, bool]:
    if isinstance(pid_mode, str) and pid_mode != "host":
        return (Msg.RENTED_WARNING, True) if is_rented else (Msg.MISSING, False)
    return Msg.OK, True


class PidHostRequiredCheck:
    """Fail an unrented executor whose container does not run with `pid: host`.

    Backups read the rental's /proc/<pid> from the executor, which only works in the host PID
    namespace. Reads ``specs.executor_pid_mode`` (docker HostConfig.PidMode of the executor's own
    container). A missing value (old scrape, inspect failed) is unknown and passes. Rented nodes
    get a warning with the same reason and keep their score, so live rentals are never disrupted.
    """

    check_id = "executor.validate.pid_host_required"
    replays_after_session_drop = True
    fatal = True

    async def run(self, ctx: Context) -> CheckResult:
        pid_mode = (ctx.state.specs or {}).get("executor_pid_mode")
        rented = rental_of_this_node(ctx)
        is_rented = rented is not None and len(rented.pods) > 0
        what = {"executor_pid_mode": pid_mode, "is_rented": is_rented}
        template, passed = pid_host_message(pid_mode, is_rented)
        return CheckResult(passed=passed, event=render_message(template, ctx=ctx, check_id=self.check_id, what=what))
