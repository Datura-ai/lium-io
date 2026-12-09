from __future__ import annotations

from core.config import settings

from ..messages import PidHostRequiredMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .docker_snapshot_read import docker_snapshot, self_container
from .rental_owner import rental_of_this_node


class PidHostRequiredCheck:
    """Fail an unrented executor whose container does not run with `pid: host`.

    Backups read the rental's /proc/<pid> from the executor, which only works in the host PID
    namespace. Reads ``specs.executor_pid_mode`` (docker HostConfig.PidMode of the executor's own
    container), or the typed snapshot's own container under `VALIDATOR_LIUMD_DOCKER`. A missing value
    (old scrape, inspect failed) is unknown and passes. Rented nodes get a warning with the same
    reason and keep their score, so live rentals are never disrupted.
    """

    check_id = "executor.validate.pid_host_required"
    replays_after_session_drop = True
    fatal = True

    async def run(self, ctx: Context) -> CheckResult:
        pid_mode = self._executor_pid_mode(ctx)
        rented = rental_of_this_node(ctx)
        is_rented = rented is not None and len(rented.pods) > 0
        what = {"executor_pid_mode": pid_mode, "is_rented": is_rented}
        if isinstance(pid_mode, str) and pid_mode != "host":
            if is_rented:
                # warn only, in the validator log (not shown to the provider); the score is unchanged so
                # the live rental is not disrupted. The loop notifies rented hosts directly.
                event = render_message(Msg.RENTED_WARNING, ctx=ctx, check_id=self.check_id, what=what)
                return CheckResult(passed=True, event=event)
            return CheckResult(
                passed=False, event=render_message(Msg.MISSING, ctx=ctx, check_id=self.check_id, what=what)
            )
        return CheckResult(passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id, what=what))

    @staticmethod
    def _executor_pid_mode(ctx: Context) -> str | None:
        """HostConfig.PidMode from the typed snapshot's own container, else the cycle's scrape."""
        if settings.VALIDATOR_LIUMD_DOCKER:
            snapshot = docker_snapshot(ctx)
            if snapshot is not None:
                pid_mode = self_container(snapshot).get("pid_mode")
                if isinstance(pid_mode, str):
                    return pid_mode
        return (ctx.state.specs or {}).get("executor_pid_mode")
