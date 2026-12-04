"""A node whose host has IPv4 forwarding off is not listed.

With net.ipv4.ip_forward=0 Docker still starts a container but gives it a network that reaches nothing ("WARNING: IPv4
forwarding is disabled. Networking will not work."). No check read it, so such a node passed every cycle, was listed,
and its renter's create failed at a later step that needs the network (4 Dec 2026, node 8f80896d: the Jupyter install
failed and the renter was told their image lacked pip). This reads the host's own setting.

Only an answer the host gave decides: a read that fails or prints anything but 0 or 1 passes. A failure is an
availability error, never fatal, as in RentalNetworkCheck: the node is hidden and new rentals on it are refused, the
cycle runs on to ScoreCheck, and a rental already on it runs on. The rental probe skips its create, which would get no
network either.
"""

from __future__ import annotations

from dataclasses import replace

from ..availability import ReachSource, ReachTarget
from ..messages import HostIpForwardMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context

READ_TIMEOUT_SECONDS = 15
# The executor container has its own network namespace, whose ip_forward is a copy taken at its start; rental pods are
# routed by the host's namespace, so the read runs there (as machine_scrape's egress trace does). No container fallback.
READ_COMMAND = "nsenter -t 1 -n cat /proc/sys/net/ipv4/ip_forward"


class HostIpForwardCheck:
    check_id = "executor.validate.host_ip_forward"
    replays_after_session_drop = True
    fatal = False

    async def run(self, ctx: Context) -> CheckResult:
        what: dict = {"executor_uuid": ctx.executor.uuid}
        if ctx.runner is None:
            return CheckResult(passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id, what=what))
        result = await ctx.runner.run(READ_COMMAND, timeout=READ_TIMEOUT_SECONDS, retryable=True)
        answer = (result.stdout or "").strip() if result.error_type is None and result.exit_code == 0 else None
        if answer not in ("0", "1"):
            what["read_error"] = result.error_type or f"exit {result.exit_code}"
            return CheckResult(passed=True, event=render_message(Msg.NOT_READ, ctx=ctx, check_id=self.check_id, what=what))
        what["ip_forward"] = int(answer)
        if answer == "1":
            return CheckResult(passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id, what=what))
        what.update({"reach_source": str(ReachSource.VALIDATOR), "reach_target": str(ReachTarget.NODE)})
        event = render_message(Msg.DISABLED, ctx=ctx, check_id=self.check_id, what=what)
        # rental_network_usable gates the rental probe's create, which would get no network here either
        return CheckResult(passed=False, event=event, updates={"state": replace(ctx.state, rental_network_usable=False)})
