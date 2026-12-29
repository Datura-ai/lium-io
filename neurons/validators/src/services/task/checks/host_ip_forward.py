"""A node whose host has IPv4 forwarding off is not listed.

With net.ipv4.ip_forward=0 Docker still starts a container but gives it a network that reaches nothing ("WARNING: IPv4
forwarding is disabled. Networking will not work."). No check read it, so such a node passed every cycle, was listed,
and its renter's create failed at a later step that needs the network (4 Dec 2026, node 8f80896d: the Jupyter install
failed and the renter was told their image lacked pip). This reads the host's own setting.

Only an answer the host gave decides: a read that fails or prints anything but 0 or 1 passes, and nothing is read
when the executor does not share the host PID namespace (PID 1 would be its own container). A failure is an
availability error, never fatal, as in RentalNetworkCheck: the node is hidden and new rentals on it are refused, the
cycle runs on to ScoreCheck, and a rental already on it runs on. The rental probe skips its create, which would get no
network either.
"""

from __future__ import annotations

from dataclasses import replace

import asyncssh

from ..availability import ReachSource, ReachTarget
from ..messages import HostIpForwardMessages as Msg
from ..messages import TenantEnforcementMessages, render_message
from ..pipeline import CheckResult, Context
from ..runner import NO_EXIT_STATUS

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
        # PID 1 is the host's init only when the executor shares the host PID namespace; otherwise nsenter -t 1
        # enters the executor container's own namespace and reads its copy, not the host's
        if (ctx.state.specs or {}).get("executor_pid_mode") != "host":
            what["read_error"] = "executor not in the host PID namespace"
            return CheckResult(passed=True, event=render_message(Msg.NOT_READ, ctx=ctx, check_id=self.check_id, what=what))
        from services.docker_service import (  # docker_service imports this package
            ChannelOpenUnanswered,
            SshSessionMayStillBeTakenError,
            _run_closing_channel_on_timeout,
        )

        # a read that times out closes its channel, so the host's only SSH session (MaxSessions=1) is free for the
        # checks after this one; a transient miss is read once more on the freed channel (as HostPidMaxCheck does)
        result = None
        for _ in range(2):
            try:
                result = await _run_closing_channel_on_timeout(ctx.ssh, READ_COMMAND, READ_TIMEOUT_SECONDS)
            except SshSessionMayStillBeTakenError as exc:
                # no later check could open a channel: the run ends on the transport, as on a dropped session
                what["transport_error"] = str(exc)
                event = render_message(
                    TenantEnforcementMessages.EXECUTOR_TRANSPORT_UNREACHABLE, ctx=ctx, check_id=self.check_id, what=what
                )
                return CheckResult(
                    passed=False, event=event, fatal=True, channel_open_stalled=isinstance(exc, ChannelOpenUnanswered)
                )
            except (asyncssh.Error, TimeoutError, OSError) as exc:
                result = None
                what["read_error"] = type(exc).__name__
                continue
            except Exception as exc:  # noqa: BLE001 - says nothing about the host's setting; never aborts the cycle
                result = None
                what["read_error"] = type(exc).__name__
                break
            if result.exit_status is not None:
                break
            what["read_error"] = NO_EXIT_STATUS
        answer = (str(result.stdout or "")).strip() if result is not None and result.exit_status == 0 else None
        if answer not in ("0", "1"):
            if result is not None and result.exit_status is not None:
                what["read_error"] = f"exit {result.exit_status}"
            return CheckResult(passed=True, event=render_message(Msg.NOT_READ, ctx=ctx, check_id=self.check_id, what=what))
        what.pop("read_error", None)
        what["ip_forward"] = int(answer)
        if answer == "1":
            return CheckResult(passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id, what=what))
        what.update({"reach_source": str(ReachSource.VALIDATOR), "reach_target": str(ReachTarget.NODE)})
        event = render_message(Msg.DISABLED, ctx=ctx, check_id=self.check_id, what=what)
        # rental_network_usable gates the rental probe's create, which would get no network here either
        return CheckResult(passed=False, event=event, updates={"state": replace(ctx.state, rental_network_usable=False)})
