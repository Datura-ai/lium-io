"""A host read that frees the host's only SSH session (MaxSessions=1) when it hangs.

The runner's timeout cancels the wait but leaves the channel open, so on a host with one session the retry and every
later check of the cycle could not open theirs. This read closes the channel on a timeout, as the create's own host
reads do (docker_service `_run_closing_channel_on_timeout`).
"""

from __future__ import annotations

import asyncssh

from ..messages import TenantEnforcementMessages, render_message
from ..pipeline import CheckResult, Context
from ..runner import NO_EXIT_STATUS


async def read_freeing_the_session(
    ctx: Context, command: str, timeout: float, check_id: str, what: dict
) -> asyncssh.SSHCompletedProcess | CheckResult | None:
    """The host's answer; None when the read said nothing (`what["read_error"]` says why); or the fatal transport
    result when the channel's close could not be confirmed, since no later check could open one."""
    from services.docker_service import (  # docker_service imports this package
        ChannelOpenUnanswered,
        SshSessionMayStillBeTakenError,
        _run_closing_channel_on_timeout,
    )

    # a transient miss is read once more on the freed channel, as the runner's retryable read did
    for _ in range(2):
        try:
            result = await _run_closing_channel_on_timeout(ctx.ssh, command, timeout)
        except SshSessionMayStillBeTakenError as exc:
            what["transport_error"] = str(exc)
            event = render_message(
                TenantEnforcementMessages.EXECUTOR_TRANSPORT_UNREACHABLE, ctx=ctx, check_id=check_id, what=what
            )
            return CheckResult(
                passed=False, event=event, fatal=True, channel_open_stalled=isinstance(exc, ChannelOpenUnanswered)
            )
        except (asyncssh.Error, TimeoutError, OSError) as exc:
            what["read_error"] = type(exc).__name__
            continue
        except Exception as exc:  # noqa: BLE001 - says nothing about the host; never aborts the cycle
            what["read_error"] = type(exc).__name__
            return None
        if result.exit_status is not None:
            what.pop("read_error", None)
            return result
        what["read_error"] = NO_EXIT_STATUS
    return None
