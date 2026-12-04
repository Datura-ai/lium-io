"""DAH-7041: a node whose host answers an unusable kernel.pid_max is not listed.

The rental create reads the host's kernel.pid_max before anything else and refuses the rental when it is unusable
(docker_service `HOST_READ_PID_MAX_STEP`): without a safe pids limit a tenant fork bomb starves the host's sshd and
dockerd. No other check read it, so such a node passed every cycle, was listed, failed its renter's create, was paused
by the backend and listed again by the next clean cycle (24 Nov 2026, Portal node 0e25f768: "unparsable output").
This reads the same file with the same parser and threshold (services/host_pid_max.py).

Only an answer the host gave decides: a read that timed out or closed without an exit status says nothing about the
host's setting. A refusal is recorded, and every cycle whose read gets no answer keeps the node hidden until a read
finds a usable value (as RentalNetworkCheck does): an unread cycle that passed listed a refused node again until the
next answered read hid it. With no refusal on record an unread cycle passes; the create's own read still refuses that
rental. The last read this process made decides before the Redis record (a clean read whose record delete failed is
not overruled by it). Like NodeAccountCheck's refusal, a failure is an availability error: the backend hides the node
and refuses new rentals on its free GPUs, while a rental already on it runs on (not fatal there, score unchanged).
"""

from __future__ import annotations

import asyncio
import logging
import time

import asyncssh
from services.host_pid_max import READ_HOST_PID_MAX_COMMAND, parse_host_pid_max, pid_max_refused

from core.config import settings

from ..availability import ReachSource, ReachTarget
from ..messages import HostPidMaxMessages as Msg
from ..messages import TenantEnforcementMessages, render_message
from ..pipeline import CheckResult, Context
from ..runner import NO_EXIT_STATUS
from .banned_provider import has_live_rental

# the create's own bound on this read (docker_service _HOST_READ_TIMEOUT_SECONDS)
READ_TIMEOUT_SECONDS = 15
UNUSABLE_KEY_PREFIX = "host_pid_max_unusable"
UNUSABLE_TTL_SECONDS = 30 * 24 * 3600

logger = logging.getLogger(__name__)

# What this process last read of each node (refusal key -> unusable); it decides an unread cycle before Redis does.
# shortcut: in-process only, so after a validator restart the Redis record alone decides until the next read.
_LAST_READ_UNUSABLE: dict[str, bool] = {}
# When the read that last decided each node's record started (time.monotonic), and the lock ordering the writes.
# shortcut: in-process only; a dry run writes no record, so the live validator is the record's only writer.
_LAST_READ_STARTED: dict[str, float] = {}
_RECORD_LOCKS: dict[str, asyncio.Lock] = {}


class HostPidMaxCheck:
    check_id = "executor.validate.host_pid_max"
    replays_after_session_drop = True
    fatal = True

    async def run(self, ctx: Context) -> CheckResult:
        if settings.RENTAL_PIDS_LIMIT_PER_CPU <= 0 or ctx.runner is None:
            # the create sets no pids limit then, so it reads nothing and refuses nothing
            return CheckResult(passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id))
        from services.docker_service import (  # docker_service imports this package
            SshSessionMayStillBeTakenError,
            _run_closing_channel_on_timeout,
        )

        what: dict = {"executor_uuid": ctx.executor.uuid}
        # the create's own read: a read that times out closes its channel, so the host's only SSH session
        # (MaxSessions=1) is free for the checks after this one
        result = None
        read_started = time.monotonic()
        # a transient miss is read once more on the freed channel, as the runner's retryable read did
        for _ in range(2):
            try:
                result = await _run_closing_channel_on_timeout(
                    ctx.ssh, READ_HOST_PID_MAX_COMMAND, READ_TIMEOUT_SECONDS
                )
            except SshSessionMayStillBeTakenError as exc:
                # no later check could open a channel: the run ends on the transport, as on a dropped session
                what["transport_error"] = str(exc)
                event = render_message(
                    TenantEnforcementMessages.EXECUTOR_TRANSPORT_UNREACHABLE, ctx=ctx, check_id=self.check_id, what=what
                )
                return CheckResult(passed=False, event=event, fatal=True)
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
        # executor uuids are unique only within a miner
        key = f"{UNUSABLE_KEY_PREFIX}:{ctx.miner_hotkey}:{ctx.executor.uuid}"
        if result is None or result.exit_status is None:
            held = _LAST_READ_UNUSABLE.get(key)
            if held is None:
                try:
                    held = bool(await ctx.services.redis.get(key))
                except Exception:
                    # shortcut: with Redis down the last refusal is unknown, so this cycle proceeds; the create's own
                    # read still refuses the rental
                    logger.warning("host pid_max refusal record unavailable", exc_info=True, extra=ctx.default_extra)
                    held = False
            if not held:
                return CheckResult(
                    passed=True, event=render_message(Msg.NOT_READ, ctx=ctx, check_id=self.check_id, what=what)
                )
            what["held_from_last_read"] = True
            return self._unusable(ctx, what).model_copy(update={"held_from_last_read": True})
        what.pop("read_error", None)
        host_pid_max, why = parse_host_pid_max(result.exit_status, result.stdout)
        what["host_pid_max"] = host_pid_max
        unusable = pid_max_refused(host_pid_max)
        if not await self._record(ctx, key, unusable=unusable, read_started=read_started):
            # a newer read already decided this node, so its verdict stands for this cycle too
            what["superseded_by_newer_read"] = True
            if _LAST_READ_UNUSABLE[key]:
                what["held_from_last_read"] = True
                return self._unusable(ctx, what)
            return CheckResult(passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id, what=what))
        if not unusable:
            return CheckResult(passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id, what=what))
        what["why"] = why or f"below {settings.RENTAL_PIDS_LIMIT_HOST_MARGIN} reserved for the host"
        return self._unusable(ctx, what)

    @staticmethod
    async def _record(ctx: Context, key: str, unusable: bool, read_started: float) -> bool:
        """Record this read's answer; False when a read that started later already decided the node."""
        # A dry run shares Redis and this process with the live validator, so it reads the record and writes none.
        if settings.DRY_RUN:
            return True
        # the newest read wins: a read that started before the recorded one changes nothing when it finishes later
        # (the lock keeps the check and the write together)
        async with _RECORD_LOCKS.setdefault(key, asyncio.Lock()):
            if read_started < _LAST_READ_STARTED.get(key, float("-inf")):
                return False
            _LAST_READ_STARTED[key] = read_started
            _LAST_READ_UNUSABLE[key] = unusable
            try:
                if unusable:
                    await ctx.services.redis.set(key, "1", ex=UNUSABLE_TTL_SECONDS)
                else:
                    await ctx.services.redis.delete(key)
            except Exception:
                message = "host pid_max refusal not recorded" if unusable else "host pid_max refusal record not cleared"
                logger.warning(message, exc_info=True, extra=ctx.default_extra)
        return True

    def _unusable(self, ctx: Context, what: dict) -> CheckResult:
        what.update({"reach_source": str(ReachSource.VALIDATOR), "reach_target": str(ReachTarget.NODE)})
        event = render_message(Msg.UNUSABLE, ctx=ctx, check_id=self.check_id, what=what)
        return CheckResult(passed=False, event=event, fatal=not has_live_rental(ctx))
