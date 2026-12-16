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
rental. With the record itself unreadable the cycle is withheld (the validator's own Redis failure): nothing relists. The last read this process made decides before the Redis record (a clean read whose record delete failed is
not overruled by it). Like NodeAccountCheck's refusal, a failure is an availability error: the backend hides the node
and refuses new rentals on its free GPUs, while a rental already on it runs on (not fatal there, score unchanged).
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid

import redis.exceptions
from services.host_pid_max import READ_HOST_PID_MAX_COMMAND, parse_host_pid_max, pid_max_refused

from core.config import settings

from ..availability import ReachSource, ReachTarget
from ..messages import HostPidMaxMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .banned_provider import has_live_rental
from .host_read import read_freeing_the_session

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


def _canonical_id(value: str) -> str:
    # one record per machine: a miner resending the uuid in another case or form must not find no refusal
    # (lio#2626 canonicalizes it where the miner's answer is parsed; this key does not rely on that)
    try:
        return str(uuid.UUID(value))
    except (ValueError, TypeError, AttributeError):
        return value


class HostPidMaxCheck:
    check_id = "executor.validate.host_pid_max"
    replays_after_session_drop = True
    fatal = True

    async def run(self, ctx: Context) -> CheckResult:
        if settings.RENTAL_PIDS_LIMIT_PER_CPU <= 0 or ctx.runner is None:
            # the create sets no pids limit then, so it reads nothing and refuses nothing
            return CheckResult(passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id))
        what: dict = {"executor_uuid": ctx.executor.uuid}
        # the create's own read: a read that times out closes its channel, so the host's only SSH session
        # (MaxSessions=1) is free for the checks after this one
        read_started = time.monotonic()
        result = await read_freeing_the_session(ctx, READ_HOST_PID_MAX_COMMAND, READ_TIMEOUT_SECONDS, self.check_id, what)
        if isinstance(result, CheckResult):
            return result
        # executor uuids are unique only within a miner
        key = f"{UNUSABLE_KEY_PREFIX}:{ctx.miner_hotkey}:{_canonical_id(ctx.executor.uuid)}"
        if result is None:
            held = _LAST_READ_UNUSABLE.get(key)
            if held is None:
                try:
                    held = bool(await ctx.services.redis.get(key))
                except Exception as exc:  # noqa: BLE001 - whatever left it unread, the last refusal is not known
                    # no reading and no record: the run ends as the validator's own Redis failure, which withholds the
                    # cycle, so a refused node stays hidden and a listed one stays listed
                    raise redis.exceptions.ConnectionError("host pid_max refusal record not read from Redis") from exc
            if not held:
                return CheckResult(
                    passed=True, event=render_message(Msg.NOT_READ, ctx=ctx, check_id=self.check_id, what=what)
                )
            what["held_from_last_read"] = True
            return self._unusable(ctx, what).model_copy(update={"held_from_last_read": True})
        host_pid_max, why = parse_host_pid_max(result.exit_status, result.stdout)
        what["host_pid_max"] = host_pid_max
        unusable = pid_max_refused(host_pid_max)
        if not await self._record(ctx, key, unusable=unusable, read_started=read_started):
            # a newer read already decided this node, so its verdict stands for this cycle too
            what["superseded_by_newer_read"] = True
            unusable = _LAST_READ_UNUSABLE[key]
            if unusable:
                what["held_from_last_read"] = True
        elif unusable:
            what["why"] = why or f"below {settings.RENTAL_PIDS_LIMIT_HOST_MARGIN} reserved for the host"
        if unusable:
            return self._unusable(ctx, what)
        return CheckResult(passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id, what=what))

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
