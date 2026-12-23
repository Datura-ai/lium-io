"""A node whose lium-rentals network the rental create refuses is not listed.

The rental create runs a pod only on a lium-rentals network that is a bridge with inter-container traffic off
(rental_docker_sdk `_require_icc_off`) and refuses every rental on one that is not. No check read that network's
options, so such a node passed every cycle, was listed, failed its renter's create, was paused and listed again by the
next clean cycle. This inspects the same network and judges it with the create's own rule (`rental_network_isolated`).

A host without the network passes: the create makes it with the right options. Absence counts only on Docker's own
not-found answer; a daemon failure can also print `[]` and exit 1. Only a read decides: a refused network is recorded,
and every cycle whose read times out or fails keeps the node hidden until a read finds the network isolated or absent.
The last read this process made decides before the Redis record (a clean read whose record delete failed is not
overruled by it). A failure is an availability error, never fatal: the node is hidden and new rentals on it are refused, while the
cycle runs on to ScoreCheck, so the node keeps its score and a rental already on it runs on. The rental probe reads
`rental_network_usable` and skips its create, which the create would refuse on this network.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import replace

from services.rental_docker_sdk import RENTAL_NETWORK_NAME, rental_network_isolated

from core.config import settings

from ..availability import ReachSource, ReachTarget
from ..messages import RentalNetworkMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .host_read import read_freeing_the_session

READ_TIMEOUT_SECONDS = 15
INSPECT_COMMAND = f"/usr/bin/docker network inspect {RENTAL_NETWORK_NAME}"
UNUSABLE_KEY_PREFIX = "rental_network_unusable"
UNUSABLE_TTL_SECONDS = 30 * 24 * 3600
# the daemon's answer for a missing network: "network <name> not found" (current) or "No such network: <name>" (older)
NOT_FOUND = re.compile(
    rf"network {re.escape(RENTAL_NETWORK_NAME)} not found|no such network: {re.escape(RENTAL_NETWORK_NAME)}", re.I
)

logger = logging.getLogger(__name__)

# What this process last read of each node's network (refusal key -> unusable). It decides an unreadable cycle before
# Redis does, so a clean read whose record delete failed is not overruled by that stale record.
# shortcut: in-process only, so after a validator restart the Redis record alone decides until the next read.
_LAST_READ_UNUSABLE: dict[str, bool] = {}
# When the read that last decided each node's record started (time.monotonic), and the lock ordering the writes.
# shortcut: in-process only; a dry run writes no record, so the live validator is the record's only writer.
_LAST_READ_STARTED: dict[str, float] = {}
_RECORD_LOCKS: dict[str, asyncio.Lock] = {}


def inspected_network(exit_code: int, stdout: str, stderr: str = "") -> tuple[dict | None, bool]:
    """(the network, read): no network with read=True when the host has none; read=False when the answer says nothing."""
    if exit_code != 0:
        return None, bool(NOT_FOUND.search(stderr or ""))
    try:
        answer = json.loads(stdout or "null")
    except ValueError:
        return None, False
    if isinstance(answer, list) and len(answer) == 1 and isinstance(answer[0], dict):
        return answer[0], True
    return None, False


class RentalNetworkCheck:
    check_id = "executor.validate.rental_network"
    replays_after_session_drop = True
    fatal = False

    async def run(self, ctx: Context) -> CheckResult:
        what: dict = {"executor_uuid": ctx.executor.uuid}
        if ctx.runner is None:
            return CheckResult(passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id, what=what))
        # executor uuids are unique only within a miner
        key = f"{UNUSABLE_KEY_PREFIX}:{ctx.miner_hotkey}:{ctx.executor.uuid}"
        read_started = time.monotonic()
        # a hung inspect closes its channel, so the host's only SSH session (MaxSessions=1) is free for the next check
        result = await read_freeing_the_session(ctx, INSPECT_COMMAND, READ_TIMEOUT_SECONDS, self.check_id, what)
        if isinstance(result, CheckResult):
            return result
        network, read = (None, False) if result is None else inspected_network(
            result.exit_status, result.stdout, result.stderr
        )
        if not read:
            what.setdefault("read_error", f"exit {result.exit_status}" if result is not None else "no answer")
            held = _LAST_READ_UNUSABLE.get(key)
            if held is None:
                try:
                    held = bool(await ctx.services.redis.get(key))
                except Exception:
                    # shortcut: with Redis down the last refusal is unknown, so this cycle proceeds; the create's own
                    # inspect still refuses the rental
                    logger.warning("rental network refusal record unavailable", exc_info=True, extra=ctx.default_extra)
                    held = False
            if not held:
                return CheckResult(
                    passed=True, event=render_message(Msg.NOT_READ, ctx=ctx, check_id=self.check_id, what=what)
                )
            what["held_from_last_read"] = True
            return self._unusable(ctx, what).model_copy(update={"held_from_last_read": True})
        if network is None or rental_network_isolated(network):
            await self._record(ctx, key, unusable=False, read_started=read_started)
            what["present"] = network is not None
            return CheckResult(passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id, what=what))
        await self._record(ctx, key, unusable=True, read_started=read_started)
        what.update({"driver": network.get("Driver"), "options": network.get("Options") or {}})
        return self._unusable(ctx, what)

    @staticmethod
    async def _record(ctx: Context, key: str, unusable: bool, read_started: float) -> None:
        # A dry run shares Redis and this process with the live validator, so it reads the record and writes none.
        if settings.DRY_RUN:
            return
        # overlapping cycles read one node: a read that started before the recorded one is older news and changes
        # nothing, so an older clean read cannot delete a newer refusal (the lock keeps check and write together)
        async with _RECORD_LOCKS.setdefault(key, asyncio.Lock()):
            if read_started < _LAST_READ_STARTED.get(key, float("-inf")):
                return
            _LAST_READ_STARTED[key] = read_started
            _LAST_READ_UNUSABLE[key] = unusable
            try:
                if unusable:
                    await ctx.services.redis.set(key, "1", ex=UNUSABLE_TTL_SECONDS)
                else:
                    await ctx.services.redis.delete(key)
            except Exception:
                message = (
                    "rental network refusal not recorded" if unusable else "rental network refusal record not cleared"
                )
                logger.warning(message, exc_info=True, extra=ctx.default_extra)

    def _unusable(self, ctx: Context, what: dict) -> CheckResult:
        what.update({"reach_source": str(ReachSource.VALIDATOR), "reach_target": str(ReachTarget.NODE)})
        event = render_message(Msg.UNUSABLE, ctx=ctx, check_id=self.check_id, what=what)
        return CheckResult(passed=False, event=event, updates={"state": replace(ctx.state, rental_network_usable=False)})
