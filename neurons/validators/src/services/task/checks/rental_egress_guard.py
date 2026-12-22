"""Running rental containers get the link-local egress drop that custom builds already have.

The rules, their scripts and the host inventory they follow are one source shared with the executor
(``datura.rental_egress``). An executor that advertises ``RENTAL_EGRESS_CAPABILITY`` on ``/version`` applies them
itself, at start, when the rental network is created and when a rental container starts, so they hold after a
reboot and whatever this validator can reach. For it this check only reads them back (it never writes, so it also
runs while host writes wait), and a host that runs a rental network or a legacy rental without the drop gets the
``RENTAL_EGRESS_RULES_MISSING`` availability error: no new rental is placed there, a running one is kept. An
executor that does not advertise it (an older release, or one never read advertising it) gets the rules applied
over SSH as before, so no node is ever hidden for running an older executor. One seen advertising it stays on the
read-back while its ``/version`` cannot be read at the moment, so a brief outage never skips the read.

- Never before a scored step: on a rented node TenantEnforcementCheck runs it in its rented halt
  branch, so only the halt waits for it; on an idle node it runs after ScoreCheck, where a read that finds the
  rules missing is one of the run's events and an older executor's rules are written, and again when the
  pipeline ends (a write for a run that ended before reaching it, so it never waits behind a fatal check).
  A first helper run is bounded by ``HELPER_TIMEOUT_SECONDS``, so it is skipped (and retried next cycle) when
  less than that is left before the executor task is cancelled.
- A confirmed miss stands: the error is reported on every cycle, through unread or skipped ones and runs that end
  early, until a read finds the rules present or nothing left to guard.
- Periodic: at most once per ``APPLY_INTERVAL_SECONDS`` per node, except that rules found missing are read again
  every cycle until they are back, so the availability error stands only while they are missing.
- Fail-open: a host without a DOCKER-USER chain or without iptables, and no confirmed miss, logs a warning and
  validation proceeds; a hardening rule must not take a provider's node out of rotation.

Right before a pod starts on the create and start paths (DAH-6737), ``apply_rental_egress_guard`` applies the rules
over SSH with the pod's own bridge required, whichever executor runs: fail closed, a pod never starts on a bridge
the drop is not confirmed on, nor where the boot copy is not installed. It runs the same shared scripts under the same
host lock and rule generation as the executor, so the two writers converge on one rule set. The pod bridge
reservations that keep a bridge from the reaper until its container references it are here too.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shlex
import time

import redis.exceptions

# The scripts, chains, lock and inventory are datura.rental_egress's, shared with the executor; the names below are
# re-exported for this module's callers and tests.
from datura.rental_egress import (  # noqa: F401
    APPLY_INTERVAL_SECONDS,
    BOOT_AFTER,
    BOOT_DROPIN,
    BOOT_LATE,
    BOOT_LATE_LINE,
    BOOT_SCRIPT,
    BOOT_UNIT,
    BOOT_WAIT_SECONDS,
    CHAINS,
    HELPER_RUN_SECONDS,
    HELPER_TIMEOUT_SECONDS,
    HOST_GENERATION,
    HOST_LOCK,
    HOST_NS,
    INVENTORY_ATTEMPTS,
    LINK_LOCAL_CIDR,
    NO_BOOT_UNIT,
    OLD_CHAINS,
    RENTAL_EGRESS_CAPABILITY,
    RENTAL_NETWORK_NAME,
    STALE_INVENTORY_EXIT,
    InventoryUnknown,
    _helper,
    _reporting_exit,
    apply_rules,
    helper_command,
    legacy_bridge_inventory,
    legacy_network_ids,
    link_local_cleanup_script,
    link_local_drop_script,
    locked_script,
    rental_bridge,
    verify_rules,
)
from datura import rental_egress
from datura.rental_egress import error_of as _error
from services.executor_api_client import ExecutorApiClient, applies_rental_egress
from services.redis_service import REDIS_POOL_WAIT_TIMEOUT_SECONDS
from services.rental_docker_sdk import POD_NETWORK_LABEL, parse_host_ipv4_networks

from core.config import settings
from core.utils import _m, get_extra_info

from ..availability import ReachSource, ReachTarget
from ..messages import RentalEgressGuardMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .rental_owner import rental_of_this_node
from .task_time import task_seconds_left

logger = logging.getLogger(__name__)

# the inspect read and FinalizeCheck after the helper
BUDGET_MARGIN_SECONDS = 30

# A confirmed miss is kept in Redis as well as in memory: a restarted validator's first cycles that read nothing must
# still report it, or the backend clears the stored miss and lists the node with its rules still missing. Cleared only
# by a definite read (rules present, or nothing to guard), never by time: an expiry would let a node whose reads stay
# unreadable (or whose write failed) lose its hold on the next restart. A node that is never checked again keeps one
# small key.
_MISSING_REDIS_PREFIX = "rental_egress_missing"
# each Redis write, inside the guard's own budget: a write that misses is made again by the next check
_REDIS_TIMEOUT_SECONDS = 5
# the read of the stored miss waits as long as the pool does: a wave's burst queues there for a connection, and a read
# cut sooner ends the node's whole run
_REDIS_READ_TIMEOUT_SECONDS = REDIS_POOL_WAIT_TIMEOUT_SECONDS


def _missing_redis_key(key: tuple) -> str:
    return ":".join([_MISSING_REDIS_PREFIX, *(str(part) for part in key)])


async def hold_create_miss(redis_service, key: tuple, read: dict) -> None:
    """A create refused on a confirmed miss: stored as the guard's own, which every guard check reads, so the node's
    next cycle reports the miss and it leaves the rent list (no probe hold, no score penalty) until the executor's own
    rules read back, never cleared by a read right after the validator's write. ``key`` is the guard's (miner hotkey,
    executor uuid, address, SSH port)."""
    try:
        async with asyncio.timeout(_REDIS_TIMEOUT_SECONDS):
            await redis_service.set(_missing_redis_key(key), json.dumps({**read, "create": True}))
    except Exception as exc:  # noqa: BLE001 - the create is refused anyway; the guard's own read finds the miss
        logger.warning(_m("Rental egress guard: create miss not written to Redis", extra={"error": repr(exc)[:300]}))


async def advertised_capabilities(ctx: Context) -> set[str]:
    """``RENTAL_EGRESS_CAPABILITY`` when the executor applies the rules itself (its last readable ``/version`` said
    so), else nothing, which keeps the SSH write path."""
    client = ExecutorApiClient(
        None,
        connect_timeout_s=settings.LOCAL_VERIFY_CONNECT_TIMEOUT_SECONDS,
    )
    return {RENTAL_EGRESS_CAPABILITY} if await applies_rental_egress(client, ctx.executor) else set()


class RentalEgressGuardCheck:
    """Keeps the rental network's link-local egress drop in place, at most once per interval per executor: reads it
    back on an executor that applies it itself, applies it over SSH on one that does not."""

    check_id = "executor.network.rental_egress_guard"
    fatal = False

    def __init__(
        self,
        interval_seconds: int = APPLY_INTERVAL_SECONDS,
        *,
        rented_only: bool = False,
        on_completion: bool | None = None,
        last_run: dict[tuple, float] | None = None,
        missing: dict[tuple, dict] | None = None,
    ) -> None:
        self._interval = interval_seconds
        # rented_only: the instance before TenantEnforcementCheck, rented nodes only. The completion instance runs
        # when the pipeline ends, whichever way, for every node: neither a running rental after a reboot nor the
        # cleanup after the last legacy rental may wait behind a fatal check that ends every cycle early. It reads or
        # writes only when the in-run instance after ScoreCheck (on_completion=False) did not within the interval:
        # that one reads an executor's own rules back and writes an older executor's, so the completion one is the
        # fallback for a run that ended before reaching it (its held miss joins the run's errors in the pipeline).
        self._rented_only = rented_only
        self.on_completion = (not rented_only) if on_completion is None else on_completion
        # shared by every instance so a node is guarded once per interval whichever one it reaches; keyed by
        # the miner and the endpoint too, since two miners can report one UUID for different hosts
        self._last_run: dict[tuple, float] = {} if last_run is None else last_run
        # the last read that found rules missing, per node, shared too: its error stands on every cycle until a
        # definitive read finds them present or nothing to guard; an unread or skipped cycle never clears it
        self._missing: dict[tuple, dict] = {} if missing is None else missing

    def _skip(self, ctx: Context, reason: str) -> CheckResult:
        return CheckResult(
            passed=True,
            event=render_message(Msg.SKIPPED, ctx=ctx, check_id=self.check_id, what={"reason": reason}),
        )

    @staticmethod
    def _redis_timeout(ctx: Context, seconds: float) -> asyncio.Timeout:
        # at least 1 s: a check near the task's deadline still reads the stored miss rather than run without it
        return asyncio.timeout(max(1, min(seconds, task_seconds_left(ctx) - BUDGET_MARGIN_SECONDS)))

    async def _restore_miss(self, ctx: Context, key: tuple) -> None:
        """The stored miss, read on every check: one confirmed before a validator restart, or by a refused create in
        another process. An unread Redis with no miss held here ends the run as the validator's own Redis failure,
        which withholds the cycle's availability: the stored miss may be there, so the cycle never sends a list without
        it. With a miss held here, that one is reported."""
        try:
            async with self._redis_timeout(ctx, _REDIS_READ_TIMEOUT_SECONDS):
                stored = await ctx.services.redis.get(_missing_redis_key(key))
        except Exception as exc:  # noqa: BLE001 - whatever left it unread, the stored miss is not known
            if key in self._missing:
                return
            error = redis.exceptions.TimeoutError if isinstance(exc, TimeoutError) else redis.exceptions.ConnectionError
            raise error("held rental egress miss not read from Redis") from exc
        if stored:
            self._missing[key] = json.loads(stored)

    async def _persist_miss(self, ctx: Context, key: tuple, read: dict) -> None:
        """Written on every check that ends with the miss held, so a write that failed is made by the next check."""
        try:
            async with self._redis_timeout(ctx, _REDIS_TIMEOUT_SECONDS):
                await ctx.services.redis.set(_missing_redis_key(key), json.dumps(read))
        except Exception as exc:  # noqa: BLE001 - held in memory still; the next check writes it again
            logger.warning(_m("Rental egress guard: held miss not written to Redis", extra={"error": repr(exc)[:300]}))

    async def _clear_miss(self, ctx: Context, key: tuple) -> None:
        self._missing.pop(key, None)
        try:
            async with self._redis_timeout(ctx, _REDIS_TIMEOUT_SECONDS):
                await ctx.services.redis.delete(_missing_redis_key(key))
        except Exception as exc:  # noqa: BLE001 - a stale entry is read again and cleared by the next definite read
            logger.warning(_m("Rental egress guard: held miss not cleared in Redis", extra={"error": repr(exc)[:300]}))

    def _not_a_run(self, key: tuple, last: float | None) -> None:
        """Undo this cycle's cadence stamp, so the next cycle tries again."""
        if last is None:
            self._last_run.pop(key, None)
        else:
            self._last_run[key] = last

    async def run(self, ctx: Context) -> CheckResult:
        key = (ctx.miner_hotkey, ctx.executor.uuid, ctx.executor.address, ctx.executor.ssh_port)
        rental = rental_of_this_node(ctx)
        if self._rented_only and not (rental and rental.pods):
            return self._skip(ctx, "guarded at the other position")
        await self._restore_miss(ctx, key)
        result = await self._run(ctx, key)
        held = self._missing.get(key)
        # a confirmed miss stands until cleared, at completion too: a run that ended before the in-run read still
        # carries it (the pipeline adds a completion step's availability error to the run's)
        if held is not None:
            await self._persist_miss(ctx, key, held)
            return self._missing_result(ctx, held)
        return result

    async def _run(self, ctx: Context, key: tuple) -> CheckResult:
        executor_uuid = ctx.executor.uuid
        if task_seconds_left(ctx) < HELPER_TIMEOUT_SECONDS + BUDGET_MARGIN_SECONDS:
            return self._skip(ctx, "not enough task time left")
        now = time.monotonic()
        last = self._last_run.get(key)
        # a confirmed miss is read every cycle until it clears, whatever an unread cycle stamped; by the in-run
        # instance only, so a cycle whose run read it is not read twice at completion
        if last is not None and now - last < self._interval and (self.on_completion or key not in self._missing):
            return self._skip(ctx, "within cadence window")
        # Retry on the next interval whatever happens below, never every cycle.
        self._last_run[key] = now

        reads_only = False
        held_by_create = bool(self._missing.get(key, {}).get("create"))
        try:
            # Every remote call shares one deadline that ends BUDGET_MARGIN_SECONDS before the task is
            # cancelled, so a stalled SSH call can never cost the cycle its validation result.
            async with asyncio.timeout(task_seconds_left(ctx) - BUDGET_MARGIN_SECONDS):
                reads_only = RENTAL_EGRESS_CAPABILITY in await advertised_capabilities(ctx)
                # completion reads too: a run that ended before the in-run guard would otherwise never read
                run = self._runner(ctx)
                guarded, error = await (verify_rules(run) if reads_only else apply_rules(run))
                # 7 Dec 2026: on about 5% of the nodes on executor 1.212 the read came back missing every cycle and
                # hid a node this apply had guarded until then. Until the read says why, a miss is logged and the
                # validator applies as for an older executor.
                if reads_only and error is None and guarded and (
                    guarded["missing"] or [b for b in guarded.get("boot", []) if b != NO_BOOT_UNIT]
                ):
                    logger.warning(
                        _m(
                            "Rental egress guard: rules read back missing, applied from the validator",
                            extra=get_extra_info({"executor_uuid": executor_uuid, "read": guarded}),
                        )
                    )
                    # held from this read on: a repair that fails, errs or runs out of time leaves the miss standing
                    if not held_by_create:
                        self._missing[key] = guarded
                    reads_only = False
                    guarded, error = await apply_rules(run)
                    # a miss a create found after the executor's own write is repaired for the running rentals but
                    # stays held: the executor rewrites them, so only a later read of its own rules clears it
                    if error is None and not held_by_create:
                        # an apply that exits zero clears no held miss: only a clean read back (or nothing to guard) does
                        reads_only = True
                        guarded, error = await verify_rules(run)
                elif not reads_only and held_by_create and error is None and guarded is not None:
                    # an older executor's create miss: its write clears it only once a read finds the rules back
                    reads_only = True
                    guarded, error = await verify_rules(run)
        except InventoryUnknown as exc:
            # Rules stay as they are: an unread host is never taken for an empty one. Not a run.
            self._not_a_run(key, last)
            logger.warning(
                _m(
                    "Rental egress guard: host inventory unknown, rules left as they are",
                    extra=get_extra_info({"executor_uuid": executor_uuid, "error": str(exc)}),
                )
            )
            return self._skip(ctx, "inventory unknown")
        except TimeoutError:
            # Not a run: the next cycle tries again.
            self._not_a_run(key, last)
            return self._skip(ctx, "out of task time")
        except Exception as exc:  # noqa: BLE001 — fail-open, see module docstring
            guarded, error = {}, str(exc)
        if reads_only:
            return await self._read_result(ctx, key, last, guarded, error)
        if guarded is None:
            # No rental network and no legacy rental: nothing to guard; the next interval checks again.
            if error is None:
                await self._clear_miss(ctx, key)
                return self._skip(ctx, "no rental network")
            # A failed cleanup may have left stale rules: not a run, so the next cycle retries.
            self._not_a_run(key, last)
            logger.warning(
                _m(
                    "Rental egress guard: stale rule cleanup failed",
                    extra=get_extra_info({"executor_uuid": executor_uuid, "error": error}),
                )
            )
            return self._skip(ctx, "cleanup failed")

        if error is None and (not_installed := [b for b in guarded.get("boot_restore", []) if b != NO_BOOT_UNIT]):
            # the live rules are written but the boot copy is not: a pre-start read-back refuses every create there,
            # so this apply clears no held miss (the shared apply errs on it only for a pod's own start)
            error = not_installed[0]
        if error is not None:
            logger.warning(
                _m(
                    "Rental egress guard: link-local drop not applied",
                    extra=get_extra_info({"executor_uuid": executor_uuid, "error": error}),
                )
            )
            return CheckResult(
                passed=True,
                event=render_message(Msg.NOT_APPLIED, ctx=ctx, check_id=self.check_id, what={"error": error}),
            )
        if not held_by_create:  # the create's held miss is cleared only by a read
            await self._clear_miss(ctx, key)
        return CheckResult(
            passed=True,
            event=render_message(Msg.APPLIED, ctx=ctx, check_id=self.check_id, what=guarded),
        )

    async def _read_result(
        self, ctx: Context, key: tuple, last: float | None, read: dict | None, error: str | None
    ) -> CheckResult:
        if error is not None:
            # fail-open like a failed apply: the rules could not be read (no DOCKER-USER chain included)
            logger.warning(
                _m(
                    "Rental egress guard: rules not read",
                    extra=get_extra_info({"executor_uuid": ctx.executor.uuid, "error": error}),
                )
            )
            return CheckResult(
                passed=True,
                event=render_message(Msg.NOT_READ, ctx=ctx, check_id=self.check_id, what={"error": error}),
            )
        if read is None:
            await self._clear_miss(ctx, key)
            return self._skip(ctx, "no rental network")
        # a boot copy not in place refuses every create's read-back (read_back_rental_egress): the node is hidden too
        if read["missing"] or [b for b in read.get("boot", []) if b != NO_BOOT_UNIT]:
            # the in-run instance reads again every cycle until they are back (the cadence lets a held miss through);
            # a create's miss stays one
            self._missing[key] = {**read, "create": True} if self._missing.get(key, {}).get("create") else read
            return self._missing_result(ctx, read)
        await self._clear_miss(ctx, key)
        return CheckResult(
            passed=True,
            event=render_message(Msg.PRESENT, ctx=ctx, check_id=self.check_id, what=read),
        )

    def _missing_result(self, ctx: Context, read: dict) -> CheckResult:
        return CheckResult(
            passed=True,
            event=render_message(
                Msg.MISSING,
                ctx=ctx,
                check_id=self.check_id,
                what={**read, "reach_source": str(ReachSource.VALIDATOR), "reach_target": str(ReachTarget.NODE)},
            ),
        )

    @staticmethod
    def _runner(ctx: Context):
        return _ssh_runner(ctx.ssh)


def _ssh_runner(ssh):
    async def run(command: str):
        return await ssh.run(command, check=False)

    return run


async def apply_rental_egress_guard(
    ssh, attempts: int | None = INVENTORY_ATTEMPTS, required_network_id: str | None = None
) -> tuple[dict | None, str | None]:
    """(what was guarded, error); None when there is neither a rental network nor a legacy rental.

    Run on the create and start paths right before a pod starts (DAH-6737), so a pod's own bridge is guarded before
    its first packet, not at the next periodic run. The pre-start path passes ``attempts=None`` (concurrent guards on
    one host always settle; its caller's timeout is the bound) and the pod's bridge as ``required_network_id``: an
    error unless it resolved to a bridge in the applied rules and the boot copy is installed (``apply_rules``)."""
    return await apply_rules(_ssh_runner(ssh), attempts=attempts, required_network_id=required_network_id)


async def read_back_rental_egress(ssh, required_network_id: str) -> tuple[dict | None, str | None]:
    """DAH-6855: the pre-start check on an executor that writes its own rules: nothing is written, the rules are read
    back. (what was read, error): an error unless the pod's bridge resolved and no rental bridge lacks its rules."""
    found, error = await rental_egress.verify_rules(_ssh_runner(ssh), required_network_id=required_network_id)
    if error is None and found is None:
        error = f"the pod's bridge {required_network_id[:12]} is not in the read rules"
    if error is None and found["missing"]:
        error = f"rental egress rules missing on {', '.join(found['missing'])}"
    # Docker restarts a started pod at boot on its own (unless-stopped), past this check: as apply_rules
    if error is None and (not_installed := [b for b in found.get("boot", []) if b != rental_egress.NO_BOOT_UNIT]):
        error = not_installed[0]
    return found, error


# a reservation its holder stopped renewing (its validator process restarted) expires after this, so its bridge is
# reaped once no container references it; a live holder renews it every BRIDGE_RESERVATION_RENEW_SECONDS
BRIDGE_RESERVATION_TTL_MINUTES = 10
BRIDGE_RESERVATION_RENEW_SECONDS = 60


def _reservations_dir() -> str:
    # read at call time, next to the shared host lock wherever it is
    return rental_egress.HOST_LOCK.rsplit("/", 1)[0] + "/bridges"


def _reservation(network: str, token: str) -> str:
    return f"{shlex.quote(_reservations_dir())}/{shlex.quote(f'{network}.{token}')}"


def reserve_pod_bridge_script(network: str, token: str) -> str:
    """Under the host lock (DAH-6737): reserve the pod bridge ``network`` for this holder, then remove every other pod
    bridge that no holder reserves and no container references, checked right before its removal. Every validator
    process reserves through this one host lock, so a bridge is never removed between a holder's reservation (taken
    before it is ensured) and its container's reference to it, whichever process holds it."""
    d = shlex.quote(_reservations_dir())
    return (
        f"mkdir -p {d} && : > {_reservation(network, token)} || {{ echo 'bridge not reserved' >&2; exit 4; }}; "
        # a failed cleanup never blocks the create: unread expired reservations only keep their bridges longer
        f"find {d} -type f -mmin +{BRIDGE_RESERVATION_TTL_MINUTES} -exec rm -f {{}} + || "
        "echo 'bridge not removed: expired reservations not read'; "
        f"for ID in $($HOST_NS docker network ls -q --no-trunc --filter label={POD_NETWORK_LABEL}=pod); do "
        "N=$($HOST_NS docker network inspect -f '{{.Name}}' \"$ID\") || continue; "
        f'case "$N" in {RENTAL_NETWORK_NAME}-*) ;; *) continue ;; esac; '
        f'ls {d}/"$N".* >/dev/null 2>&1 && continue; '
        # a created container holds its network by ID (our creates) or by name, started or not
        'U=$($HOST_NS docker ps -aq --filter network="$ID" --filter network="$N") || continue; [ -z "$U" ] || continue; '
        '$HOST_NS docker network rm "$ID" >/dev/null 2>&1 || echo "bridge not removed: $N"; '
        "done; exit 0"
    )


def release_pod_bridge_script(network: str, token: str) -> str:
    return f"rm -f {_reservation(network, token)}"


def renew_pod_bridge_script(network: str, token: str) -> str:
    return f"touch {_reservation(network, token)}"


async def reserve_pod_bridge(ssh, network: str, token: str) -> None:
    result = await ssh.run(_helper(reserve_pod_bridge_script(network, token)), check=False)
    if result.exit_status != 0:
        raise InventoryUnknown(_error(result) or "pod bridge not reserved")
    if left := [line for line in (result.stdout or "").splitlines() if line.startswith("bridge not removed")]:
        logger.warning(_m("Rental egress guard: an ended rental's bridge was not removed", extra={"bridges": left}))


async def read_host_ipv4_networks(ssh) -> list[str]:
    """Every IPv4 route of the host's own namespace, all tables, and its resolvers; unread routes refuse the /28
    fallback with the helper's error.

    The SSH session is the executor container's, whose network namespace is its own: only the helper reaches the host's."""
    script = (
        "$HOST_NS ip -4 route show table all && "
        "{ $HOST_NS cat /etc/resolv.conf /run/systemd/resolve/resolv.conf 2>/dev/null; true; }"
    )
    result = await ssh.run(_helper(script), check=False)
    if result.exit_status != 0:
        raise InventoryUnknown(f"host routes not read: {_error(result) or 'no output'}")
    return parse_host_ipv4_networks(str(result.stdout or ""))


async def release_pod_bridge(ssh, network: str, token: str) -> None:
    result = await ssh.run(_helper(release_pod_bridge_script(network, token)), check=False)
    if result.exit_status != 0:
        raise InventoryUnknown(_error(result) or "pod bridge not released")


async def renew_pod_bridge(ssh, network: str, token: str) -> None:
    result = await ssh.run(_helper(renew_pod_bridge_script(network, token)), check=False)
    if result.exit_status != 0:
        raise InventoryUnknown(_error(result) or "pod bridge reservation not renewed")
