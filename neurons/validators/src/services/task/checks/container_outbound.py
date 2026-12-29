"""Every cycle, can a container on this node reach the internet at all.

The rental probe's egress step (outbound_internet.py) reads it only when a probe rental runs, and the throughput
checks only once per interval, so an outage between two of their readings went unseen. This check runs the same
egress probe every cycle in a throwaway container of ours (never inside a customer's container) on each running pod's
own network (on an idle node, a fresh bridge made the way a new rental's own one is made from ``lium-rentals``), and
fails the node under the same NO_OUTBOUND_INTERNET reason and flag, as an availability error that hides it from new
rentals. A probe that had to run on another network (the pod's network missing, or no bridge could be made) is logged
and judges nothing.

A network fails when it reaches none of OUTBOUND_TARGETS. That is a failed reading only when the validator itself
reaches a target and the fleet comparison does not show many nodes failing at once (then no verdict for anyone, and an
error log alerts us). Failures are counted per network: READINGS_BEFORE_VERDICT failed readings in a row on the same
network fail the node in the cycle that reads that network failing: an idle node fails the cycle; a rented node gets
RentedThroughputCheck's failure (score 0) and its rental runs on. A pod inherits the idle bridge's count only within
STREAK_GAP_SECONDS of the last idle failure. A probe that cannot start or a cycle whose command returns no probe
output (a dropped session) keeps each network's count and judges nothing.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shlex
import time
from typing import Any

from core.config import settings
from core.docker_utils import ALPINE_HELPER_IMAGE
from core.utils import _m, get_extra_info
from services.rental_docker_sdk import (
    RENTAL_NETWORK_MTU_OPTION,
    RENTAL_NETWORK_NAME,
    RENTAL_NETWORK_OPTIONS,
    rental_network_for,
)

from ..availability import ReachSource, ReachTarget
from ..messages import ContainerOutboundMessages as Msg
from ..messages import OutboundInternetMessages, render_message
from ..models import AVAILABILITY_CATEGORY
from ..pipeline import CheckResult, Context
from .container_download_speed import (
    ENSURE_RENTAL_NETWORK,
    FLEET_WINDOW_SECONDS,
    _docker_flags,
    _fleet_reads_slow,
    validator_reaches,
)
from .outbound_internet import EGRESS_NETWORK_MARKER, egress_probe_script, parse_egress_networks
from .rental_owner import rental_of_this_node
from .rented_gpu_drop import POD_STATUS_RUNNING
from .rented_mid_cycle import renter_pod_created_since_cycle_start
from .stale_container_cleanup import pod_id_of_container
from .task_time import task_seconds_left

logger = logging.getLogger(__name__)

# Three CDNs a renter's first minutes depend on, each run by a different provider (Fastly, AWS, Cloudflare)
OUTBOUND_TARGETS: tuple[tuple[str, str, str], ...] = (
    ("pypi", "pypi.org", "https://pypi.org/robots.txt"),
    ("hf", "huggingface.co", "https://huggingface.co/robots.txt"),
    ("cf", "www.cloudflare.com", "https://www.cloudflare.com/cdn-cgi/trace"),
)
# one probe container, start to removal: the three fetches with their grace and a slow container start
PROBE_TIMEOUT_SECONDS = 45
READINGS_BEFORE_VERDICT = 2
# a lone failed reading older than this (the node was not read in between) starts no streak
STREAK_GAP_SECONDS = 3600
FLEET_KEY = "container_outbound"
_REDIS_PREFIX = "container_outbound"
_REDIS_TTL_SECONDS = 7 * 24 * 3600
# readings whose save failed, by Redis key: newer than the stored ones, so a pass is never forgotten.
# shortcut: a validator restart before the next save loses them, as it does any reading not saved
_UNSAVED: dict[str, dict[str, Any]] = {}
# cycle time kept for the checks after this one and the Redis save
_RESERVE_SECONDS = 30
_PROBE_SCRIPT = egress_probe_script(OUTBOUND_TARGETS)
# the idle probe's own throwaway bridge: not a rental's label, so the egress guard and the bridge reaper never take it
_PROBE_BRIDGE_LABEL = "io.lium.purpose=outbound-probe"
_RENTED_IMPACT = "Score set to 0 and the node hidden from new rentals until a reading passes; the rental runs on"
_IDLE_IMPACT = "Verification failed; the node is hidden and takes no new rental until a reading passes"


def _prospective_bridge(i: int) -> str:
    """Shell that makes a throwaway bridge the way a new rental's own one is made (rental_docker_sdk's
    _ensure_rental_network_sync: ICC off, the lium-rentals template's MTU), so an idle node is read on what its next
    rental gets, never on the template, which carries no rental. As on the rental path, a missing template is created
    first, so the probe bridge takes the subnet a rental's own bridge would, not the template's. Leftovers of a dropped
    session are removed first (a bridge still in use refuses removal). Sets $net to it and names the reading
    lium-rentals; a template still missing after its create, or a bridge that cannot be made, leaves the default
    bridge, a reading that judges nothing."""
    options = _docker_flags("-o", RENTAL_NETWORK_OPTIONS)
    mtu_format = shlex.quote('{{index .Options "' + RENTAL_NETWORK_MTU_OPTION + '"}}')
    return (
        f"/usr/bin/docker network ls -q --filter label={_PROBE_BRIDGE_LABEL} | xargs -r /usr/bin/docker network rm "
        f">/dev/null 2>&1; pnet=lium-outbound-net-$$-{i}; "
        f"{ENSURE_RENTAL_NETWORK}; net=bridge; shown=bridge; "
        # only once the template exists: a probe bridge beside a missing one could take the template's subnet
        f"if mtu=$(/usr/bin/docker network inspect -f {mtu_format} {RENTAL_NETWORK_NAME} 2>/dev/null); then "
        "case \"$mtu\" in ''|*[!0-9]*) mtu=;; esac; "
        f"/usr/bin/docker network create --driver bridge {options} "
        f"${{mtu:+-o {RENTAL_NETWORK_MTU_OPTION}=$mtu}} --label {_PROBE_BRIDGE_LABEL} \"$pnet\" >/dev/null 2>&1 "
        f"&& {{ net=$pnet; shown={RENTAL_NETWORK_NAME}; }}; fi; "
    )


def outbound_command(sysbox: bool, networks: list[str]) -> str:
    """One container per network, each under a hard timeout and removed by name whatever happened to it. A pod's
    network runs on the first Docker has of the pod's own, lium-rentals and the default bridge; lium-rentals (an idle
    node) runs on a fresh bridge made like a new rental's. The marker names the one it ran on, and only a probe on the
    network asked for is judged (a new rental never gets the default bridge)."""
    runtime = "--runtime=sysbox-runc " if sysbox else ""
    probes = []
    for i, network in enumerate(networks):
        name = f"lium-outbound-$$-{i}"
        if network == RENTAL_NETWORK_NAME:
            pick, cleanup = _prospective_bridge(i), "; /usr/bin/docker network rm \"$pnet\" >/dev/null 2>&1"
        else:
            pick = (
                f"net=bridge; for n in {shlex.quote(network)} {RENTAL_NETWORK_NAME}; do "
                f"/usr/bin/docker network inspect \"$n\" >/dev/null 2>&1 && {{ net=$n; break; }}; done; shown=$net; "
            )
            cleanup = ""
        probes.append(
            f"{pick}echo \"{EGRESS_NETWORK_MARKER} i={i} name=$shown\"; "
            f"timeout -k 5 {PROBE_TIMEOUT_SECONDS} /usr/bin/docker run --rm --name {name} --network \"$net\" "
            f"{runtime}--entrypoint /bin/sh {ALPINE_HELPER_IMAGE} -c {shlex.quote(_PROBE_SCRIPT)}; "
            f"/usr/bin/docker rm -f {name} >/dev/null 2>&1{cleanup}"
        )
    return "; ".join(probes) + "; exit 0"


def command_timeout_seconds(networks: int) -> int:
    return networks * (PROBE_TIMEOUT_SECONDS + 10) + 15


def read_networks(stdout: str, count: int) -> list[tuple[str, dict[str, Any]]]:
    """One reading per probe, in probe order, named by the network the probe actually ran on."""
    return [(name, probe.as_record()) for name, probe in parse_egress_networks(stdout, count, len(OUTBOUND_TARGETS))]


def verdict_of(verdicts: list[str]) -> str:
    """``no_egress`` when any network reached no target, ``ok`` when every network reached one, else ``unmeasured``."""
    if "no_egress" in verdicts:
        return "no_egress"
    if verdicts and all(v == "ok" for v in verdicts):
        return "ok"
    return "unmeasured"


def probed_networks(ctx: Context) -> list[str]:
    """Each running pod's own bridge on a rented node; on an idle one, lium-rentals: a fresh bridge made from it."""
    rental = rental_of_this_node(ctx)
    pods = [p for p in (rental.pods if rental else []) if p.status in (None, POD_STATUS_RUNNING)]
    names = list(dict.fromkeys(rental_network_for(p.docker_container_name) for p in pods if p.docker_container_name))
    return names or [RENTAL_NETWORK_NAME]


class ContainerOutboundCheck:
    check_id = "host.validate.container_outbound"
    # a replay would start another probe container in the same cycle
    replays_after_session_drop = False
    # a rented node keeps running (RentedThroughputCheck's score gate); an idle node's failure is made fatal per run
    fatal = False

    async def run(self, ctx: Context) -> CheckResult:
        if not settings.NO_OUTBOUND_INTERNET_CHECK_ENABLED:
            return self._result(ctx, Msg.SKIPPED, {"reason": "NO_OUTBOUND_INTERNET_CHECK_ENABLED is off"})
        networks = probed_networks(ctx)
        rental = rental_of_this_node(ctx)
        key = f"{_REDIS_PREFIX}:{ctx.miner_hotkey}:{ctx.executor.uuid}"
        state = await self._load(ctx, key)
        now = time.time()
        for stale in [k for k, s in _UNSAVED.items() if now - s["at"] >= _REDIS_TTL_SECONDS]:
            del _UNSAVED[stale]
        if pending := _UNSAVED.get(key):
            if state is None or pending["at"] >= float(state.get("at", 0)):
                state = pending
            else:
                del _UNSAVED[key]
        if state is None:
            # a stored confirmed outage may exist: no probe (its pass could not clear it, its fail could not count) and
            # no write; the run then keeps the backend's stored hold (REASONS_STATE_UNREAD)
            return self._result(ctx, Msg.STATE_UNREAD, {"no_verdict": "the stored readings could not be read"})
        # each network's streak ages by its own last reading, never by another network's
        seen = {name: float(t) for name, t in (state.get("seen") or {}).items()}
        at = float(state.get("at", now))
        before = {
            name: int(n)
            for name, n in (state.get("networks") or {}).items()
            if not (now - seen.get(name, at) > STREAK_GAP_SECONDS and int(n) < READINGS_BEFORE_VERDICT)
        }
        pods = rental.pods if rental else []
        own = list(dict.fromkeys(rental_network_for(p.docker_container_name) for p in pods if p.docker_container_name))
        timeout = command_timeout_seconds(len(networks))
        spare = task_seconds_left(ctx) - timeout - _RESERVE_SECONDS
        # confirmed outages on networks this cycle does not read: only their own pass or their rental's end clears them
        counted_before = len(before)
        stopped = await self._stopped_pod_networks(ctx, before, {*networks, *own}, spare)
        if counted_before:  # saved now: a cycle that judges nothing saves no reading below, and a carried hold would expire
            await self._save(ctx, key, {**state, "networks": before})
            spare = task_seconds_left(ctx) - timeout - _RESERVE_SECONDS  # a slow save leaves no time for the probe
        if networks == [RENTAL_NETWORK_NAME] and pods:
            # rented, but no pod runs on its own network yet (still being created, or stopped): the idle bridge is not
            # the pod's network, so a reading here would judge a renter's node on a network the renter does not use.
            # A stopped pod's confirmed outage stays held on its own network: nothing has passed there yet
            statuses = {p.pod_id: p.status for p in pods}
            no_verdict = f"the rental's pods run on no network yet: {statuses}"
            unmeasured = self._result(ctx, Msg.UNMEASURED, {"no_verdict": no_verdict})
            return self._keep_hold(ctx, unmeasured, [*own, *stopped], before)
        hold_on = list(dict.fromkeys([*networks, *own, *stopped]))

        if spare < 0:
            skipped = self._result(ctx, Msg.SKIPPED, {"reason": "too little cycle time left"})
            return self._keep_hold(ctx, skipped, hold_on, before)

        result = await ctx.runner.run(
            outbound_command(bool(ctx.state.sysbox_runtime), networks), timeout=timeout, retryable=False
        )
        probes = read_networks("" if result.error_type else result.stdout or "", len(networks))
        # a probe whose network was missing ran on another one: it is logged, but says nothing about the pod's own
        # network or the one a new rental gets (its own bridge, made from lium-rentals), so it is no reading here
        readings = [(name, reading) for (name, reading), asked in zip(probes, networks) if name == asked]
        verdict = verdict_of([reading["verdict"] for _, reading in readings])
        what: dict[str, Any] = {"networks": probes, "verdict": verdict}
        if fell_back := [name for (name, _), asked in zip(probes, networks) if name != asked]:
            what["not_on_asked_network"] = fell_back
        if result.error_type:
            what["error"] = f"{result.error_type}: {(result.error_message or '')[-200:]}"
        if verdict != "unmeasured":
            await self._record_fleet(ctx, bad=verdict == "no_egress", now=now)
        counted = verdict
        if counted == "no_egress":
            if not any([await validator_reaches(url) for _, _, url in OUTBOUND_TARGETS]):
                counted, what["no_verdict"] = "unmeasured", "the validator reaches none of the targets either"
            elif await _fleet_reads_slow(ctx, FLEET_KEY, now):
                counted, what["no_verdict"] = "unmeasured", "many nodes failed at once, or too few readings to compare"
                logger.error(
                    _m("CONTAINER_OUTBOUND_FLEET_WIDE", extra=get_extra_info({**ctx.default_extra, **what}))
                )
        if networks == [RENTAL_NETWORK_NAME] and verdict == "no_egress":
            # an idle node's reading, read last (after the probe and every read above): a renter's create since cycle
            # start (its own bridge, maybe running already) makes it a reading of a node that is no longer idle, so it
            # is no verdict and no streak
            if pod := await renter_pod_created_since_cycle_start(ctx):
                what["no_verdict"] = f"a renter's create started during the probe: {pod}"
                return self._keep_hold(ctx, self._result(ctx, Msg.UNMEASURED, what), hold_on, before)
        # per network: another pod's failure never extends this one's streak; a network with no reading keeps its count.
        # Each network's own reading counts even when another network gave none; a cycle where nobody is judged
        # (the validator reaches nothing, or many nodes fail at once) adds no failure, but a pass still clears its own.
        judged = not (verdict == "no_egress" and counted == "unmeasured")
        failures = dict(before)
        # one reading per asked network (the probed networks are distinct and a fallback reading is dropped above)
        verdicts = {name: reading["verdict"] for name, reading in readings}
        any_pass = "ok" in verdicts.values()
        if any_pass:  # a rental's network works, so the idle bridge's failures are over
            failures.pop(RENTAL_NETWORK_NAME, None)
        idle_age = now - seen.get(RENTAL_NETWORK_NAME, at)
        idle_count = failures.get(RENTAL_NETWORK_NAME, 0) if idle_age <= STREAK_GAP_SECONDS else 0
        for name, here in verdicts.items():
            if here == "ok":
                failures.pop(name, None)
            elif here == "no_egress" and judged:  # a cycle that judges no failure still takes each pass
                failures[name] = max(failures.get(name, 0), idle_count) + 1
                seen[name] = now
        failing = [
            name
            for name, n in failures.items()
            if counted == "no_egress"
            and n >= READINGS_BEFORE_VERDICT
            and verdicts.get(name) == "no_egress"  # a stored count with no reading now is no verdict
        ]
        what["failures_in_a_row"] = failures
        logger.info(_m("CONTAINER_OUTBOUND", extra=get_extra_info({**ctx.default_extra, **what})))
        # With no state and no reading, a Redis outage must not leave an empty reset pending.
        if failures != before or any_pass or (state and judged) or key in _UNSAVED:
            seen = {name: seen.get(name, at) for name in failures}
            await self._save(ctx, key, {"at": now, "networks": failures, "seen": seen})

        if failing:
            return self._failed(ctx, what)
        message = Msg.NO_OUTBOUND_ONCE if counted == "no_egress" else Msg.OK if counted == "ok" else Msg.UNMEASURED
        return self._keep_hold(ctx, self._result(ctx, message, what), hold_on, failures)

    def _keep_hold(self, ctx: Context, result: CheckResult, networks: list[str], failures: dict[str, int]) -> CheckResult:
        # A pass removed its own count above. Keep only current networks with a confirmed outage.
        # Publish availability separately so a missing reading never changes the score or fails an idle run.
        held = [name for name in networks if failures.get(name, 0) >= READINGS_BEFORE_VERDICT]
        if held:
            result.extra_events.append(render_message(
                OutboundInternetMessages.NO_OUTBOUND_INTERNET,
                ctx=ctx,
                check_id=self.check_id,
                what={"held_networks": held, "reach_source": str(ReachSource.CONTAINER),
                      "reach_target": str(ReachTarget.INTERNET)},
                category=AVAILABILITY_CATEGORY,
                impact="New rentals remain paused until the affected network passes an outbound check",
            ))
        return result

    async def _stopped_pod_networks(
        self, ctx: Context, before: dict[str, int], known: set[str], spare: float
    ) -> list[str]:
        """Stored confirmed pod networks outside ``known`` whose rental is still open on this node, whatever its pod's
        status, or for which the backend gave no answer within ``spare`` seconds (unknown is never taken as ended).
        The count of a rental that closed, was deleted or moved to another node is dropped from ``before``, so a later
        lookup without an answer cannot hold the node on it."""
        pod_ids = {
            name: pod_id
            for name, count in before.items()
            if name not in known
            and count >= READINGS_BEFORE_VERDICT
            and (pod_id := pod_id_of_container(name.removeprefix(f"{RENTAL_NETWORK_NAME}-"))) is not None
        }
        if not pod_ids:
            return []
        # each lookup has its own deadline: a slow one never discards the answer another rental already got
        lookups = [
            asyncio.wait_for(ctx.services.backend.get_pod_rental_active(pod_id), timeout=spare)
            for pod_id in pod_ids.values()
        ]
        records = await asyncio.gather(*lookups, return_exceptions=True)
        stopped = []
        for name, record in zip(pod_ids, records):
            if record is None or isinstance(record, BaseException):
                stopped.append(name)
            elif (
                record.rental_closed_at is not None
                or (not record.active and record.status is None)  # the pod's record is gone
                or record.executor_id not in (None, str(ctx.executor.uuid))
            ):
                before.pop(name)
            else:
                stopped.append(name)
        return stopped

    def _failed(self, ctx: Context, what: dict[str, Any]) -> CheckResult:
        # the rental probe's egress failure: one reason code and one fix for providers, whichever check found it. Here
        # it is also an availability error, so the backend hides the node from new rentals, rented or idle
        what = {**what, "reach_source": str(ReachSource.CONTAINER), "reach_target": str(ReachTarget.INTERNET)}
        rental = rental_of_this_node(ctx)
        rented = rental is not None and bool(rental.pods)
        event = render_message(
            OutboundInternetMessages.NO_OUTBOUND_INTERNET,
            ctx=ctx,
            check_id=self.check_id,
            what=what,
            category=AVAILABILITY_CATEGORY,
            impact=_RENTED_IMPACT if rented else _IDLE_IMPACT,
        )
        if rented:
            # exactly RentedThroughputCheck's failure: score 0 in calculate_scores, the rental keeps running
            return CheckResult(
                passed=False,
                event=event,
                updates={"rented_throughput_passed": False, "rented_outbound_failed": True},
            )
        return CheckResult(passed=False, event=event, fatal=True)

    async def _record_fleet(self, ctx: Context, *, bad: bool, now: float) -> None:
        member = json.dumps([ctx.miner_hotkey, str(ctx.executor.uuid), round(now, 3), int(bad)])
        try:
            await ctx.services.redis.record_endpoint_speed(FLEET_KEY, member, now, FLEET_WINDOW_SECONDS)
        except Exception:  # noqa: BLE001 — the window only loses this reading
            logger.warning(_m("Container outbound: fleet reading not recorded", extra=get_extra_info(ctx.default_extra)))

    async def _load(self, ctx: Context, key: str) -> dict[str, Any] | None:
        """The stored readings; {} when there are none, None when they could not be read (unknown, never empty)."""
        try:
            # the read runs before the budget guard, so it gets only the time above the reserve
            budget = max(0.0, task_seconds_left(ctx) - _RESERVE_SECONDS)
            raw = await asyncio.wait_for(ctx.services.redis.get(key), timeout=budget)
        except Exception:  # noqa: BLE001 — includes the timeout
            return None
        try:
            data = json.loads(raw.decode() if isinstance(raw, bytes) else raw) if raw is not None else {}
        except ValueError:  # a value that is no streak: this reading starts one and the save replaces it
            return {}
        return data if isinstance(data, dict) else {}

    async def _save(self, ctx: Context, key: str, state: dict[str, Any]) -> None:
        _UNSAVED[key] = state
        try:
            # the save may use half of the reserve, the checks after this one keep the rest
            budget = max(0.0, task_seconds_left(ctx) - _RESERVE_SECONDS / 2)
            saved = await asyncio.wait_for(
                ctx.services.redis.set(key, json.dumps(state), ex=_REDIS_TTL_SECONDS), timeout=budget
            )
        except Exception:  # noqa: BLE001 — includes the timeout
            saved = False
        if not saved:
            logger.warning(_m("Container outbound: could not record the reading", extra=get_extra_info(ctx.default_extra)))
        elif _UNSAVED.get(key) is state:
            del _UNSAVED[key]

    def _result(self, ctx: Context, template, what: dict[str, Any]) -> CheckResult:
        return CheckResult(passed=True, event=render_message(template, ctx=ctx, check_id=self.check_id, what=what))
