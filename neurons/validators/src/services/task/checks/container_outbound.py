"""Every cycle, can a container on this node reach the internet at all.

The rental probe's egress step (outbound_internet.py) reads it only when a probe rental runs, and the throughput
checks only once per interval, so an outage between two of their readings went unseen. This check runs the same
egress probe every cycle in a throwaway container of ours (never inside a customer's container) on each running pod's
own network (``lium-rentals`` on an idle node), and fails the node under the same NO_OUTBOUND_INTERNET reason and flag,
as an availability error that hides it from new rentals. A probe that had to run on another network (the pod's or
``lium-rentals`` missing) is logged and judges nothing.

A network fails when it reaches none of OUTBOUND_TARGETS. That is a failed reading only when the validator itself
reaches a target and the fleet comparison does not show many nodes failing at once (then no verdict for anyone, and an
error log alerts us). Failures are counted per network: READINGS_BEFORE_VERDICT failed readings in a row on the same
network fail the node in the cycle that reads that network failing: an idle node fails the cycle; a rented node gets
RentedThroughputCheck's failure (score 0) and its rental runs on. A probe that cannot start, or a cycle whose command
returns no probe output (a dropped session), is no reading: it keeps each network's count and judges nothing.
"""

from __future__ import annotations

import json
import logging
import shlex
import time
from typing import Any

from core.config import settings
from core.docker_utils import ALPINE_HELPER_IMAGE
from core.utils import _m, get_extra_info
from services.rental_docker_sdk import RENTAL_NETWORK_NAME, rental_network_for

from ..availability import ReachSource, ReachTarget
from ..messages import ContainerOutboundMessages as Msg
from ..messages import OutboundInternetMessages, render_message
from ..models import AVAILABILITY_CATEGORY
from ..pipeline import CheckResult, Context
from .container_download_speed import FLEET_WINDOW_SECONDS, _fleet_reads_slow, validator_reaches
from .outbound_internet import EGRESS_NETWORK_MARKER, egress_probe_script, parse_egress_networks
from .rental_owner import rental_of_this_node
from .rented_gpu_drop import POD_STATUS_RUNNING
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
# cycle time kept for the checks after this one and the Redis save
_RESERVE_SECONDS = 30
_PROBE_SCRIPT = egress_probe_script(OUTBOUND_TARGETS)
_RENTED_IMPACT = "Score set to 0 and the node hidden from new rentals until a reading passes; the rental runs on"
_IDLE_IMPACT = "Verification failed; the node is hidden and takes no new rental until a reading passes"


def outbound_command(sysbox: bool, networks: list[str]) -> str:
    """One container per network, each under a hard timeout and removed by name whatever happened to it. The first
    network Docker has of the pod's own, lium-rentals and the default bridge; the marker names the one it ran on, and
    only a probe on the network asked for is judged (a new rental never gets the default bridge)."""
    runtime = "--runtime=sysbox-runc " if sysbox else ""
    probes = []
    for i, network in enumerate(networks):
        name = f"lium-outbound-$$-{i}"
        probes.append(
            f"net=bridge; for n in {shlex.quote(network)} {RENTAL_NETWORK_NAME}; do "
            f"/usr/bin/docker network inspect \"$n\" >/dev/null 2>&1 && {{ net=$n; break; }}; done; "
            f"echo \"{EGRESS_NETWORK_MARKER} i={i} name=$net\"; "
            f"timeout -k 5 {PROBE_TIMEOUT_SECONDS} /usr/bin/docker run --rm --name {name} --network \"$net\" "
            f"{runtime}--entrypoint /bin/sh {ALPINE_HELPER_IMAGE} -c {shlex.quote(_PROBE_SCRIPT)}; "
            f"/usr/bin/docker rm -f {name} >/dev/null 2>&1"
        )
    return "; ".join(probes) + "; exit 0"


def command_timeout_seconds(networks: int) -> int:
    return networks * (PROBE_TIMEOUT_SECONDS + 10) + 15


def read_networks(stdout: str, count: int) -> tuple[str, list[tuple[str, dict[str, Any]]]]:
    """``no_egress`` when any network reached no target, ``ok`` when every network reached one, else ``unmeasured``.
    One reading per probe, in probe order: several probes can land on the same fallback network."""
    readings = parse_egress_networks(stdout, count, len(OUTBOUND_TARGETS))
    networks = [(name, probe.as_record()) for name, probe in readings]
    return verdict_of([probe.verdict for _, probe in readings]), networks


def verdict_of(verdicts: list[str]) -> str:
    if "no_egress" in verdicts:
        return "no_egress"
    if verdicts and all(v == "ok" for v in verdicts):
        return "ok"
    return "unmeasured"


def probed_networks(ctx: Context) -> list[str]:
    """Each running pod's own bridge on a rented node; the rentals bridge pods are cut from on an idle one."""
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
        timeout = command_timeout_seconds(len(networks))
        if task_seconds_left(ctx) < timeout + _RESERVE_SECONDS:
            return self._result(ctx, Msg.SKIPPED, {"reason": "too little cycle time left"})

        key = f"{_REDIS_PREFIX}:{ctx.miner_hotkey}:{ctx.executor.uuid}"
        state = await self._load(ctx, key)
        now = time.time()
        # each network's streak ages by its own last reading, never by another network's
        seen = {name: float(t) for name, t in (state.get("seen") or {}).items()}
        at = float(state.get("at", now))
        before = {
            name: int(n)
            for name, n in (state.get("networks") or {}).items()
            if not (now - seen.get(name, at) > STREAK_GAP_SECONDS and int(n) < READINGS_BEFORE_VERDICT)
        }

        result = await ctx.runner.run(
            outbound_command(bool(ctx.state.sysbox_runtime), networks), timeout=timeout, retryable=False
        )
        _, probes = read_networks("" if result.error_type else result.stdout or "", len(networks))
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
        # per network: another pod's failure never extends this one's streak; a network with no reading keeps its count.
        # Each network's own reading counts even when another network gave none; a cycle where nobody is judged
        # (the validator reaches nothing, or many nodes fail at once) adds no failure, but a pass still clears its own.
        judged = not (verdict == "no_egress" and counted == "unmeasured")
        failures = dict(before)
        # in probe order, since several probes can land on one fallback network: a pass clears that network's count,
        # and a failure adds one, at most once per cycle after the network's last pass (one cycle is one reading)
        last: dict[str, str] = {}  # each network's last pass or judged failure this cycle
        added: set[str] = set()
        for name, reading in readings:
            here = reading["verdict"]
            if here == "ok":
                failures.pop(name, None)
                added.discard(name)
            elif here == "no_egress" and judged:  # a cycle that judges no failure still takes each pass
                if name not in added:
                    failures[name] = failures.get(name, 0) + 1
                    added.add(name)
                seen[name] = now
            else:
                continue  # no reading: the count stays
            last[name] = here
        failing = [
            name
            for name, n in failures.items()
            if counted == "no_egress"
            and n >= READINGS_BEFORE_VERDICT
            and last.get(name) == "no_egress"  # a stored count with no reading now is no verdict
        ]
        what["failures_in_a_row"] = failures
        logger.info(_m("CONTAINER_OUTBOUND", extra=get_extra_info({**ctx.default_extra, **what})))
        if judged or not state or failures != before:
            seen = {name: seen.get(name, at) for name in failures}
            await self._save(ctx, key, {"at": now, "networks": failures, "seen": seen})

        if failing:
            return self._failed(ctx, what)
        if counted == "no_egress":
            return self._result(ctx, Msg.NO_OUTBOUND_ONCE, what)
        return self._result(ctx, Msg.OK if counted == "ok" else Msg.UNMEASURED, what)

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
            detail = "network: no outbound internet from a container on the pod's network"
            return CheckResult(
                passed=False,
                event=event,
                updates={"rented_throughput_passed": False, "rented_throughput_slow_detail": detail},
            )
        return CheckResult(passed=False, event=event, fatal=True)

    async def _record_fleet(self, ctx: Context, *, bad: bool, now: float) -> None:
        member = json.dumps([ctx.miner_hotkey, str(ctx.executor.uuid), round(now, 3), int(bad)])
        try:
            await ctx.services.redis.record_endpoint_speed(FLEET_KEY, member, now, FLEET_WINDOW_SECONDS)
        except Exception:  # noqa: BLE001 — the window only loses this reading
            logger.warning(_m("Container outbound: fleet reading not recorded", extra=get_extra_info(ctx.default_extra)))

    async def _load(self, ctx: Context, key: str) -> dict[str, Any]:
        try:
            raw = await ctx.services.redis.get(key)
            data = json.loads(raw.decode() if isinstance(raw, bytes) else raw) if raw is not None else {}
            return data if isinstance(data, dict) else {}
        except Exception:  # noqa: BLE001 — no streak known: this reading starts one
            return {}

    async def _save(self, ctx: Context, key: str, state: dict[str, Any]) -> None:
        try:
            await ctx.services.redis.set(key, json.dumps(state), ex=_REDIS_TTL_SECONDS)
        except Exception:  # noqa: BLE001
            logger.warning(_m("Container outbound: could not record the reading", extra=get_extra_info(ctx.default_extra)))

    def _result(self, ctx: Context, template, what: dict[str, Any]) -> CheckResult:
        return CheckResult(passed=True, event=render_message(template, ctx=ctx, check_id=self.check_id, what=what))
