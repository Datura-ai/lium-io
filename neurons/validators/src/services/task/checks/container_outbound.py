"""Every cycle, can a container on this node reach the internet at all (F-2121).

A rented pod and the filler beside it lost every outbound connection for 44 min (DNS and TCP 443 timed out, inbound
SSH kept working) while every check passed: the rented pod network summary only reads the pod's own sockets, and the
only active outbound probes (RentedThroughputCheck, ContainerDownloadSpeedCheck) run once per 3-6 h interval, so an
outage between two of their readings was never seen.

One short command per cycle starts a throwaway container (never inside a customer's container) on each running pod's
own bridge (DAH-6737; ``lium-rentals`` on an idle node or for a pod without one), with the node's runtime. In it,
each of OUTBOUND_TARGETS is resolved and asked for headers over HTTPS. A network reaches the internet when any target
answers with any HTTP status. The node has no outbound when a network reached none of them, and that is a failed
reading only when the validator itself reaches a target (else it is not the node's) and the fleet comparison does
not read many other nodes failing at once (then it is ours or the internet's: no verdict for anyone, and an error log
alerts us). READINGS_BEFORE_VERDICT failed readings in a row (the next cycle confirms) fail the node until a reading
passes: an idle node fails the cycle (not listed, no score); a rented node gets RentedThroughputCheck's failure
(score 0) and its rental runs on. A probe that cannot start (no image, docker busy, no output) is no reading.
"""

from __future__ import annotations

import json
import logging
import shlex
import time
from dataclasses import dataclass
from typing import Any

from core.config import settings
from core.utils import _m, get_extra_info
from services.rental_docker_sdk import RENTAL_NETWORK_NAME, rental_network_for

from ..messages import ContainerOutboundMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .container_download_speed import FLEET_WINDOW_SECONDS, _fleet_reads_slow, validator_reaches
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
# alpine 3.19's multi-arch index, pinned: a moved tag never changes what runs beside a pod
PROBE_IMAGE = "docker.io/library/alpine:3.19@sha256:6baf43584bcb78f2e5847d1de515f23499913ac9f12bdf834811a3145eb11ca1"
FETCH_TIMEOUT_SECONDS = 8
# one probe container, start to removal: the three fetches with their grace and a slow container start
PROBE_TIMEOUT_SECONDS = 45
# only when the image is not on the node yet: the first cycle pulls it, every later one finds it
PULL_TIMEOUT_SECONDS = 120
READINGS_BEFORE_VERDICT = 2
# a lone failed reading older than this (the node was not read in between) starts no streak
STREAK_GAP_SECONDS = 3600
FLEET_KEY = "container_outbound"
MARKER = "lium_out"
_REDIS_PREFIX = "container_outbound"
_REDIS_TTL_SECONDS = 7 * 24 * 3600
# cycle time kept for the checks after this one and the Redis save
_RESERVE_SECONDS = 30

# busybox sh in the probe image. A target counts once it answers with any HTTP status; an image without getent goes
# straight to the fetch, whose own resolution then decides. Exit 0 always: the marker lines are the answer.
_PROBE_SCRIPT = (
    "p() { d=ok; if command -v getent >/dev/null 2>&1 && ! getent hosts \"$2\" >/dev/null 2>&1; then d=fail; fi; "
    "c=; if [ $d = ok ]; then "
    f"c=$(timeout {FETCH_TIMEOUT_SECONDS + 2} wget -S --spider -T {FETCH_TIMEOUT_SECONDS} \"$3\" 2>&1 "
    "| awk '/^ *HTTP\\//{c=$2} END{print c}'); fi; "
    f'echo "{MARKER} i=$I ep=$1 dns=$d http=${{c:-000}}"; }}; '
    + "; ".join(f"p {name} {host} {shlex.quote(url)}" for name, host, url in OUTBOUND_TARGETS)
    + "; exit 0"
)


def outbound_command(sysbox: bool, networks: list[str]) -> str:
    """Pull the pinned image only if absent; then one container per network, each under a hard timeout and removed
    by name whatever happened to it. A network Docker does not have falls back to lium-rentals."""
    runtime = "--runtime=sysbox-runc " if sysbox else ""
    probes = []
    for i, network in enumerate(networks):
        name = f"lium-outbound-$$-{i}"
        probes.append(
            f"net={shlex.quote(network)}; /usr/bin/docker network inspect \"$net\" >/dev/null 2>&1 || "
            f"net={RENTAL_NETWORK_NAME}; echo \"{MARKER}_net i={i} name=$net\"; "
            f"timeout -k 5 {PROBE_TIMEOUT_SECONDS} /usr/bin/docker run --rm --name {name} --network \"$net\" "
            f"{runtime}-e I={i} --entrypoint /bin/sh {PROBE_IMAGE} -c {shlex.quote(_PROBE_SCRIPT)}; "
            f"/usr/bin/docker rm -f {name} >/dev/null 2>&1"
        )
    return (
        f"/usr/bin/docker image inspect {PROBE_IMAGE} >/dev/null 2>&1 || "
        f"timeout {PULL_TIMEOUT_SECONDS} /usr/bin/docker pull -q {PROBE_IMAGE} >/dev/null 2>&1 || "
        f"{{ echo '{MARKER}_err no_image'; exit 0; }}; " + "; ".join(probes) + "; exit 0"
    )


def command_timeout_seconds(networks: int) -> int:
    return PULL_TIMEOUT_SECONDS + networks * (PROBE_TIMEOUT_SECONDS + 10) + 15


@dataclass(frozen=True)
class OutboundReading:
    """``ok``: every probed network reached a target. ``no_outbound``: a network reached none. ``unmeasured``: no
    network failed, but one was not read in full (the container did not start or died) — no reading."""

    verdict: str
    networks: dict[str, Any]


def parse_outbound(stdout: str, count: int) -> OutboundReading:
    names: dict[str, str] = {}
    targets: dict[str, dict[str, str]] = {}
    for line in (stdout or "").splitlines():
        head, _, rest = line.strip().partition(" ")
        if head not in (MARKER, f"{MARKER}_net"):
            continue
        tokens = dict(t.partition("=")[::2] for t in rest.split())
        i = tokens.get("i", "")
        if head == f"{MARKER}_net":
            names[i] = tokens.get("name", "")
        else:
            targets.setdefault(i, {})[tokens.get("ep", "")] = (
                tokens.get("http", "000") if tokens.get("dns") == "ok" else "dns_failed"
            )
    networks: dict[str, Any] = {}
    verdicts = []
    for i in (str(n) for n in range(count)):
        got = targets.get(i, {})
        reached = any(code.isdigit() and 100 <= int(code) <= 599 for code in got.values())
        if reached:
            verdict = "ok"
        elif len(got) == len(OUTBOUND_TARGETS) and set(got) == {name for name, _, _ in OUTBOUND_TARGETS}:
            verdict = "no_outbound"
        else:
            verdict = "unmeasured"
        verdicts.append(verdict)
        networks[names.get(i) or f"#{i}"] = {"verdict": verdict, "targets": got}
    if "no_outbound" in verdicts:
        return OutboundReading("no_outbound", networks)
    if verdicts and all(v == "ok" for v in verdicts):
        return OutboundReading("ok", networks)
    return OutboundReading("unmeasured", networks)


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
        if not settings.CONTAINER_OUTBOUND_CHECK_ENABLED:
            return self._result(ctx, Msg.SKIPPED, {"reason": "CONTAINER_OUTBOUND_CHECK_ENABLED is off"})
        networks = probed_networks(ctx)
        timeout = command_timeout_seconds(len(networks))
        if task_seconds_left(ctx) < timeout + _RESERVE_SECONDS:
            return self._result(ctx, Msg.SKIPPED, {"reason": "too little cycle time left"})

        key = f"{_REDIS_PREFIX}:{ctx.miner_hotkey}:{ctx.executor.uuid}"
        state = await self._load(ctx, key)
        now = time.time()
        failures = int(state.get("failures_in_a_row", 0))
        if failures < READINGS_BEFORE_VERDICT and now - float(state.get("at", now)) > STREAK_GAP_SECONDS:
            failures = 0

        result = await ctx.runner.run(
            outbound_command(bool(ctx.state.sysbox_runtime), networks), timeout=timeout, retryable=False
        )
        reading = parse_outbound("" if result.error_type else result.stdout or "", len(networks))
        what: dict[str, Any] = {"networks": reading.networks, "verdict": reading.verdict}
        if result.error_type:
            what["error"] = f"{result.error_type}: {(result.error_message or '')[-200:]}"

        if reading.verdict != "unmeasured":
            await self._record_fleet(ctx, bad=reading.verdict == "no_outbound", now=now)
        counted = reading.verdict
        if counted == "no_outbound":
            if not any([await validator_reaches(url) for _, _, url in OUTBOUND_TARGETS]):
                counted, what["no_verdict"] = "unmeasured", "the validator reaches none of the targets either"
            elif await _fleet_reads_slow(ctx, FLEET_KEY, now):
                counted, what["no_verdict"] = "unmeasured", "many nodes failed at once, or too few readings to compare"
                logger.error(
                    _m("CONTAINER_OUTBOUND_FLEET_WIDE", extra=get_extra_info({**ctx.default_extra, **what}))
                )
        if counted == "ok":
            failures = 0
        elif counted == "no_outbound":
            failures += 1
        what["failures_in_a_row"] = failures
        logger.info(_m("CONTAINER_OUTBOUND", extra=get_extra_info({**ctx.default_extra, **what})))
        if counted != "unmeasured" or not state:
            await self._save(ctx, key, {"at": now, "failures_in_a_row": failures})

        if failures >= READINGS_BEFORE_VERDICT:
            return self._failed(ctx, what)
        if counted == "no_outbound":
            return self._result(ctx, Msg.NO_OUTBOUND_ONCE, what)
        return self._result(ctx, Msg.OK if counted == "ok" else Msg.UNMEASURED, what)

    def _failed(self, ctx: Context, what: dict[str, Any]) -> CheckResult:
        event = render_message(Msg.NO_OUTBOUND, ctx=ctx, check_id=self.check_id, what=what)
        rental = rental_of_this_node(ctx)
        if rental is not None and rental.pods:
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
