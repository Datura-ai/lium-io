"""Every cycle, can a container on this node reach the internet at all.

The rental probe's egress step (outbound_internet.py) reads it only when a probe rental runs, and the throughput
checks only once per interval, so an outage between two of their readings went unseen. This check runs the same
egress probe every cycle in a throwaway container of ours (never inside a customer's container) on each running pod's
own network (``lium-rentals`` on an idle node), and fails the node under the same NO_OUTBOUND_INTERNET reason and flag.

A network fails when it reaches none of OUTBOUND_TARGETS. That is a failed reading only when the validator itself
reaches a target and the fleet comparison does not show many nodes failing at once (then no verdict for anyone, and an
error log alerts us). READINGS_BEFORE_VERDICT failed readings in a row fail the node until a reading passes: an idle
node fails the cycle; a rented node gets RentedThroughputCheck's failure (score 0) and its rental runs on. A probe that
cannot start is no reading.
"""

from __future__ import annotations

import json
import logging
import shlex
import time
from typing import Any

from core.config import settings
from core.utils import _m, get_extra_info
from services.rental_docker_sdk import RENTAL_NETWORK_NAME, rental_network_for

from ..messages import ContainerOutboundMessages as Msg
from ..messages import OutboundInternetMessages, render_message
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
# alpine 3.19's multi-arch index, pinned: a moved tag never changes what runs beside a pod
PROBE_IMAGE = "docker.io/library/alpine:3.19@sha256:6baf43584bcb78f2e5847d1de515f23499913ac9f12bdf834811a3145eb11ca1"
# one probe container, start to removal: the three fetches with their grace and a slow container start
PROBE_TIMEOUT_SECONDS = 45
# only when the image is not on the node yet: the first cycle pulls it, every later one finds it
PULL_TIMEOUT_SECONDS = 120
READINGS_BEFORE_VERDICT = 2
# a lone failed reading older than this (the node was not read in between) starts no streak
STREAK_GAP_SECONDS = 3600
FLEET_KEY = "container_outbound"
_REDIS_PREFIX = "container_outbound"
_REDIS_TTL_SECONDS = 7 * 24 * 3600
# cycle time kept for the checks after this one and the Redis save
_RESERVE_SECONDS = 30
_PROBE_SCRIPT = egress_probe_script(OUTBOUND_TARGETS)


def outbound_command(sysbox: bool, networks: list[str]) -> str:
    """Pull the pinned image only if absent; then one container per network, each under a hard timeout and removed
    by name whatever happened to it. A network Docker does not have falls back to lium-rentals."""
    runtime = "--runtime=sysbox-runc " if sysbox else ""
    probes = []
    for i, network in enumerate(networks):
        name = f"lium-outbound-$$-{i}"
        probes.append(
            f"net={shlex.quote(network)}; /usr/bin/docker network inspect \"$net\" >/dev/null 2>&1 || "
            f"net={RENTAL_NETWORK_NAME}; echo \"{EGRESS_NETWORK_MARKER} i={i} name=$net\"; "
            f"timeout -k 5 {PROBE_TIMEOUT_SECONDS} /usr/bin/docker run --rm --name {name} --network \"$net\" "
            f"{runtime}--entrypoint /bin/sh {PROBE_IMAGE} -c {shlex.quote(_PROBE_SCRIPT)}; "
            f"/usr/bin/docker rm -f {name} >/dev/null 2>&1"
        )
    return (
        f"/usr/bin/docker image inspect {PROBE_IMAGE} >/dev/null 2>&1 || "
        f"timeout {PULL_TIMEOUT_SECONDS} /usr/bin/docker pull -q {PROBE_IMAGE} >/dev/null 2>&1 || "
        f"{{ echo '{EGRESS_NETWORK_MARKER}_err no_image'; exit 0; }}; " + "; ".join(probes) + "; exit 0"
    )


def command_timeout_seconds(networks: int) -> int:
    return PULL_TIMEOUT_SECONDS + networks * (PROBE_TIMEOUT_SECONDS + 10) + 15


def read_networks(stdout: str, count: int) -> tuple[str, dict[str, Any]]:
    """``no_egress`` when any network reached no target, ``ok`` when every network reached one, else ``unmeasured``."""
    readings = parse_egress_networks(stdout, count, len(OUTBOUND_TARGETS))
    verdicts = [probe.verdict for _, probe in readings]
    networks = {name: probe.as_record() for name, probe in readings}
    if "no_egress" in verdicts:
        return "no_egress", networks
    if verdicts and all(v == "ok" for v in verdicts):
        return "ok", networks
    return "unmeasured", networks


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
        failures = int(state.get("failures_in_a_row", 0))
        if failures < READINGS_BEFORE_VERDICT and now - float(state.get("at", now)) > STREAK_GAP_SECONDS:
            failures = 0

        result = await ctx.runner.run(
            outbound_command(bool(ctx.state.sysbox_runtime), networks), timeout=timeout, retryable=False
        )
        verdict, readings = read_networks("" if result.error_type else result.stdout or "", len(networks))
        what: dict[str, Any] = {"networks": readings, "verdict": verdict}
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
        if counted == "ok":
            failures = 0
        elif counted == "no_egress":
            failures += 1
        what["failures_in_a_row"] = failures
        logger.info(_m("CONTAINER_OUTBOUND", extra=get_extra_info({**ctx.default_extra, **what})))
        if counted != "unmeasured" or not state:
            await self._save(ctx, key, {"at": now, "failures_in_a_row": failures})

        if failures >= READINGS_BEFORE_VERDICT:
            return self._failed(ctx, what)
        if counted == "no_egress":
            return self._result(ctx, Msg.NO_OUTBOUND_ONCE, what)
        return self._result(ctx, Msg.OK if counted == "ok" else Msg.UNMEASURED, what)

    def _failed(self, ctx: Context, what: dict[str, Any]) -> CheckResult:
        # the rental probe's egress failure: one reason code and one fix for providers, whichever check found it
        event = render_message(OutboundInternetMessages.NO_OUTBOUND_INTERNET, ctx=ctx, check_id=self.check_id, what=what)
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
