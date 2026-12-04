from __future__ import annotations

import hashlib
import json
import logging
import shlex
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Any, NamedTuple

import aiohttp

from core.config import settings
from core.docker_utils import ALPINE_HELPER_IMAGE
from core.utils import _m, get_extra_info
from services.redis_service import get_or_adopt_legacy
from services.rental_docker_sdk import RENTAL_NETWORK_NAME
from services.node_host import trusted_session

from ..messages import ContainerDownloadSpeedMessages as Msg
from ..messages import container_network_remediation, render_message
from ..pipeline import CheckResult, Context
from .rental_owner import rental_of_this_node

logger = logging.getLogger(__name__)

# Two public objects a renter's first minutes fetch: a wheel from PyPI's file CDN and a model file from Hugging Face
# (a pinned revision, so the bytes and the redirect target stay the same). Each read is capped at CAP_BYTES by a
# `head -c` (no Range: busybox wget fails on a 206 answer), under FETCH_TIMEOUT_SECONDS.
ENDPOINTS: tuple[tuple[str, str], ...] = (
    (
        "pypi",
        "https://files.pythonhosted.org/packages/9b/b4/e3c7e6fab0f77fff6194afa173d1f2342073d91b1d3b4b30b17c3fb4407a/"
        "numpy-2.1.2-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
    ),
    (
        "hf",
        "https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors",
    ),
)
# What a pod sends: CAP_BYTES posted to Cloudflare's speed-test sink, the target the host-side VerifyX test uses, so
# the in-pod upload reads against the same reference as the host's. Its outcomes are judged by the fleet comparison.
UPLOAD_ENDPOINTS: tuple[tuple[str, str], ...] = (("cf_up", "https://speed.cloudflare.com/__up"),)
# the rented read's single TCP flow to the configured far sink (rented_throughput), judged as an upload
SINK_NAME = "sink_up"
_UPLOAD_NAMES = frozenset(name for name, _ in UPLOAD_ENDPOINTS) | {SINK_NAME}
# Hugging Face is read for a fixed time: FIXED_STREAMS parallel streams of the pinned file, and the figure is what the
# container received between FIXED_WARMUP_SECONDS and FIXED_WARMUP_SECONDS + FIXED_SECONDS after they start, so DNS,
# TLS and slow start fall outside it. PyPI stays one short capped fetch (a renter's pip path).
FIXED_STREAMS = 4
FIXED_WARMUP_SECONDS = 2
FIXED_SECONDS = 10
CAP_BYTES = 16 * 1024 * 1024
FETCH_TIMEOUT_SECONDS = 30
# container start plus both fetches and the upload, each with its timeout's grace
COMMAND_TIMEOUT_SECONDS = 150
# the fleet comparison for a slow endpoint (_fleet_reads_slow); the rule is on DAH-6887
FLEET_WINDOW_SECONDS = 3600
FLEET_SLOW_SHARE = 0.25
FLEET_MIN_READINGS = 20
# a slow reading is confirmed by a second one this soon, not one interval later
RETRY_SECONDS = 30 * 60
READINGS_BEFORE_VERDICT = 2
# an upload the endpoint answers with an HTTP error (a Cloudflare 429) is the endpoint's: it holds a standing failure
# for at most this many readings in a row, then the downloads decide (DAH-6887)
UPLOAD_HTTP_ERROR_READINGS_HELD = 3
MARKER = "lium_dl"
# the idle fixed-time Hugging Face read, sent every cycle with the node's specs; the backend lists it while fresh
SPECS_KEY = "container_download_mbps"
SPECS_MEASURED_AT_KEY = "container_download_measured_at"
_REDIS_PREFIX = "container_download_speed"
_REDIS_TTL_SECONDS = 7 * 24 * 3600
_CONTROL_TIMEOUT_SECONDS = 10
_TAIL_CHARS = 200
# busybox timeout's TERM/KILL exits: the fetch ran out of time, whatever it read by then is the reading
_TIMEOUT_EXITS = frozenset({124, 143, 137})
# the container could not reach the endpoint at all: a renter's pip/hf download fails the same way
NODE_SIDE_ERRORS = frozenset({"dns_failed", "unreachable", "timeout", "connection_reset"})

# busybox sh in alpine (the port check's helper image, already on the node). /proc/uptime is the clock: busybox
# date has no sub-second format everywhere. Exit 0 always: the marker lines are the answer.
_DOWNLOAD_PROBES = (
    "up() { cut -d' ' -f1 /proc/uptime; }; "
    # bytes this container's own interfaces received (rx) and sent (tx): the probe is the only traffic in its netns
    "rx() { sed 's/:/ /' /proc/net/dev | awk 'NR>2 && $1!=\"lo\"{r+=$2} END{printf \"%.0f\", r}'; }; "
    "tx() { sed 's/:/ /' /proc/net/dev | awk 'NR>2 && $1!=\"lo\"{t+=$10} END{printf \"%.0f\", t}'; }; "
    "probe() { s=$(up); "
    f"n=$( {{ timeout {FETCH_TIMEOUT_SECONDS} wget -q -O - \"$2\" "
    f"2>/tmp/e; echo $? >/tmp/rc; }} | head -c {CAP_BYTES} | wc -c); e=$(up); "
    f'echo "{MARKER} ep=$1 bytes=$n start=$s end=$e rc=$(cat /tmp/rc 2>/dev/null)"; '
    f"echo \"{MARKER}_err ep=$1 $(head -c {_TAIL_CHARS} /tmp/e | tr '\\n' ' ')\"; }}; "
    # A stream that reaches the end of the file fetches it again until the window closes, so a fast link never
    # runs dry. rx counts IP and TCP headers too: the window's rx is scaled by the payload share (the bodies the
    # streams received, counted by wc, over everything the container received while they ran).
    "fixed() { d=$(mktemp -d); z=$(rx); w=; i=0; "
    f"while [ $i -lt {FIXED_STREAMS} ]; do i=$((i+1)); "
    '( while [ ! -f "$d/stop" ]; do '
    f"timeout {FIXED_WARMUP_SECONDS + FIXED_SECONDS + 1} wget -q -O - \"$2\" 2>\"$d/e$i\"; "
    'r=$?; echo $r >"$d/r$i"; [ $r = 0 ] || break; done | wc -c >"$d/c$i" ) & w="$w $!"; done; '
    f"sleep {FIXED_WARMUP_SECONDS}; a=$(rx); s=$(up); sleep {FIXED_SECONDS}; b=$(rx); e=$(up); "
    'touch "$d/stop"; killall wget 2>/dev/null; wait $w; '
    "p=$(cat \"$d\"/c* | awk '{s+=$1} END{printf \"%.0f\", s}'); "
    "n=$(awk -v w=$((b-a)) -v p=$p -v t=$(($(rx)-z)) "
    "'BEGIN{r=t>0?p/t:0; if(r>1)r=1; printf \"%.0f\", w*r}'); "
    # nothing received in the window: the first stream's exit says why (killed at the window's end = timed out)
    'rc=0; [ $n -gt 0 ] || rc=$(cat "$d/r1" 2>/dev/null || echo 124); '
    f'echo "{MARKER} ep=$1 bytes=$n start=$s end=$e rc=$rc"; '
    f"echo \"{MARKER}_err ep=$1 $(head -c {_TAIL_CHARS} \"$d/e1\" 2>/dev/null | tr '\\n' ' ')\"; rm -rf \"$d\"; }}; "
    + "; ".join(f"{'fixed' if name == 'hf' else 'probe'} {name} {shlex.quote(url)}" for name, url in ENDPOINTS)
)
_UPLOAD_PROBES = (
    # wget cannot say how much of a body went out, so an upload reads CAP_BYTES on success and nothing otherwise
    "; upl() { head -c "
    + str(CAP_BYTES)
    + " /dev/zero | tr '\\0' a >/tmp/u; s=$(up); "
    f"timeout {FETCH_TIMEOUT_SECONDS} wget -q -O /dev/null --post-file=/tmp/u \"$2\" 2>/tmp/e; rc=$?; e=$(up); "
    f'n=0; [ "$rc" = 0 ] && n={CAP_BYTES}; rm -f /tmp/u; '
    f'echo "{MARKER} ep=$1 bytes=$n start=$s end=$e rc=$rc"; '
    f"echo \"{MARKER}_err ep=$1 $(head -c {_TAIL_CHARS} /tmp/e | tr '\\n' ' ')\"; }}; "
    + "; ".join(f"upl {name} {shlex.quote(url)}" for name, url in UPLOAD_ENDPOINTS)
)
_DOWNLOAD_SCRIPT = _DOWNLOAD_PROBES + "; exit 0"
_FETCH_SCRIPT = _DOWNLOAD_PROBES + _UPLOAD_PROBES + "; exit 0"


def download_speed_command(sysbox: bool, script: str = _FETCH_SCRIPT) -> str:
    """A throwaway container on the rentals bridge, under sysbox-runc where renters get it.

    Pods run on RENTAL_NETWORK_NAME (own DNS and MTU), so that is the path to measure. The node creates it at its
    first rental; until then the probe falls back to the default bridge and says which one it used.
    """
    runtime = "--runtime=sysbox-runc " if sysbox else ""
    return (
        f"net=bridge; /usr/bin/docker network inspect {RENTAL_NETWORK_NAME} >/dev/null 2>&1 && "
        f"net={RENTAL_NETWORK_NAME}; echo \"{MARKER}_net name=$net\"; "
        f"/usr/bin/docker run --rm --network \"$net\" {runtime}--entrypoint /bin/sh {ALPINE_HELPER_IMAGE} "
        f"-c {shlex.quote(script)}"
    )


@dataclass(frozen=True)
class EndpointReading:
    endpoint: str
    bytes: int = 0
    seconds: float | None = None
    mbps: float | None = None
    # None = measured; else why not: dns_failed, unreachable, timeout, connection_reset, http_error, no_output, other
    error: str | None = None
    detail: str | None = None
    network: str | None = None


class Judgement(NamedTuple):
    is_failing: bool
    has_no_verdict: bool
    # the readings the failure rests on: every slow one, or the one cut endpoint the validator reached
    failed: tuple[EndpointReading, ...] = ()
    # what the fleet comparison found (logged)
    would_fail: tuple[EndpointReading, ...] = ()


def _error_kind(stderr: str) -> str:
    text = stderr.lower()
    if "bad address" in text or "name or service not known" in text:
        return "dns_failed"
    if "server returned error" in text:
        return "http_error"
    if "refused" in text or "unreachable" in text or "no route" in text:
        return "unreachable"
    # the connection opened but was cut mid-handshake or mid-transfer, while DNS and routing still work
    if "reset by peer" in text or "eof" in text or "handshake" in text or "closed prematurely" in text:
        return "connection_reset"
    return "other"


def parse_download_speed(stdout: str, extra: tuple[str, ...] = ()) -> list[EndpointReading]:
    """One reading per endpoint (and per `extra` name the caller's script also probes); an endpoint with no marker
    line is `no_output`."""
    fields: dict[str, dict[str, str]] = {}
    errors: dict[str, str] = {}
    network = None
    for line in (stdout or "").splitlines():
        if line.startswith(f"{MARKER}_net name="):
            network = line[len(f"{MARKER}_net name=") :].strip() or None
        elif line.startswith(f"{MARKER}_err ep="):
            name, _, text = line[len(f"{MARKER}_err ep=") :].partition(" ")
            errors[name] = text.strip()
        elif line.startswith(f"{MARKER} "):
            tokens = dict(t.partition("=")[::2] for t in line[len(MARKER) :].split())
            fields[tokens.get("ep", "")] = tokens
    readings = []
    for name in [n for n, _ in ENDPOINTS + UPLOAD_ENDPOINTS] + list(extra):
        reading = fields.get(name)
        detail = errors.get(name, "")[:_TAIL_CHARS] or None
        if reading is None:
            readings.append(EndpointReading(name, error="no_output"))
            continue
        try:
            got = int(reading.get("bytes", "0"))
            seconds = float(reading["end"]) - float(reading["start"])
            rc = int(reading.get("rc") or -1)
        except (KeyError, ValueError):
            readings.append(EndpointReading(name, error="no_output", detail=detail))
            continue
        timed_out = rc in _TIMEOUT_EXITS
        if got >= CAP_BYTES or (got > 0 and (rc == 0 or timed_out)):
            # a timed-out fetch that read something is the slow reading itself, not an error; a full read is a
            # reading whatever wget's exit (head stops a large file at the cap and wget dies of SIGPIPE)
            mbps = got * 8 / max(seconds, 0.01) / 1e6
            readings.append(EndpointReading(name, got, seconds, mbps))
        elif timed_out and name in dict(UPLOAD_ENDPOINTS):
            # CAP_BYTES not sent in the time: the upload ran at most this fast, a slow reading, not an error
            upper = CAP_BYTES * 8 / max(seconds, 0.01) / 1e6
            readings.append(EndpointReading(name, 0, seconds, upper, detail="upper bound: the upload did not finish"))
        elif timed_out:
            readings.append(EndpointReading(name, got, seconds, error="timeout", detail=detail))
        else:
            readings.append(
                EndpointReading(name, got, seconds, error=_error_kind(detail or ""), detail=detail)
            )
    return [replace(r, network=network) for r in readings]


def phase_offset_seconds(uuid: str) -> float:
    """Where in each interval the node's measurement falls, stable per executor, so a deploy doesn't measure the fleet at once."""
    fraction = int(hashlib.sha256(uuid.encode()).hexdigest()[:12], 16) / 16**12
    return fraction * settings.CONTAINER_DOWNLOAD_SPEED_INTERVAL_HOURS * 3600


async def validator_reaches(url: str) -> bool:
    """The validator's own one-byte GET of the endpoint: if it fails too, the node's miss is not the node's."""
    try:
        timeout = aiohttp.ClientTimeout(total=_CONTROL_TIMEOUT_SECONDS)
        async with trusted_session(timeout=timeout) as session:
            async with session.get(url, headers={"Range": "bytes=0-0"}) as response:
                return response.status < 400
    except Exception:  # noqa: BLE001 — any failure is "cannot reach"
        return False


def _is_slow(r: EndpointReading) -> bool:
    if r.mbps is None:
        return False
    if r.endpoint in _UPLOAD_NAMES:
        return r.mbps < settings.CONTAINER_UPLOAD_SPEED_MIN_MBPS
    return r.mbps < settings.CONTAINER_DOWNLOAD_SPEED_MIN_MBPS


def _is_bad(r: EndpointReading) -> bool:
    """A reading the fleet comparison judges: a slow one, or an upload the container could not complete."""
    return _is_slow(r) or (r.endpoint in _UPLOAD_NAMES and r.error in NODE_SIDE_ERRORS)


def _remediation(state: "_State") -> str:
    """The instructions name the side this reading failed on: the upload counts only once its rule is enforced."""
    upload = settings.CONTAINER_SPEED_FLEET_RULE_ENFORCED and any(
        r.endpoint in _UPLOAD_NAMES and _is_bad(r) for r in state.readings
    )
    download = any(
        r.endpoint not in _UPLOAD_NAMES and (_is_slow(r) or r.error in NODE_SIDE_ERRORS) for r in state.readings
    )
    return container_network_remediation(upload=upload, download=download or not upload)


async def _record_fleet(ctx: Context, readings: list[EndpointReading], now: float) -> None:
    """This node's judged readings into each endpoint's fleet window, tagged with its hotkey."""
    for r in readings:
        if r.mbps is None and not _is_bad(r):
            continue
        await record_fleet_outcome(ctx, r.endpoint, _is_bad(r), now)


async def record_fleet_outcome(ctx: Context, key: str, bad: bool, now: float) -> None:
    """One judged outcome of this node into the fleet window `key`, tagged with its hotkey."""
    # JSON, so no field the miner reports can split an entry
    member = json.dumps([ctx.miner_hotkey, str(ctx.executor.uuid), round(now, 3), int(bad)])
    try:
        await ctx.services.redis.record_endpoint_speed(key, member, now, FLEET_WINDOW_SECONDS)
    except Exception:  # noqa: BLE001 — the window only loses this reading
        logger.warning(_m("Endpoint fleet window: reading not recorded", extra=get_extra_info(ctx.default_extra)))


async def _fleet_reads_slow(ctx: Context, endpoint: str, now: float) -> bool:
    """Whether the fleet comparison attributes a slow reading of this endpoint to the endpoint (DAH-6887)."""
    try:
        members = await ctx.services.redis.endpoint_speeds_since(endpoint, now - FLEET_WINDOW_SECONDS)
    except Exception:  # noqa: BLE001 — no comparison available
        logger.warning(_m("Endpoint fleet window unreadable", extra=get_extra_info(ctx.default_extra)))
        return True
    # each other provider's node counts once, by its latest reading in the window
    latest: dict[tuple[str, str], tuple[float, int]] = {}
    for m in members:
        try:
            hotkey, uuid, at, bad = json.loads(m)
            at, bad = float(at), int(bad)
            if not (isinstance(hotkey, str) and isinstance(uuid, str)):
                raise TypeError("node ids must be strings")  # a list or dict would not even key the dict below
        except (TypeError, ValueError):
            continue  # an entry in another format says nothing; the window holds the rest
        if hotkey != ctx.miner_hotkey and at >= latest.get((hotkey, uuid), (float("-inf"), 0))[0]:
            latest[(hotkey, uuid)] = (at, bad)
    others = [bad for _, bad in latest.values()]
    if len(others) < FLEET_MIN_READINGS:
        return True
    return sum(others) / len(others) >= FLEET_SLOW_SHARE


def _with_figure(ctx: Context, state: "_State", result: CheckResult) -> CheckResult:
    """The last measured fixed-time read into the specs the cycle reports; none, and the backend keeps what it has."""
    # only a read on the rentals network stands for a pod; a bridge fallback measured another path
    hf = next(
        (
            r
            for r in state.readings
            if r.endpoint == "hf" and r.error is None and r.mbps is not None and r.network == RENTAL_NETWORK_NAME
        ),
        None,
    )
    if hf is None:
        return result
    specs = {**ctx.state.specs, SPECS_KEY: round(hf.mbps, 1), SPECS_MEASURED_AT_KEY: state.at}
    return result.model_copy(update={"updates": {**result.updates, "state": replace(ctx.state, specs=specs)}})


@dataclass
class _State:
    at: float
    failures_in_a_row: int = 0
    readings: list[EndpointReading] = field(default_factory=list)
    measured: bool = False
    # failing readings in a row taken on the rentals bridge. Only these are enforced: a default-bridge reading (a
    # node with no rental yet) restarts the count, and a state saved without the field starts from 0.
    failing_readings_on_rentals_network: int = 0
    upload_http_errors_in_a_row: int = 0
    # where the interval runs from when it is not `at`: a probe brought forward by a rented reading (and the streak it
    # starts) keeps the schedule, so it never delays the next interval measurement
    interval_from: float | None = None

    def interval_anchor(self) -> float:
        return self.at if self.interval_from is None else self.interval_from

    def next_due_at(self) -> float:
        if self.failures_in_a_row > 0:
            return self.at + RETRY_SECONDS
        return self.interval_anchor() + settings.CONTAINER_DOWNLOAD_SPEED_INTERVAL_HOURS * 3600

    @classmethod
    def from_raw(cls, raw: Any) -> _State | None:
        try:
            data = json.loads(raw.decode() if isinstance(raw, bytes) else raw)
            return cls(
                at=float(data["at"]),
                failures_in_a_row=int(data.get("failures_in_a_row", 0)),
                readings=[EndpointReading(**r) for r in data.get("readings") or []],
                measured=bool(data.get("measured")),
                failing_readings_on_rentals_network=int(data.get("failing_readings_on_rentals_network", 0)),
                upload_http_errors_in_a_row=int(data.get("upload_http_errors_in_a_row", 0)),
                interval_from=None if data.get("interval_from") is None else float(data["interval_from"]),
            )
        except (TypeError, ValueError, KeyError, AttributeError):
            return None


async def rented_reading_failed_since(ctx: Context, since: float) -> bool:
    """Whether the rented throughput check's last reading of this node, taken after `since`, failed its network side
    by this check's minimums on the rentals network. Read only: that check's state is never written here."""
    # imported here: rented_throughput imports this module
    from .rented_throughput import _REDIS_PREFIX as RENTED_PREFIX
    from .rented_throughput import _State as RentedState

    try:
        raw = await ctx.services.redis.get(f"{RENTED_PREFIX}:{ctx.executor.uuid}")
    except Exception:
        return False
    rented = RentedState.from_raw(raw) if raw is not None else None
    if rented is None or rented.at <= since:
        return False
    reading, endpoints = rented.reading, rented.reading.get("endpoints") or []
    return (
        reading.get("network_verdict") == "fail"
        and reading.get("min_mbps") == settings.CONTAINER_DOWNLOAD_SPEED_MIN_MBPS
        and reading.get("min_upload_mbps") == settings.CONTAINER_UPLOAD_SPEED_MIN_MBPS
        and bool(endpoints)
        and all(isinstance(e, dict) and e.get("network") == RENTAL_NETWORK_NAME for e in endpoints)
    )


class ContainerDownloadSpeedCheck:
    """Measure what a renter's container gets from PyPI and Hugging Face, not what the host gets (CONTAINER_DOWNLOAD_SLOW).

    A node read 297-588 Mbps on the validator's host-side speed test while a renter container on it fetched
    from PyPI at under 1 Mbps: the host probe runs in the executor container on the host network and never
    crosses the docker bridge, NAT and runtime a renter's container does. This check starts a throwaway
    alpine container (sysbox-runc where the node has it, on the rentals bridge pods use) and reads up to
    CAP_BYTES of a pinned PyPI wheel and a pinned Hugging Face file, each under FETCH_TIMEOUT_SECONDS.

    The same container then posts CAP_BYTES to Cloudflare's speed-test sink (what the pod sends).

    Every measurement is logged as CONTAINER_DOWNLOAD_SPEED. A reading fails when every measured download is below
    CONTAINER_DOWNLOAD_SPEED_MIN_MBPS; when one download, or the upload (CONTAINER_UPLOAD_SPEED_MIN_MBPS), is slow
    and the fleet comparison does not attribute it to the endpoint; or when the container cannot reach an
    endpoint (DNS, refused, nothing read in time) that the validator itself reaches. An endpoint the validator cannot reach either, an HTTP error, or a
    container that did not run is no verdict. READINGS_BEFORE_VERDICT failing readings in a row (the second
    RETRY_SECONDS after the first) are the finding: a fail (CONTAINER_DOWNLOAD_SLOW, score 0) that stands
    until a reading passes, or CONTAINER_DOWNLOAD_SLOW_OBSERVED (logged only) when a failing reading in the
    streak was not taken on the rentals network. Idle nodes only (no pod, no filler: both would share the link), once per
    CONTAINER_DOWNLOAD_SPEED_INTERVAL_HOURS at a per-node phase, and at once when no streak is open and the rented
    throughput check's last reading of the node failed its network side by these minimums since this check's last
    reading (that reading only makes the check due; the streak counts this check's own readings).
    """

    check_id = "executor.validate.container_download_speed"
    fatal = True

    async def run(self, ctx: Context) -> CheckResult:
        if not settings.CONTAINER_DOWNLOAD_SPEED_CHECK_ENABLED:
            return self._skipped(ctx, "CONTAINER_DOWNLOAD_SPEED_CHECK_ENABLED is off")
        rented_data = ctx.state.rented_data
        rented_executor = rental_of_this_node(ctx)
        if rented_executor is not None and rented_executor.pods:
            return self._skipped(ctx, "rented")
        if rented_data is not None and rented_data.get_filler_containers(ctx.executor.uuid):
            return self._skipped(ctx, "filler running")

        # with the hotkey: a node copying another miner's UUID cannot write a slow streak onto the owner's
        key = f"{_REDIS_PREFIX}:{ctx.miner_hotkey}:{ctx.executor.uuid}"
        redis = ctx.services.redis
        try:
            legacy_key = f"{_REDIS_PREFIX}:{ctx.executor.uuid}"
            raw = await get_or_adopt_legacy(redis, key, legacy_key)
        except Exception:
            # without the last reading the interval cannot be kept; measuring every cycle is the cost to avoid
            logger.warning(_m("Container download speed: Redis unreadable", extra=get_extra_info(ctx.default_extra)))
            return self._skipped(ctx, "last reading unreadable in Redis")
        state = _State.from_raw(raw) if raw is not None else None
        now = time.time()
        if state is None:
            # first sight: due at the node's phase within the next interval
            state = _State(at=now - phase_offset_seconds(ctx.executor.uuid))
            await self._save(ctx, key, state)
        # a failing rented reading only makes the check due now and never counts toward the streak; an open streak keeps
        # its own retry spacing
        due = now >= state.next_due_at()
        if not due and not (state.failures_in_a_row == 0 and await rented_reading_failed_since(ctx, state.at)):
            return _with_figure(ctx, state, self._verdict(ctx, state, probed=False))
        anchor = state.interval_anchor()
        keep_schedule = not due or (state.failures_in_a_row > 0 and anchor < state.at)

        readings = await self._measure(ctx)
        judgement = await self._judge(ctx, readings)
        failing, no_verdict = judgement.is_failing, judgement.has_no_verdict
        unmeasured = [r for r in readings if r.mbps is None]
        upload_refused = no_verdict and all(r.endpoint in _UPLOAD_NAMES and r.error == "http_error" for r in unmeasured)
        upload_http_errors = state.upload_http_errors_in_a_row + 1 if upload_refused else 0
        if upload_http_errors > UPLOAD_HTTP_ERROR_READINGS_HELD:
            no_verdict = False
        on_rentals = all(r.network == RENTAL_NETWORK_NAME for r in readings)
        if failing:
            failures = state.failures_in_a_row + 1
            failing_on_rentals = state.failing_readings_on_rentals_network + 1 if on_rentals else 0
        elif no_verdict:
            failures, failing_on_rentals = state.failures_in_a_row, state.failing_readings_on_rentals_network
        else:
            failures = failing_on_rentals = 0
        state = _State(
            at=now,
            failures_in_a_row=failures,
            readings=readings,
            measured=not no_verdict,
            failing_readings_on_rentals_network=failing_on_rentals,
            upload_http_errors_in_a_row=upload_http_errors,
            interval_from=anchor if keep_schedule else None,
        )
        logger.info(
            _m(
                "CONTAINER_DOWNLOAD_SPEED",
                extra=get_extra_info(
                    {
                        **ctx.default_extra,
                        "endpoints": [asdict(r) for r in readings],
                        "min_mbps": settings.CONTAINER_DOWNLOAD_SPEED_MIN_MBPS,
                        "min_upload_mbps": settings.CONTAINER_UPLOAD_SPEED_MIN_MBPS,
                        "failing": failing,
                        "no_verdict": no_verdict,
                        "would_fail": [r.endpoint for r in judgement.would_fail],
                        "failures_in_a_row": failures,
                        "upload_http_errors_in_a_row": upload_http_errors,
                    }
                ),
            )
        )
        await self._save(ctx, key, state)
        return _with_figure(ctx, state, self._verdict(ctx, state, probed=True))

    async def _measure(self, ctx: Context) -> list[EndpointReading]:
        result = await ctx.runner.run(
            download_speed_command(bool(ctx.state.sysbox_runtime)),
            timeout=COMMAND_TIMEOUT_SECONDS,
            retryable=False,
        )
        readings = parse_download_speed(result.stdout or "")
        if result.error_type is not None or all(r.error == "no_output" for r in readings):
            detail = f"{result.error_type or 'exit ' + str(result.exit_code)}: {(result.error_message or result.stderr or '')}"
            return [
                EndpointReading(name, error="no_output", detail=detail[-_TAIL_CHARS:])
                for name, _ in ENDPOINTS + UPLOAD_ENDPOINTS
            ]
        return readings

    async def _judge(
        self, ctx: Context, readings: list[EndpointReading], *, fleet: list[EndpointReading] | None = None
    ) -> Judgement:
        """Slow on every measured download fails. Any other bad endpoint (one slow download, or a slow or failed upload)
        fails unless the fleet comparison attributes it to the endpoint. `fleet`: the readings the caller judges, the
        only ones recorded in the fleet window (default: all)."""
        now = time.time()
        enforced = settings.CONTAINER_SPEED_FLEET_RULE_ENFORCED
        await _record_fleet(ctx, readings if fleet is None else fleet, now)
        downloads = [r for r in readings if r.mbps is not None and r.endpoint not in _UPLOAD_NAMES]
        if downloads and max(r.mbps for r in downloads) < settings.CONTAINER_DOWNLOAD_SPEED_MIN_MBPS:
            return Judgement(is_failing=True, has_no_verdict=False, failed=tuple(downloads))
        bad = [r for r in readings if _is_bad(r) and not await _fleet_reads_slow(ctx, r.endpoint, now)]
        if bad and enforced:
            return Judgement(is_failing=True, has_no_verdict=False, failed=tuple(bad))
        for r in readings:
            if r.endpoint in _UPLOAD_NAMES:
                continue
            if r.error in NODE_SIDE_ERRORS and await validator_reaches(dict(ENDPOINTS)[r.endpoint]):
                return Judgement(is_failing=True, has_no_verdict=False, failed=(r,), would_fail=tuple(bad))
        # an endpoint left unmeasured (ours, or the endpoint's) and no failure: no verdict. Record-only, the upload
        # decides nothing, so an unmeasured one cannot hold a standing download failure either
        return Judgement(
            is_failing=False,
            has_no_verdict=any(r.mbps is None and (enforced or r.endpoint not in _UPLOAD_NAMES) for r in readings),
            would_fail=() if enforced else tuple(bad),
        )

    def _verdict(self, ctx: Context, state: _State, *, probed: bool) -> CheckResult:
        enforced = state.failing_readings_on_rentals_network >= READINGS_BEFORE_VERDICT
        what: dict[str, Any] = {
            "endpoints": [asdict(r) for r in state.readings],
            "min_mbps": settings.CONTAINER_DOWNLOAD_SPEED_MIN_MBPS,
            "probed_this_cycle": probed,
            "failures_in_a_row": state.failures_in_a_row,
            "enforced": enforced,
            "failing_readings_on_rentals_network": state.failing_readings_on_rentals_network,
        }
        if state.failures_in_a_row >= READINGS_BEFORE_VERDICT:
            template = Msg.SLOW if enforced else Msg.SLOW_OBSERVED
            event = render_message(
                template, ctx=ctx, check_id=self.check_id, what=what, remediation=_remediation(state)
            )
            return CheckResult(passed=not enforced, event=event)
        if not probed:
            what["read_at"] = state.at
            what["next_at"] = state.next_due_at()
            return self._skipped(ctx, "not due", last=what)
        if state.failures_in_a_row:
            template = Msg.SLOW_ONCE
        elif state.measured:
            template = Msg.OK
        else:
            template = Msg.UNMEASURED
        remediation = _remediation(state) if template is Msg.SLOW_ONCE else None
        return CheckResult(
            passed=True,
            event=render_message(template, ctx=ctx, check_id=self.check_id, what=what, remediation=remediation),
        )

    async def _save(self, ctx: Context, key: str, state: _State) -> None:
        payload = {
            "at": state.at,
            "failures_in_a_row": state.failures_in_a_row,
            "readings": [asdict(r) for r in state.readings],
            "measured": state.measured,
            "failing_readings_on_rentals_network": state.failing_readings_on_rentals_network,
            "upload_http_errors_in_a_row": state.upload_http_errors_in_a_row,
            "interval_from": state.interval_from,
        }
        try:
            await ctx.services.redis.set(key, json.dumps(payload), ex=_REDIS_TTL_SECONDS)
        except Exception:
            logger.warning(
                _m("Container download speed: could not record the reading", extra=get_extra_info(ctx.default_extra))
            )

    def _skipped(self, ctx: Context, reason: str, *, last: dict[str, Any] | None = None) -> CheckResult:
        what: dict[str, Any] = {"reason": reason}
        if last is not None:
            what["last"] = last
        return CheckResult(passed=True, event=render_message(Msg.SKIPPED, ctx=ctx, check_id=self.check_id, what=what))
