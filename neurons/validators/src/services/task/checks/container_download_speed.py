from __future__ import annotations

import hashlib
import json
import logging
import re
import shlex
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Any, NamedTuple

import aiohttp

from core.config import settings
from core.docker_utils import ALPINE_HELPER_IMAGE
from core.utils import _m, get_extra_info
from services.redis_service import EXPRESS_REDIS_SLOT, get_or_adopt_legacy
from services.rental_docker_sdk import RENTAL_NETWORK_LABELS, RENTAL_NETWORK_NAME, RENTAL_NETWORK_OPTIONS
from services.node_host import trusted_session

from ..messages import ContainerDownloadSpeedMessages as Msg
from ..messages import container_network_remediation, render_message
from ..pipeline import CheckResult, Context
from .rental_owner import rental_of_this_node
from .task_time import task_seconds_left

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
_UPLOAD_NAMES = frozenset(name for name, _ in UPLOAD_ENDPOINTS)
# DAH-7387: the specs keys that carry the node's last slow download and upload inside a container, for the listing
SPECS_KEYS = {"download": "container_download_mbps", "upload": "container_upload_mbps"}
# a fetch this long is mostly transfer; in a shorter one the lookup and the connection setup make a fast node read slow
SLOW_DOWNLOAD_SECONDS = 5
# A 16 MiB fetch far from the endpoint is mostly ramp-up: one connection read 74 to 100 Mbps where four over 12 s read
# 420 to 600 (two pods, 26 Dec). So a slow Hugging Face fetch is read again, longer and over several connections.
LONG_READ_FROM_SECONDS = 2
LONG_READ_SECONDS = 10
LONG_READ_STREAMS = 4
LONG_READ_STREAM_BYTES = 64 * 1024 * 1024
# Redis key -> (Mbps, seconds) of a node's last usable download or upload, until slow_download_mbps has saved it
_UNSAVED_DOWNLOADS: dict[str, tuple[float, float]] = {}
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
    "probe() { s=$(up); "
    f"n=$( {{ timeout {FETCH_TIMEOUT_SECONDS} wget -q -O - \"$2\" "
    f"2>/tmp/e; echo $? >/tmp/rc; }} | head -c {CAP_BYTES} | wc -c); e=$(up); "
    f'echo "{MARKER} ep=$1 bytes=$n start=$s end=$e rc=$(cat /tmp/rc 2>/dev/null)"; '
    f"echo \"{MARKER}_err ep=$1 $(head -c {_TAIL_CHARS} /tmp/e | tr '\\n' ' ')\"; }}; "
    + "; ".join(f"probe {name} {shlex.quote(url)}" for name, url in ENDPOINTS)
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
_FETCH_SCRIPT = _DOWNLOAD_PROBES + _UPLOAD_PROBES + "; exit 0"

# DAH-7387: a short burst to the nearby anycast edge passed while a renter lost 1.3-1.7% at 63 KB/s on long paths.
# The pod path's packet loss and one long-RTT flow are recorded with every reading; no verdict reads them yet.
LOSS_TARGETS = ("1.1.1.1", "8.8.8.8")
LOSS_PACKETS = 50
LONG_RTT_SECONDS = 10
# the pings still running after fast fetches
PING_SECONDS = LOSS_PACKETS // 5 + 5
PATH_MARKER = "lium_path"
# printed once the fetches are done, before the path read waits on the pings and runs the flow
PATH_BEGIN = f"{PATH_MARKER}_begin"
# starts the long download's result line
LONG_MARK = f"{PATH_MARKER}_long"
_LOSS_RX = re.compile(r"(\d+) packets transmitted, (\d+) (?:packets )?received")
# exit codes of a flow that ran its full time: timeout's kill (busybox 143, coreutils 124) or the sink closing it (0)
_FLOW_RAN_RCS = ("0", "124", "143")


def _tx_bytes_cmd(dev: str = "/proc/net/dev") -> str:
    """Bytes the container's own network namespace has sent, summed over its interfaces but lo. /proc/net/dev is the
    process's namespace; /sys/class/net under sysbox-runc lists the host's interfaces and has no eth0."""
    return f"sed 's/:/ /' {dev} | awk 'NR>2 && $1!=\"lo\" {{s+=$10}} END {{print s+0}}'"


def _rtt_err_cmd(rc_file: str = "/tmp/lrc", err_file: str = "/tmp/le") -> str:
    """The flow's error: the client's stderr, or its exit code when it failed without a word (busybox nc to a closed
    port exits 1 silently). A flow still running, or one that ran its full time, has none."""
    ran = "|".join(_FLOW_RAN_RCS)
    return (
        f"r=$(cat {rc_file} 2>/dev/null); e=$(head -c {_TAIL_CHARS} {err_file} 2>/dev/null | tr '\\n' ' '); "
        f'case "$r" in ""|{ran}) ;; *) [ -n "$e" ] || e="nc exited rc=$r" ;; esac; '
        f'echo "{PATH_MARKER}_rtt_err $e"'
    )


def _sink() -> tuple[str, str] | None:
    host, _, port = settings.CONTAINER_LONG_RTT_SINK.rpartition(":")
    return (host, port) if host and port.isdigit() else None


def path_seconds() -> int:
    """What the path read adds to a reading: the pings, the long download with its kill grace, and the flow (its warm-up
    included) only when a sink is set."""
    return PING_SECONDS + LONG_READ_SECONDS + 2 + (LONG_RTT_SECONDS if _sink() else 0)


def _long_read() -> str:
    """The Hugging Face file over LONG_READ_STREAMS connections, when its short fetch ($long, set after it) was slow. No
    byte count when a connection failed, that is, neither read its part nor ran the full time."""
    url = shlex.quote(dict(ENDPOINTS)["hf"])
    ran_full_time = "|".join(f'*" {rc}"' for rc in sorted(_TIMEOUT_EXITS))
    return (
        f'; if [ "$long" = 1 ]; then s=$(up); for i in $(seq {LONG_READ_STREAMS}); do '
        f"{{ timeout {LONG_READ_SECONDS} wget -q -O - {url} 2>/dev/null; echo $? >/tmp/r$i; }} "
        f"| head -c {LONG_READ_STREAM_BYTES} | wc -c >/tmp/l$i & done; wait; e=$(up); b=0; "
        f'for i in $(seq {LONG_READ_STREAMS}); do n=$(cat /tmp/l$i); case "$n $(cat /tmp/r$i)" in '
        f'"{LONG_READ_STREAM_BYTES} "*|{ran_full_time}) b=$((b+n));; *) b=; break;; esac; done; '
        f'echo "{LONG_MARK} bytes=$b start=$s end=$e"; fi'
    )


def network_script(upload: bool = True, path: bool = True) -> str:
    """The fetches (and the upload), with the pings to LOSS_TARGETS running alongside them, then each target's loss and,
    when CONTAINER_LONG_RTT_SINK (host:port) is set, one TCP flow to it for LONG_RTT_SECONDS. Its rate is the container's
    own namespace tx counter over the last seconds of the flow (busybox has no client that reports what it sent).
    A Hugging Face fetch of LONG_READ_FROM_SECONDS or more is then read again over several connections.
    path=False: the fetches alone."""
    uploads = _UPLOAD_PROBES if upload else ""
    if not path:
        return _DOWNLOAD_PROBES + uploads + "; exit 0"
    # s, e and n are still those of the last download, Hugging Face's
    was_slow = f'; long=$(awk "BEGIN {{ print ($n > 0 && $e - $s >= {LONG_READ_FROM_SECONDS}) }}")'
    fetches = _DOWNLOAD_PROBES + was_slow + uploads
    pings = "".join(
        f"ping -q -c {LOSS_PACKETS} -i 0.2 {t} >/tmp/p{i} 2>&1 & " for i, t in enumerate(LOSS_TARGETS)
    )
    loss = "; ".join(
        f"l=$(grep 'packets transmitted' /tmp/p{i} || tail -n 1 /tmp/p{i}); "
        f'echo "{PATH_MARKER}_loss target={t} $l"'
        for i, t in enumerate(LOSS_TARGETS)
    )
    sink = _sink()
    flow = ""
    if sink:
        host, port = sink
        warm = 2
        tx = _tx_bytes_cmd()
        flow = (
            f"; rm -f /tmp/lrc; (timeout {LONG_RTT_SECONDS + 1} nc {shlex.quote(host)} {port} </dev/zero >/dev/null "
            f"2>/tmp/le; echo $? >/tmp/lrc) & "
            f"sleep {warm}; a=$({tx}); sleep {LONG_RTT_SECONDS - warm}; b=$({tx}); "
            f'echo "{PATH_MARKER}_rtt bytes=$((b-a)) seconds={LONG_RTT_SECONDS - warm}"; '
            + _rtt_err_cmd()
        )
    return pings + fetches + f'; echo "{PATH_BEGIN}"; wait; ' + loss + _long_read() + flow + "; exit 0"


def parse_path(stdout: str) -> dict[str, Any]:
    """Each target's loss (None with the ping's own last line when it gave no count), the long download (None when the
    short one was fast) and the long-RTT flow's rate."""
    loss: list[dict[str, Any]] = []
    flow: dict[str, Any] | None = None
    long: dict[str, Any] | None = None
    err = None
    for line in (stdout or "").splitlines():
        if line.startswith(f"{PATH_MARKER}_loss target="):
            target, _, text = line[len(f"{PATH_MARKER}_loss target=") :].partition(" ")
            m = _LOSS_RX.search(text)
            sent, received = (int(m[1]), int(m[2])) if m else (None, None)
            loss.append(
                {
                    "target": target,
                    "sent": sent,
                    "received": received,
                    "loss_pct": round((sent - received) * 100 / sent, 1) if sent else None,
                    "detail": None if sent else text.strip()[:_TAIL_CHARS] or None,
                }
            )
        elif line.startswith(f"{LONG_MARK} "):
            tokens = dict(t.partition("=")[::2] for t in line[len(LONG_MARK) :].split())
            try:
                got, seconds = int(tokens["bytes"]), float(tokens["end"]) - float(tokens["start"])
            except (KeyError, ValueError):
                continue
            # less than every part in less than the full time: a connection was stopped early
            whole = got >= LONG_READ_STREAMS * LONG_READ_STREAM_BYTES or seconds > LONG_READ_SECONDS - 0.1
            if got > 0 and whole:
                mbps = round(got * 8 / max(seconds, 0.01) / 1e6, 1)
                long = {"bytes": got, "seconds": round(seconds, 2), "mbps": mbps}
        elif line.startswith(f"{PATH_MARKER}_rtt_err"):
            err = line[len(f"{PATH_MARKER}_rtt_err") :].strip() or None
        elif line.startswith(f"{PATH_MARKER}_rtt "):
            tokens = dict(t.partition("=")[::2] for t in line[len(f"{PATH_MARKER}_rtt") :].split())
            try:
                got, seconds = int(tokens["bytes"]), float(tokens["seconds"])
            except (KeyError, ValueError):
                continue
            flow = {"bytes": got, "seconds": seconds, "mbps": round(got * 8 / max(seconds, 0.01) / 1e6, 3)}
    if flow is not None:
        flow["detail"] = err
        if err:
            # the client failed (a refused or dropped connection): no rate was measured
            flow["mbps"] = None
    return {"loss": loss, "long_download": long, "long_rtt_upload": flow}


def _docker_flags(flag: str, values: dict[str, str]) -> str:
    return " ".join(f"{flag} {shlex.quote(f'{k}={v}')}" for k, v in values.items())


# The rentals bridge, made as the rental path makes it when it is missing: no container holds it since every pod has its
# own bridge, so a clean-up on the host can remove it in the middle of a rental.
ENSURE_RENTAL_NETWORK = (
    f"{{ /usr/bin/docker network inspect {RENTAL_NETWORK_NAME} || /usr/bin/docker network create --driver bridge "
    f"{_docker_flags('-o', RENTAL_NETWORK_OPTIONS)} {_docker_flags('--label', RENTAL_NETWORK_LABELS)} "
    f"{RENTAL_NETWORK_NAME}; }} >/dev/null 2>&1"
)


def download_speed_command(sysbox: bool, script: str = _FETCH_SCRIPT) -> str:
    """A throwaway container on the rentals bridge, under sysbox-runc where renters get it.

    Pods run on a bridge made like RENTAL_NETWORK_NAME (own DNS and MTU), so that is the path to measure. Where it
    cannot be made the probe falls back to the default bridge and says which one it used.
    """
    runtime = "--runtime=sysbox-runc " if sysbox else ""
    return (
        f"net=bridge; {ENSURE_RENTAL_NETWORK} && net={RENTAL_NETWORK_NAME}; echo \"{MARKER}_net name=$net\"; "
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
    # an upload that did not send CAP_BYTES within FETCH_TIMEOUT_SECONDS: no rate was measured (mbps stays None)
    unfinished: bool = False

    @property
    def judged_mbps(self) -> float | None:
        """The rate the verdict judges: the measured one, or for an unfinished upload the most it could have run at.
        Never stored or shown as a rate: an unfinished upload is reported as not finished."""
        if self.unfinished and self.seconds is not None:
            return CAP_BYTES * 8 / max(self.seconds, 0.01) / 1e6
        return self.mbps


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


def parse_download_speed(stdout: str) -> list[EndpointReading]:
    """One reading per endpoint; an endpoint with no marker line is `no_output`."""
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
    for name, _ in ENDPOINTS + UPLOAD_ENDPOINTS:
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
        elif timed_out and name in _UPLOAD_NAMES:
            # CAP_BYTES not sent in the time: a slow reading judged by its upper bound (judged_mbps), not an error
            readings.append(
                EndpointReading(
                    name, 0, seconds, detail=f"the upload did not finish in {FETCH_TIMEOUT_SECONDS} s", unfinished=True
                )
            )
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
    if r.judged_mbps is None:
        return False
    if r.endpoint in _UPLOAD_NAMES:
        return r.judged_mbps < settings.CONTAINER_UPLOAD_SPEED_MIN_MBPS
    return r.judged_mbps < settings.CONTAINER_DOWNLOAD_SPEED_MIN_MBPS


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
        if r.judged_mbps is None and not _is_bad(r):
            continue
        # JSON, so no field the miner reports can split an entry
        member = json.dumps([ctx.miner_hotkey, str(ctx.executor.uuid), round(now, 3), int(_is_bad(r))])
        try:
            await ctx.services.redis.record_endpoint_speed(r.endpoint, member, now, FLEET_WINDOW_SECONDS)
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


def _download_key(miner_hotkey: str, executor_uuid: str, direction: str = "download") -> str:
    return f"container_{direction}:{miner_hotkey}:{executor_uuid}"


def record_download(
    ctx: Context,
    readings: list[EndpointReading],
    path: dict[str, Any] | None,
    *,
    link_quiet: bool = True,
    long_quiet: bool = True,
) -> None:
    """Keep the Hugging Face download, the long one when the short one was slow, and the upload; a reading without a
    usable one leaves the last one standing. An unfinished upload counts as the most it could have run at. Other traffic
    can only lower a speed, so beside it (`link_quiet`, for the long download `long_quiet` too) a fast one still counts
    and a slow one does not. A bridge fallback did not measure the renter's path."""
    on_rentals = {r.endpoint: r for r in readings if r.network == RENTAL_NETWORK_NAME}
    uploads = [
        (r.judged_mbps, r.seconds) for name, r in on_rentals.items() if name in _UPLOAD_NAMES and r.judged_mbps is not None
    ]
    hf, download = on_rentals.get("hf"), None
    if hf and hf.mbps is not None and hf.seconds < LONG_READ_FROM_SECONDS:
        download = (hf.mbps, hf.seconds)
    elif hf and (long := (path or {}).get("long_download")):
        download = (long["mbps"], long["seconds"])
    for direction, speed, quiet in (
        ("download", download, link_quiet and long_quiet),
        ("upload", max(uploads, default=None), link_quiet),
    ):
        if speed is not None and (quiet or speed[1] < SLOW_DOWNLOAD_SECONDS):
            _UNSAVED_DOWNLOADS[_download_key(ctx.miner_hotkey, ctx.executor.uuid, direction)] = speed


async def slow_download_mbps(
    redis: Any, miner_hotkey: str, executor_uuid: str, direction: str = "download"
) -> float | None:
    """The node's last usable download (or upload), idle or rented, when it was slow; None when it was not."""
    key = _download_key(miner_hotkey, executor_uuid, direction)
    last = _UNSAVED_DOWNLOADS.get(key)
    try:
        if last is None:
            raw = await redis.get(key)
            last = json.loads(raw) if raw else None
        else:
            await redis.set(key, json.dumps(last), ex=_REDIS_TTL_SECONDS)
            _UNSAVED_DOWNLOADS.pop(key, None)
    except Exception:
        # a reading Redis refused stays in memory: sent now, saved in a later cycle
        logger.warning(
            _m("Container download: Redis read or save failed", extra={"executor_uuid": executor_uuid}), exc_info=True
        )
    if last is None or last[1] < SLOW_DOWNLOAD_SECONDS:
        return None
    return max(round(last[0], 1), 0.1)  # the backend reads 0 as unknown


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
        # a check someone asked for (Recheck, the end of maintenance) reads a standing failure again: the owner may have
        # just repaired the node, and the stored reading would answer that it still fails
        stands = state.failing_readings_on_rentals_network >= READINGS_BEFORE_VERDICT
        due = now >= state.next_due_at() or (stands and EXPRESS_REDIS_SLOT.get())
        if not due and not (state.failures_in_a_row == 0 and await rented_reading_failed_since(ctx, state.at)):
            return self._verdict(ctx, state, probed=False)
        anchor = state.interval_anchor()
        keep_schedule = not due or (state.failures_in_a_row > 0 and anchor < state.at)

        readings, path = await self._measure(ctx)
        record_download(ctx, readings, path)
        judgement = await self._judge(ctx, readings)
        failing, no_verdict = judgement.is_failing, judgement.has_no_verdict
        unmeasured = [r for r in readings if r.judged_mbps is None]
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
                        "path": path,
                    }
                ),
            )
        )
        await self._save(ctx, key, state)
        return self._verdict(ctx, state, probed=True)

    async def _measure(self, ctx: Context) -> tuple[list[EndpointReading], dict[str, Any] | None]:
        # DAH-7387: the record-only path read only when the cycle has its seconds on top of the fetches; else the
        # reading runs without it (path None), so it never delays the cycle's result
        path_read = task_seconds_left(ctx) >= COMMAND_TIMEOUT_SECONDS + path_seconds()
        result = await ctx.runner.run(
            download_speed_command(bool(ctx.state.sysbox_runtime), network_script(path=path_read)),
            timeout=COMMAND_TIMEOUT_SECONDS + (path_seconds() if path_read else 0),
            retryable=False,
        )
        readings = parse_download_speed(result.stdout or "")
        path = parse_path(result.stdout or "") if path_read else None
        if result.error_type is not None or all(r.error == "no_output" for r in readings):
            detail = f"{result.error_type or 'exit ' + str(result.exit_code)}: {(result.error_message or result.stderr or '')}"
            return [
                EndpointReading(name, error="no_output", detail=detail[-_TAIL_CHARS:])
                for name, _ in ENDPOINTS + UPLOAD_ENDPOINTS
            ], path
        return readings, path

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
            has_no_verdict=any(r.judged_mbps is None and (enforced or r.endpoint not in _UPLOAD_NAMES) for r in readings),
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
