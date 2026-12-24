from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
import shlex
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal, NamedTuple

import aiohttp

from core.config import settings
from core.utils import _m, get_extra_info
from services.redis_service import get_or_adopt_legacy
from services.node_host import trusted_session

from ..messages import RegistryPullMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .rental_owner import rental_of_this_node

logger = logging.getLogger(__name__)

# library/hello-world's multi-arch index, pinned by digest (linux/amd64: one 2,415-byte layer). A digest
# never changes what it names, so every node pulls the same bytes, and a tag moving upstream cannot turn
# into a fleet-wide manifest_unknown. Unqualified `docker.io`, so dockerd sends it through
# the registry-mirrors in daemon.json first, the way it sends a renter's template image.
REGISTRY_PULL_IMAGE = "docker.io/library/hello-world@sha256:5e23090353324d887c48ad5e5c56d294eab81588df9605b07d1afe895f9cc8f8"
# Renters pull from GitHub's registry too, and a host whose DNS or proxy intercepts ghcr.io (answering it with another
# site's certificate) still pulls from Docker Hub. containerd's busybox 1.36 index, pinned by digest (linux/amd64:
# one 2.6 MB layer)
GHCR_PULL_IMAGE = "ghcr.io/containerd/busybox@sha256:7b3ccabffc97de872a30dfd234fd972a66d247c8cfc69b0550f276481852627c"
# a healthy pull of this image takes 1-4 s. Behind a mirror whose DNS lookups time out, dockerd waits out
# the lookup before each registry request and then falls back to Docker Hub: measured 51 s and over 60 s
# on two runs of the same setup, so a 60 s bound would pass the broken mirror about half the time
REGISTRY_PULL_TIMEOUT_SECONDS = 30
# busybox is 2.6 MB against hello-world's 2.4 kB: a node that runs renters' ghcr.io images needed 28.7 s
GHCR_PULL_TIMEOUT_SECONDS = 45
REGISTRY_PULL_MARKER = "lium_pull"
# the script's own bounds (10 + 10 + 20 + 10 + 45 + 20 s, each plus timeout's 5 s kill grace) and SSH
REGISTRY_PULL_COMMAND_TIMEOUT_SECONDS = 165
# a node fails once this many measured pulls in a row failed; a no-verdict pull neither counts nor resets
REGISTRY_PULL_FAILURES_BEFORE_VERDICT = 2
_REDIS_PREFIX = "registry_pull_probe"
_REDIS_TTL_SECONDS = 7 * 24 * 3600
_TAIL_CHARS = 600


# Cache by manifest URL, so neither a registry root nor an older image can vouch for a new digest.
def _manifest_url(image: str, registry: str) -> str:
    repository, digest = image.split("/", 1)[1].split("@")
    return f"https://{registry}/v2/{repository}/manifests/{digest}"


DOCKER_HUB_CONTROL_URL = _manifest_url(REGISTRY_PULL_IMAGE, "registry-1.docker.io")
GHCR_CONTROL_URL = _manifest_url(GHCR_PULL_IMAGE, "ghcr.io")
REGISTRY_PULL_CONTROLS = {
    REGISTRY_PULL_IMAGE: DOCKER_HUB_CONTROL_URL,
    GHCR_PULL_IMAGE: GHCR_CONTROL_URL,
}
# token URL, service, and the image's linux/amd64 layer: both registries redirect a layer to another host, which can be
# down while the manifest still answers
_PUBLIC_REGISTRIES = {
    DOCKER_HUB_CONTROL_URL: (
        "https://auth.docker.io/token",
        "registry.docker.io",
        "sha256:4f55086f7dd096d48b0e49be066971a8ed996521c2e190aa21b2435a847198b4",
    ),
    GHCR_CONTROL_URL: (
        "https://ghcr.io/token",
        "ghcr.io",
        "sha256:205dae5015e78dd8c4d302e3db4eb31576fac715b46d099fe09680ba28093a7a",
    ),
}
_INDEX_ACCEPT = "application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json"
_HUB_CONTROL_TIMEOUT_SECONDS = 10
_HUB_CONTROL_KEY = "registry_pull_hub_control"
HUB_CONTROL_TTL_SECONDS = 5 * 60
# the control's Redis read, fetch and write run under this lock, so one fetch comes out per window
_HUB_CONTROL_LOCK = asyncio.Lock()

# why a failed pull did not count: the validator cannot reach that registry either
NoVerdict = Literal["registry_down"]


# POSIX sh, run by the executor container's docker CLI against the host's dockerd, so the pull takes the
# node's configured registry path (registry-mirrors, then registry-1.docker.io) exactly as a rental's pull
# does. The image is removed first so the pull reaches the registry or mirror instead of the local store,
# and removed again after. Every docker call runs under `timeout` where the image has it; the pull's
# bound (30 s, ghcr.io 45 s) is the verdict's. Exit 0 always: the marker lines are the answer.
# The first line carries the image store next to the mirrors: `.Driver` is overlayfs on the containerd store
# (Docker 29's default for a new install) and overlay2 on the classic store a host upgraded from 28 keeps.
# The two pay a mirror's DNS wait differently (see REGISTRY_PULL_TIMEOUT_SECONDS and _IMAGE_STORE_BY_DRIVER).
def registry_pull_script(image: str) -> str:
    pull_timeout = GHCR_PULL_TIMEOUT_SECONDS if image == GHCR_PULL_IMAGE else REGISTRY_PULL_TIMEOUT_SECONDS
    return (
        f"img={image}; d=/usr/bin/docker; "
        'bounded() { s=$1; shift; if command -v timeout >/dev/null 2>&1; then timeout -k 5 "$s" "$@"; '
        'else "$@"; fi; }; '
        "info=$(bounded 10 $d info --format 'driver={{.Driver}} mirrors={{json .RegistryConfig.Mirrors}}' "
        "2>/dev/null | head -c 500); "
        f'echo "{REGISTRY_PULL_MARKER} ${{info:-mirrors=unknown}}"; '
        'if bounded 10 $d image inspect "$img" >/dev/null 2>&1; then cached=yes; else cached=no; fi; '
        'bounded 20 $d rmi -f "$img" >/dev/null 2>&1; '
        'if bounded 10 $d image inspect "$img" >/dev/null 2>&1; then '
        f'echo "{REGISTRY_PULL_MARKER} cached=$cached cache=still_present"; exit 0; fi; '
        f'echo "{REGISTRY_PULL_MARKER} cached=$cached cache=removed"; '
        "start=$(date +%s); "
        f'out=$(bounded {pull_timeout} $d pull -q "$img" 2>&1); rc=$?; '
        f'echo "{REGISTRY_PULL_MARKER} exit=$rc seconds=$(( $(date +%s) - start ))"; '
        f"printf '%s\\n' \"$out\" | tail -c {_TAIL_CHARS}; "
        'bounded 20 $d rmi -f "$img" >/dev/null 2>&1; exit 0'
    )


Outcome = Literal[
    "ok",
    "timeout",
    "tls_error",
    "dns_error",
    "unreachable",
    "manifest_unknown",
    "rate_limited",
    "auth_error",
    "other",
    "not_run",
]
# what fails a node (twice in a row): the registry path is broken, the way it broke the ticket-0361 node's rents.
# `unreachable` is a firewall or proxy that rejects or resets the connection rather than dropping it; a
# renter's uncached pull fails on it just the same
# `tls_error` is a certificate the daemon cannot verify for the registry's name: DNS or a proxy on the host's path
# answers for it, and a renter's login and pull fail the same way
FAILING_OUTCOMES = frozenset(
    {"timeout", "tls_error", "dns_error", "unreachable", "manifest_unknown"}
)
# no verdict either way: a Docker Hub 429 says the IP's anonymous quota is spent, not that the path is
# broken, and an auth or unclassified error, or a probe that did not run, measured nothing about it
UNMEASURED_OUTCOMES = frozenset({"rate_limited", "auth_error", "other", "not_run"})

# timeout(1)'s exit when it ended the command, and its SIGKILL after the grace period
_TIMEOUT_EXITS = frozenset({124, 137})
_RATE_LIMIT_MARKERS = ("toomanyrequests", "too many requests", "rate limit")
# a bare 429 as a word, never the hex of a digest in the error text
_HTTP_429_RX = re.compile(r"(?<![0-9a-f])429(?![0-9a-f])")
_DNS_MARKERS = (
    "no such host",
    "server misbehaving",
    "temporary failure in name resolution",
    "name or service not known",
    "dial udp",
)
_MANIFEST_MARKERS = ("manifest unknown", "manifest_unknown")
_TLS_MARKERS = ("x509:", "failed to verify certificate")
# the containerd image store's wording (Docker 29): `failed to resolve reference "<ref>": <ref>: not found`
_NOT_FOUND_RX = re.compile(r"(failed to resolve reference|manifest for) .*not found")
_AUTH_MARKERS = ("unauthorized", "authentication required", "is denied", "access denied")
# a TCP connect to the registry, or to the daemon's proxy (`proxyconnect tcp: dial tcp ...`), that was
# rejected: a REJECT --reject-with tcp-reset, icmp-host-unreachable or icmp-net-unreachable, or no route.
# Only `dial tcp`: the CLI failing to reach dockerd's own socket is `dial unix ...`, which says nothing
# about the registry path. A TCP connection to the registry that the path resets (`read tcp ...: read:
# connection reset by peer`) fails a renter's uncached pull the same way, so it counts too
_UNREACHABLE_RX = re.compile(
    r"dial tcp [^\s]+: connect: (connection refused|no route to host|network is unreachable)"
    r"|(dial|read|write) tcp [^\s]+: (connect|read|write): connection reset by peer"
)
_TIMEOUT_MARKERS = (
    "i/o timeout",
    "tls handshake timeout",
    "context deadline exceeded",
    "client.timeout exceeded",
    "timeout exceeded while awaiting headers",
)


# `docker info --format '{{.Driver}}'` → the image store. On the containerd store a mirror whose DNS lookups
# time out costs 10-20 s per registry request (72 s for hello-world unbounded), so the 30 s bound fails it;
# on the classic store it costs about 20 s once per pull, so the probe passes at about 20 s, and that is
# right: a template pulls in about 22 s there too
_IMAGE_STORE_BY_DRIVER = {"overlayfs": "containerd", "overlay2": "classic"}


@dataclass(frozen=True)
class PullReading:
    """What one run of registry_pull_script said."""

    outcome: Outcome
    mirrors: list[str] | None = None
    exit_code: int | None = None
    seconds: int | None = None
    cached_before: bool | None = None
    detail: str | None = None
    driver: str | None = None
    image: str = REGISTRY_PULL_IMAGE

    @property
    def failed(self) -> bool:
        return self.outcome in FAILING_OUTCOMES

    @property
    def image_store(self) -> str | None:
        return _IMAGE_STORE_BY_DRIVER.get(self.driver or "")

    def as_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {"outcome": self.outcome, "image": self.image}
        record["mirrors"] = self.mirrors
        if self.exit_code is not None:
            record["exit_code"] = self.exit_code
        if self.seconds is not None:
            record["seconds"] = self.seconds
        record["driver"] = self.driver
        record["image_store"] = self.image_store
        if self.cached_before is not None:
            record["cached_before"] = self.cached_before
        if self.detail:
            record["detail"] = self.detail[-_TAIL_CHARS:]
        return record


def classify_pull_error(exit_code: int, output: str) -> Outcome:
    """The outcome of a finished `docker pull`: ok on exit 0, else read off the daemon's error text.

    A DNS failure is named before a timeout: a mirror whose lookup times out reads
    `lookup docker.m.daocloud.io on 127.0.0.53:53: read udp ...: i/o timeout` (the ticket-0361 node).
    """
    if exit_code == 0:
        return "ok"
    text = (output or "").lower()
    if any(marker in text for marker in _RATE_LIMIT_MARKERS) or _HTTP_429_RX.search(text):
        return "rate_limited"
    if any(marker in text for marker in _TLS_MARKERS):
        return "tls_error"
    if "lookup " in text or any(marker in text for marker in _DNS_MARKERS):
        return "dns_error"
    if any(marker in text for marker in _MANIFEST_MARKERS) or _NOT_FOUND_RX.search(text):
        return "manifest_unknown"
    if any(marker in text for marker in _AUTH_MARKERS):
        return "auth_error"
    if _UNREACHABLE_RX.search(text):
        return "unreachable"
    if exit_code in _TIMEOUT_EXITS or any(marker in text for marker in _TIMEOUT_MARKERS):
        return "timeout"
    return "other"


def _parse_mirrors(raw: str) -> list[str] | None:
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    return None


def parse_pull_probe(stdout: str) -> PullReading:
    fields: dict[str, str] = {}
    other_lines: list[str] = []
    mirrors: list[str] | None = None
    driver: str | None = None
    for line in (stdout or "").splitlines():
        stripped = line.strip()
        if stripped.startswith(REGISTRY_PULL_MARKER) and "mirrors=" in stripped:
            # `lium_pull driver=overlayfs mirrors=[...]`; a daemon the CLI cannot reach still prints the
            # format's literal text, `driver= mirrors=`, which reads as unknown
            head, _, raw_mirrors = stripped.partition("mirrors=")
            mirrors = _parse_mirrors(raw_mirrors)
            for token in head[len(REGISTRY_PULL_MARKER) :].split():
                key, _, value = token.partition("=")
                if key == "driver" and value:
                    driver = value
        elif stripped.startswith(REGISTRY_PULL_MARKER):
            for token in stripped[len(REGISTRY_PULL_MARKER) :].split():
                key, _, value = token.partition("=")
                fields[key] = value
        elif stripped:
            other_lines.append(stripped)
    detail = "\n".join(other_lines)[-_TAIL_CHARS:] or None
    cached_before = {"yes": True, "no": False}.get(fields.get("cached", ""))

    if fields.get("cache") == "still_present":
        return PullReading(
            "not_run",
            mirrors=mirrors,
            cached_before=cached_before,
            detail="the image was still on the node after docker rmi; a pull would not reach the registry",
            driver=driver,
        )
    exit_raw = fields.get("exit")
    if exit_raw is None or not exit_raw.lstrip("-").isdigit():
        return PullReading(
            "not_run", mirrors=mirrors, detail=detail or "no pull output", driver=driver
        )
    exit_code = int(exit_raw)
    seconds_raw = fields.get("seconds", "")
    return PullReading(
        classify_pull_error(exit_code, detail or ""),
        mirrors=mirrors,
        exit_code=exit_code,
        seconds=int(seconds_raw) if seconds_raw.isdigit() else None,
        cached_before=cached_before,
        detail=None if exit_code == 0 else detail,
        driver=driver,
    )


def registry_pull_command(image: str = REGISTRY_PULL_IMAGE) -> str:
    return f"/bin/sh -c {shlex.quote(registry_pull_script(image))}"


# the state of a node first seen, before its first pull: the pull waits for the node's phase
_SCHEDULED = "scheduled"


def scheduled_pull_offset_seconds(uuid: str) -> float:
    """Where in each REGISTRY_PULL_PROBE_INTERVAL_HOURS the node's scheduled pull falls, stable per executor.

    Without it every idle node pulls in the first cycle after deploy and every interval after, so the pulls
    bunch into one cycle in each interval, and a provider's nodes behind one IP spend its Docker Hub quota at once.
    """
    interval = settings.REGISTRY_PULL_PROBE_INTERVAL_HOURS * 3600
    fraction = int(hashlib.sha256(uuid.encode()).hexdigest()[:12], 16) / 16**12
    return fraction * interval


def next_scheduled_pull(uuid: str, not_before: float) -> float:
    """The first of the node's phase slots at or after `not_before`."""
    interval = settings.REGISTRY_PULL_PROBE_INTERVAL_HOURS * 3600
    offset = scheduled_pull_offset_seconds(uuid)
    return offset + math.ceil((not_before - offset) / interval) * interval


class DockerHubAnswer(NamedTuple):
    reachable: bool
    seen: str


@dataclass(frozen=True)
class DockerHubControl:
    """The validator's own reading of Docker Hub at `at`, shared by every node for HUB_CONTROL_TTL_SECONDS."""

    at: float
    reachable: bool
    seen: str

    @classmethod
    def from_json(cls, raw: Any) -> DockerHubControl:
        data = json.loads(_decode(raw))
        return cls(at=float(data["at"]), reachable=bool(data["reachable"]), seen=str(data["seen"]))


@dataclass
class _ProbeState:
    """This validator's last pull reading for the node, kept in Redis between cycles."""

    at: float
    outcome: str
    failures_in_a_row: int = 0
    failures_by_image: dict[str, int] = field(default_factory=dict)
    reading: dict[str, Any] = field(default_factory=dict)
    no_verdict: str | None = None
    hub_control: DockerHubControl | None = None

    @property
    def standing_failure(self) -> bool:
        return self.failures_in_a_row >= REGISTRY_PULL_FAILURES_BEFORE_VERDICT

    def next_due_at(self, uuid: str) -> float:
        # an open streak is re-pulled on the retry even after a no-verdict pull, so a failure never stands
        # on a reading hours old
        if self.failures_in_a_row > 0:
            return self.at + settings.REGISTRY_PULL_PROBE_RETRY_MINUTES * 60
        if self.outcome == _SCHEDULED:
            return next_scheduled_pull(uuid, self.at)
        # the node's next phase slot at least half an interval on, so the gap is one interval once the node
        # is on its phase, and 3-9 h when it joins it (after a first sight or a streak that ended)
        return next_scheduled_pull(
            uuid, self.at + settings.REGISTRY_PULL_PROBE_INTERVAL_HOURS * 3600 / 2
        )

    def as_json(self) -> str:
        return json.dumps(
            {
                "at": self.at,
                "outcome": self.outcome,
                "failures_in_a_row": self.failures_in_a_row,
                "failures_by_image": self.failures_by_image,
                "reading": self.reading,
                "no_verdict": self.no_verdict,
                "hub_control": asdict(self.hub_control) if self.hub_control else None,
            }
        )

    @classmethod
    def from_raw(cls, raw: Any) -> _ProbeState | None:
        try:
            data = json.loads(raw.decode() if isinstance(raw, bytes) else raw)
            hub_control = data.get("hub_control")
            return cls(
                at=float(data["at"]),
                outcome=str(data["outcome"]),
                failures_in_a_row=int(data.get("failures_in_a_row", 0)),
                failures_by_image={k: int(v) for k, v in (data.get("failures_by_image") or {}).items()},
                reading=dict(data.get("reading") or {}),
                no_verdict=data.get("no_verdict"),
                hub_control=DockerHubControl(**hub_control) if hub_control else None,
            )
        except (TypeError, ValueError, KeyError, AttributeError):
            return None


class _RedisUnreadable(Exception):
    pass


def _decode(raw: Any) -> str:
    return raw.decode() if isinstance(raw, bytes) else str(raw)


async def probe_docker_hub(url: str = DOCKER_HUB_CONTROL_URL) -> DockerHubAnswer:
    """Confirm the exact public index and one of its layers independently, within one total time budget."""
    token_url, service, layer = _PUBLIC_REGISTRIES[url]
    repository, digest = url.split("/v2/", 1)[1].split("/manifests/")
    params = {"service": service, "scope": f"repository:{repository}:pull"}
    try:
        async with asyncio.timeout(_HUB_CONTROL_TIMEOUT_SECONDS), trusted_session() as session:
            async with session.get(token_url, params=params, allow_redirects=False) as response:
                if response.status != 200:
                    return DockerHubAnswer(False, f"registry authorization HTTP {response.status}")
                data = await response.json()
                token = data.get("token") if isinstance(data, dict) else None
                if not isinstance(token, str) or not token:
                    return DockerHubAnswer(False, "no public pull token")
            headers = {"Accept": _INDEX_ACCEPT, "Authorization": f"Bearer {token}"}
            async with session.head(url, headers=headers, allow_redirects=False) as response:
                if response.status != 200:
                    return DockerHubAnswer(False, f"manifest HTTP {response.status}")
                if response.headers.get("Docker-Content-Digest") != digest:
                    return DockerHubAnswer(False, "unconfirmed manifest digest")
            # a HEAD is answered by the registry itself; only a GET is sent on to the host that has the layer
            layer_url = f"{url.split('/manifests/')[0]}/blobs/{layer}"
            layer_headers = {"Authorization": f"Bearer {token}", "Range": "bytes=0-0"}
            async with session.get(layer_url, headers=layer_headers) as response:
                if response.status not in (200, 206):
                    return DockerHubAnswer(False, f"layer HTTP {response.status}")
                # one byte, not the body: a host that ignores Range sends the whole layer
                if not await response.content.read(1):
                    return DockerHubAnswer(False, "empty layer")
                return DockerHubAnswer(True, f"manifest HTTP 200, layer HTTP {response.status}")
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as exc:
        return DockerHubAnswer(False, type(exc).__name__)


class RegistryPullCheck:
    """Fail an idle node that cannot pull from Docker Hub or ghcr.io through its own registry path (REGISTRY_PULL_FAILED).

    The ticket-0361 node failed 16 rents in 24 h, every one of them a template image the node did not
    have cached: its dockerd pulls through the registry mirror docker.m.daocloud.io, whose DNS lookup times
    out, while cached templates started fine. The speed tests and the other checks never pull, so they
    passed it. This check runs a real `docker pull` of a tiny digest-pinned image (REGISTRY_PULL_IMAGE)
    after removing it, under a 30 s bound (ghcr.io: 45 s), and records the outcome and the daemon's registry
    mirrors. It pulls
    GHCR_PULL_IMAGE from ghcr.io the same way: a host whose DNS or proxy answered ghcr.io with another site's
    certificate pulled from Docker Hub fine while every renter's ghcr.io login and pull failed (`tls_error`).

    Bounded: only on idle nodes, at most once per REGISTRY_PULL_PROBE_INTERVAL_HOURS while no failure is
    open, and once per REGISTRY_PULL_PROBE_RETRY_MINUTES while one is (so the second reading, or a fixed
    node's recovery, comes soon). A Docker Hub 429 (anonymous pulls are counted
    per IP, and a provider's nodes can share one) is no verdict, never a failure. Between pulls the last
    reading stands. A node fails once REGISTRY_PULL_FAILURES_BEFORE_VERDICT measured pulls of the same image in a row
    failed (timeout, DNS error, unreachable, manifest unknown): REGISTRY_PULL_FAILED, score 0.

    A failed pull counts only if the validator independently confirms the pinned manifest digest and downloads a byte of
    its layer (cached for HUB_CONTROL_TTL_SECONDS; a cached answer counts only if read after the pull began); else it is REGISTRY_PULL_NO_VERDICT_HUB_DOWN, neither counting nor
    resetting the streak. An outage the validator cannot see (Docker Hub's CDN in one region, a mirror many
    providers share) is not guarded here.
    """

    check_id = "executor.validate.registry_pull"
    fatal = True

    async def run(self, ctx: Context) -> CheckResult:
        if not settings.REGISTRY_PULL_CHECK_ENABLED:
            return self._skipped(ctx, "REGISTRY_PULL_CHECK_ENABLED is off")
        if _is_rented(ctx):
            return self._skipped(ctx, "rented")
        try:
            last_state = await self._load(ctx)
        except _RedisUnreadable:
            # without the last reading the interval cannot be honoured; pulling every cycle would spend
            # the node's Docker Hub quota, so this cycle has no verdict
            return self._skipped(ctx, "last pull reading unreadable in Redis")

        now = time.time()
        if last_state is None:
            # first sight: the first pull waits for the node's phase, so a deploy does not pull the fleet at once
            last_state = _ProbeState(at=now, outcome=_SCHEDULED)
            await self._save(ctx, last_state)
        if now < last_state.next_due_at(ctx.executor.uuid):
            return self._verdict(ctx, last_state, probed=False)

        readings = [await self._pull(ctx, image) for image in REGISTRY_PULL_CONTROLS]
        streaks = {image: last_state.failures_by_image.get(image, 0) for image in REGISTRY_PULL_CONTROLS}
        # Before per-image counters, the deployed probe measured Docker Hub alone.
        if not last_state.failures_by_image and last_state.failures_in_a_row:
            legacy_image = last_state.reading.get("image", REGISTRY_PULL_IMAGE)
            if legacy_image in streaks:
                streaks[legacy_image] = last_state.failures_in_a_row
        controls: dict[str, DockerHubControl] = {}
        for pull in readings:
            if pull.outcome == "ok":
                streaks[pull.image] = 0
            elif pull.failed:
                async with _HUB_CONTROL_LOCK:
                    control = await self._read_docker_hub_control(
                        ctx, time.time(), pull_started=now, url=REGISTRY_PULL_CONTROLS[pull.image]
                    )
                controls[pull.image] = control
                if control.reachable:
                    streaks[pull.image] += 1

        # Show the image responsible for the verdict, preferring a measured failure on ties.
        reading = max(
            readings,
            key=lambda r: (streaks[r.image], r.failed, r.outcome != "ok"),
        )
        hub_control = controls.get(reading.image)
        no_verdict: NoVerdict | None = "registry_down" if hub_control and not hub_control.reachable else None
        state = _ProbeState(
            at=now,
            outcome=reading.outcome,
            failures_in_a_row=streaks[reading.image],
            failures_by_image=streaks,
            reading=reading.as_record(),
            no_verdict=no_verdict,
            hub_control=hub_control,
        )
        await self._save(ctx, state)
        return self._verdict(ctx, state, probed=True)

    async def _read_docker_hub_control(
        self, ctx: Context, now: float, *, pull_started: float, url: str = DOCKER_HUB_CONTROL_URL
    ) -> DockerHubControl:
        """The validator's cached reading of this manifest, fetched again once stale. Runs under _HUB_CONTROL_LOCK.

        A pull can take REGISTRY_PULL_COMMAND_TIMEOUT_SECONDS, so a cached "reachable" counts the failure only if
        it was read after the pull began; else the image may have disappeared during the pull, and it is read again.
        A cached "unreachable" stands for the whole window, so an outage costs one fetch per window."""
        redis = ctx.services.redis
        key = f"{_HUB_CONTROL_KEY}:{url}"
        try:
            raw = await redis.get(key)
            cached = DockerHubControl.from_json(raw) if raw is not None else None
            if (
                cached is not None
                and now - cached.at < HUB_CONTROL_TTL_SECONDS
                and (not cached.reachable or cached.at >= pull_started)
            ):
                return cached
        except Exception:
            logger.warning(
                _m("Registry pull: the cached registry control is unreadable; fetching it again"),
                exc_info=True,
            )
        answer = await probe_docker_hub(url)
        control = DockerHubControl(at=now, reachable=answer.reachable, seen=answer.seen)
        try:
            await redis.set(key, json.dumps(asdict(control)), ex=HUB_CONTROL_TTL_SECONDS)
        except Exception:
            logger.warning(_m("Registry pull: could not cache the registry control"), exc_info=True)
        if not control.reachable:
            logger.warning(
                _m(
                    "REGISTRY_PULL_NO_VERDICT_HUB_DOWN: the validator could not confirm this manifest; "
                    f"its failed pulls are no verdict for the next {HUB_CONTROL_TTL_SECONDS // 60} minutes",
                    extra=get_extra_info({"url": url, "seen": control.seen}),
                )
            )
        return control

    def _verdict(self, ctx: Context, state: _ProbeState, *, probed: bool) -> CheckResult:
        what: dict[str, Any] = {
            "pull": state.reading,
            "probed_this_cycle": probed,
            "failures_in_a_row": state.failures_in_a_row,
        }
        if not probed:
            what["read_at"] = state.at
            what["next_pull_at"] = state.next_due_at(ctx.executor.uuid)
        if state.no_verdict is not None:
            what["no_verdict"] = state.no_verdict
        if state.hub_control is not None:
            what["registry_control"] = asdict(state.hub_control)
        if state.standing_failure:
            event = render_message(Msg.REGISTRY_PULL_FAILED, ctx=ctx, check_id=self.check_id, what=what)
            return CheckResult(passed=False, event=event)
        if not probed:
            return self._skipped(ctx, "not due", last=what)
        if state.no_verdict == "registry_down":
            template = Msg.REGISTRY_PULL_NO_VERDICT_HUB_DOWN
        elif state.outcome in FAILING_OUTCOMES:
            template = Msg.REGISTRY_PULL_FAILED_ONCE
        elif state.outcome == "ok":
            template = Msg.REGISTRY_PULL_OK
        else:
            template = Msg.REGISTRY_PULL_UNMEASURED
        event = render_message(template, ctx=ctx, check_id=self.check_id, what=what)
        return CheckResult(passed=True, event=event)

    async def _pull(self, ctx: Context, image: str) -> PullReading:
        result = await ctx.runner.run(
            registry_pull_command(image),
            timeout=REGISTRY_PULL_COMMAND_TIMEOUT_SECONDS,
            retryable=False,
        )
        if result.error_type is not None:
            return PullReading(
                "not_run", detail=f"{result.error_type}: {result.error_message}", image=image
            )
        reading = replace(parse_pull_probe(result.stdout), image=image)
        if reading.outcome in UNMEASURED_OUTCOMES:
            logger.info(
                _m(
                    "Registry pull probe reached no verdict",
                    extra=get_extra_info({**ctx.default_extra, **reading.as_record()}),
                )
            )
        return reading

    async def _load(self, ctx: Context) -> _ProbeState | None:
        try:
            raw = await get_or_adopt_legacy(
                ctx.services.redis,
                _state_key(ctx),
                f"{_REDIS_PREFIX}:{ctx.executor.uuid}",
            )
        except Exception as exc:
            logger.warning(
                _m(
                    "Registry pull probe could not read its last reading from Redis; no pull this cycle",
                    extra=get_extra_info(ctx.default_extra),
                ),
                exc_info=True,
            )
            raise _RedisUnreadable from exc
        return _ProbeState.from_raw(raw) if raw is not None else None

    async def _save(self, ctx: Context, state: _ProbeState) -> None:
        try:
            await ctx.services.redis.set(
                _state_key(ctx), state.as_json(), ex=_REDIS_TTL_SECONDS
            )
        except Exception:
            logger.warning(
                _m(
                    "Registry pull probe could not record its reading in Redis",
                    extra=get_extra_info(ctx.default_extra),
                ),
                exc_info=True,
            )

    def _skipped(
        self, ctx: Context, reason: str, *, last: dict[str, Any] | None = None
    ) -> CheckResult:
        what: dict[str, Any] = {"reason": reason}
        if last is not None:
            what["last"] = last
        event = render_message(Msg.SKIPPED, ctx=ctx, check_id=self.check_id, what=what)
        return CheckResult(passed=True, event=event)


def _state_key(ctx: Context) -> str:
    # with the hotkey: a node copying another miner's UUID cannot overwrite the owner's last pull
    return f"{_REDIS_PREFIX}:{ctx.miner_hotkey}:{ctx.executor.uuid}"


def _is_rented(ctx: Context) -> bool:
    rented_executor = rental_of_this_node(ctx)
    return rented_executor is not None and len(rented_executor.pods) > 0
