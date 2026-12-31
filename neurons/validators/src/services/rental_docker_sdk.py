from __future__ import annotations

import asyncio
import http.client
import ipaddress
import logging
import posixpath
import re
import shlex
import socket as socket_module
import tempfile
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

import requests
import urllib3

from core.utils import _m, get_extra_info
from datura.rental_egress import POD_NETWORK_LABEL, RENTAL_NETWORK_NAME, is_rental_network  # noqa: F401 - re-exported
from datura.requests.miner_requests import ExecutorSSHInfo
from services.const import RENTAL_CPU_COUNT_LABEL, RENTAL_MEMORY_GB_LABEL
from services.image_flatten import FLATTENED_IMAGE_REPO
from services.node_host import NodeHostError, dial_validated, reports_registered_host_key, resolve_node_host
from services.static_sshd import ENVIRONMENT_SCRIPT


# 1 h: no rental pull that succeeded in 30 days took more than 44 min (DAH-3720).
DEFAULT_DOCKER_PULL_TIMEOUT_SECONDS = 60 * 60
# A stuck pull is told from a slow one by its own progress: a pull that moves under this many bytes and
# advances in no other unit (a layer status change, an unpack's seconds counter) in a whole window has stalled,
# and fails then instead of at the 1 h deadline.
# 64 MiB in 10 min is under 1 Mbps; the slowest rental pulls that finished moved far more.
PULL_STALL_WINDOW_SECONDS = 10 * 60
PULL_STALL_MIN_BYTES = 64 * 1024 * 1024
_REGISTRY_DIGEST_TIMEOUT_SECONDS = 10
_DOCKER_EXEC_READY_TIMEOUT_SECONDS = 15
_DOCKER_EXEC_READY_POLL_INTERVAL_SECONDS = 0.5
_DOCKER_EXEC_TRANSIENT_RETRY_DELAYS_SECONDS = (1, 2, 4, 8)
RENTAL_CREATE_TOKEN_LABEL = "io.lium.create-token"
# Docker's default pools give each bridge a /16 or /20, about 30 per host; past that every create fails
# "fully subnetted". A pod bridge then gets a /28 of its own from this range, never one a host route uses.
POD_NETWORK_FALLBACK_RANGE = ipaddress.ip_network("10.200.0.0/16")
# then the next /16s of this block, as rarely used: a LAN reached through the default route has no route here to avoid
_POD_NETWORK_FALLBACK_SPACE = ipaddress.ip_network("10.200.0.0/13")
_POD_NETWORK_FALLBACK_PREFIX = 28
_POD_NETWORK_FALLBACK_ATTEMPTS = 8
_POOLS_EXHAUSTED_MARKERS = ("fully subnetted", "non-overlapping")
_ROUTE_TYPES = {"unicast", "local", "broadcast", "multicast", "anycast", "unreachable", "blackhole", "prohibit", "throw", "nat"}
# Guards only the swap of docker-py's module-global SSHHTTPAdapter while an APIClient is built. The
# SSH connect and the daemon's version request run after it is released: under it, one host that
# never answers a channel open (paramiko waits up to 1 h) held every other rental's client build.
_DOCKER_SDK_SSH_ADAPTER_LOCK = threading.Lock()
# A dropped SSH transport under a Docker SDK call costs one re-open (bounded by these paramiko
# timeouts) plus one more attempt of the same call with its own timeout; there is no third try.
_DOCKER_SSH_REOPEN_TIMEOUT_SECONDS = 15
# a create that outlived the client's read timeout holds its name in dockerd until it registers the container
_INFLIGHT_CREATE_POLL_SECONDS = 2
# the resume's overall bound on dockerd holding the pod's name: far past the slowest create seen (2 min in prod, a
# create copying a large image into a new volume), so a slow create is still adopted, while a name dockerd never
# frees fails the create instead of retrying forever and holding the executor's other creates. A container that
# registers after it is a closed pod's container, which the next create's sweep of closed pods removes.
_INFLIGHT_CREATE_DEADLINE_SECONDS = 600
TRANSPORT_ERROR_CLASS = "transport"
# The texts docker-py/urllib3/paramiko produce when the SSH channel under a Docker call is gone.
# Plain substrings, matched against every exception text in the cause chain.
_TRANSPORT_ERROR_TEXTS = (
    "Read timed out",
    "'NoneType' object has no attribute 'settimeout'",
    "SSH session not active",
    "SSH transport dropped",
    "Socket is closed",  # paramiko: a send over a channel whose transport is gone
    # http.client/urllib3 when the link drops mid-call. "Broken pipe" and "Connection reset by
    # peer" are not here: a container's own stderr says them; they count by type, below
    "Remote end closed connection without response",
    "Timeout opening channel",  # paramiko: open_session got no answer within its timeout
    "('Connection aborted.',",
)
_TRANSPORT_ERROR_TYPES = (
    EOFError,
    ConnectionResetError,  # RemoteDisconnected is one too
    ConnectionAbortedError,
    BrokenPipeError,
    http.client.IncompleteRead,
)
# paramiko's EOFError has no text; the SDK client wraps it as "<operation> failed: EOFError".
_TRANSPORT_EOF_SUFFIX = ": EOFError"
_T = TypeVar("_T")


def docker_size(gb: float) -> str:
    """A Docker size string with no fraction: Docker refuses one like `36.5g`, so a half GiB goes as whole MiB."""
    return f"{int(gb)}g" if gb == int(gb) else f"{int(gb * 1024)}m"


# DAH-2475: the Docker SDK is synchronous, so every call below has to run in a thread. It must not be
# the event loop's default executor: asyncio resolves DNS there too (loop.getaddrinfo runs in it), and
# a wave of filler creates fills that pool with minutes-long pulls. Name resolution then queues behind
# them and every new Redis/WebSocket connection times out before it ever reaches the socket. A thread
# pool is FIFO, so a bigger default pool does not help — the queue has to be a separate one.
_DOCKER_EXECUTOR_MAX_WORKERS = 32
_DOCKER_EXECUTOR = ThreadPoolExecutor(
    max_workers=_DOCKER_EXECUTOR_MAX_WORKERS, thread_name_prefix="docker-sdk"
)
# DAH-3199: rentals run on user-defined bridges with inter-container traffic off, never on docker0.
# DAH-6737: each rental container gets a bridge of its own (rental_network_for), so no two tenants share
# a link: the host is the only other station on it. `lium-rentals` stays as the host's template (its
# MTU, set by the provider, is copied into every rental's own bridge) and as the network the
# validator's own probes measure on. Published ports still arrive through the host and NAT egress is
# untouched. The names and the pod label are the ones the executor's egress rules follow (datura.rental_egress).
RENTAL_NETWORK_ICC_OPTION = "com.docker.network.bridge.enable_icc"
RENTAL_NETWORK_MTU_OPTION = "com.docker.network.driver.mtu"
RENTAL_NETWORK_OPTIONS = {RENTAL_NETWORK_ICC_OPTION: "false"}
RENTAL_NETWORK_LABELS = {"io.lium.purpose": "rental-isolation"}
# marks a rental's own bridge; only these are ever removed, and only once no container references them
POD_NETWORK_LABELS = {**RENTAL_NETWORK_LABELS, POD_NETWORK_LABEL: "pod"}


def rental_network_for(container_name: str) -> str:
    """The bridge of this rental container alone (DAH-6737); a renamed-aside edit original keeps sharing it."""
    return f"{RENTAL_NETWORK_NAME}-{container_name}"
# a filler create sweeps only unmounted volumes with this label: a customer's volume never has it
FILLER_VOLUME_LABELS = {"io.lium.workload": "filler"}
logger = logging.getLogger(__name__)


async def _in_docker_thread(func: Callable, /, *args, **kwargs):
    # runs a blocking Docker SDK call in the dedicated pool instead of the loop's default executor
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_DOCKER_EXECUTOR, partial(func, *args, **kwargs))


async def _in_own_thread(func: Callable, /, *args, **kwargs):
    # a kept-layer recreate waits up to an hour per step for the helper on the node, and its undo half an hour for the
    # old container's start: 32 of them would hold every thread of the pool above, and every other Docker call would
    # queue behind them
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="docker-kept-layer")
    try:
        return await asyncio.get_running_loop().run_in_executor(executor, partial(func, *args, **kwargs))
    finally:
        executor.shutdown(wait=False)


class RentalDockerConnectionError(RuntimeError):
    """Raised when Docker SDK over SSH cannot be constructed safely."""


class HostDockerUnresponsive(RentalDockerConnectionError):
    """The host's dockerd gave no answer over a live SSH session (its version request at connect, or a
    `docker version` once a filler's rm timed out): a host fault, never retried on the same host."""


class ContainerCreateRefused(Exception):
    """Raised by a run spec's `before_create` (nothing was created; on the resume after a dropped create, created
    and never started), `before_start` or `before_start_call` (created, never started)."""


class RentalDockerOperationError(RuntimeError):
    """Raised when Docker SDK reports a rental Docker operation failure."""


class UncoveredImageVolumes(RentalDockerOperationError):
    """The image declares VOLUME paths (``targets``) the spec mounts nothing on: Docker made each an anonymous volume
    with no size, outside the pod's disk limit. The container is created, never started."""

    def __init__(self, targets: list[str]):
        super().__init__("the image declares a VOLUME path outside the pod's own volumes")
        self.targets = targets


class RentalDockerPullStalled(RentalDockerOperationError):
    """The pull moved under PULL_STALL_MIN_BYTES and advanced no other way in a PULL_STALL_WINDOW_SECONDS window."""


class InflightCreateNameStillHeld(RentalDockerOperationError):
    """The resume waited _INFLIGHT_CREATE_DEADLINE_SECONDS and dockerd still held the pod's name: the create fails."""


def created_container_id(exc: BaseException) -> str | None:
    """The ID of the container a failed run created, set on the failure by `_run_container_sync`."""
    return next((e.container_id for e in _iter_exception_chain(exc) if getattr(e, "container_id", None)), None)


class RentalPodBridgeGone(RentalDockerOperationError):
    """The pod's own bridge was removed on the host after its egress drop was applied (our reaper keeps it, see
    rental_egress_guard.reserve_pod_bridge): the start is refused, never made on a bridge the drop was not confirmed on
    (DAH-6737)."""


class RentalPodNetworkMoveFailed(RentalDockerOperationError):
    """Docker refused moving a stopped pod off its old network onto its own: the pod is left stopped; the host's
    Docker refused it (DAH-6737)."""


class ContainerNameTakenOnRetry(RentalDockerOperationError):
    """A transport retry of `run_container` found the spec's name already held by a container on another image."""


class ContainerNameHeldByOtherCreate(ContainerNameTakenOnRetry):
    """The same name, image and bridge, but another create's label: never this create's own leftover to remove."""


class RentalDockerTransportDropped(RentalDockerConnectionError):
    """The SSH channel under a Docker SDK call is gone.

    Raised by the rental SSH adapter where docker-py/urllib3 would otherwise dereference a
    `None` channel (`'NoneType' object has no attribute 'settimeout'`) or surface paramiko's bare
    `EOFError`; a typed error the retry below can recognise.
    """

    def __init__(self, detail: str):
        super().__init__(f"SSH transport dropped: {detail}")


# the typed errors of a Docker connection over SSH that dropped mid-call; a read timeout is not one
_TRANSPORT_DROP_TYPES = (
    RentalDockerTransportDropped,
    *_TRANSPORT_ERROR_TYPES,
    urllib3.exceptions.ProtocolError,
    requests.exceptions.ConnectionError,
    requests.exceptions.ChunkedEncodingError,
)


class RentalDockerTransportError(RentalDockerOperationError):
    """A Docker SDK call failed on a dropped SSH transport and its one retry did not recover it."""


class RentalDockerStartTimedOut(RentalDockerOperationError):
    """Docker gave no answer to a start within the time the caller allows: our limit, not a dropped connection."""


class RentalDockerTransportNotReopened(RentalDockerTransportError):
    """A Docker SDK call's SSH transport dropped and a new SSH connection to the node failed: the node stopped
    answering, as at the connect step, whatever the call was doing."""


class RentalDockerReconnectFailed(RentalDockerTransportDropped):
    """The adapter found the SSH session dead and could not connect again (docker-py asked for a connection
    during a call's retry): the node stopped answering, like `RentalDockerTransportNotReopened`."""


def _iter_exception_chain(exc: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    stack: list[BaseException | None] = [exc]
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        stack.append(current.__cause__)
        stack.append(current.__context__)
        # urllib3's MaxRetryError/ProtocolError and requests' ConnectionError carry the socket-level
        # error in `reason` or in args, not always as __cause__
        reason = getattr(current, "reason", None)
        if isinstance(reason, BaseException):
            stack.append(reason)
        for arg in getattr(current, "args", ()):
            if isinstance(arg, BaseException):
                stack.append(arg)


def is_rental_docker_start_timeout(exc: BaseException) -> bool:
    """True when our own limit ended a start, also when the cleanup after it failed with another error."""
    return any(isinstance(item, RentalDockerStartTimedOut) for item in _iter_exception_chain(exc))


def is_rental_docker_transport_error(exc: BaseException) -> bool:
    """True when `exc` (or anything in its cause chain) is a dropped-SSH-transport failure.

    Membership is by type (`RentalDockerTransportDropped`, paramiko's `EOFError`, http.client's
    `RemoteDisconnected`, a reset or broken pipe, a cut-off body, a urllib3 read timeout or protocol error) and by
    the exact texts those errors carry once wrapped into a string by the SDK
    client, so a `RentalDockerOperationError("Docker SDK run container failed: EOFError")` counts
    too. A Docker daemon answer (409, 500, no such image) is never a transport error.
    """
    for item in _iter_exception_chain(exc):
        if isinstance(item, _TRANSPORT_DROP_TYPES):
            return True
        # urllib3/requests raise these when the reply over the SSH channel is cut off mid-body
        # ("Connection broken: IncompleteRead", "Response ended prematurely"); by type, as a container's
        # own output can carry the same words
        if item.__class__.__name__ in {"ReadTimeoutError", "ReadTimeout", "ProtocolError", "ChunkedEncodingError"}:
            return True
        text = str(item)
        if text == "EOFError" or text.endswith(_TRANSPORT_EOF_SUFFIX):
            return True
        if any(marker in text for marker in _TRANSPORT_ERROR_TEXTS):
            return True
    return False


def is_rental_docker_transport_drop(exc: BaseException) -> bool:
    """True only when a typed dropped-connection error caused `exc`: no text match, and no exception
    merely raised while handling one, so a daemon answer or a command's own output never counts."""
    seen: set[int] = set()
    stack: list[BaseException | None] = [exc]
    while stack:
        item = stack.pop()
        if item is None or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, _TRANSPORT_DROP_TYPES):
            return True
        stack.append(item.__cause__)
        reason = getattr(item, "reason", None)
        stack.extend(a for a in (reason, *getattr(item, "args", ())) if isinstance(a, BaseException))
    return False


def rental_docker_error_class(exc: BaseException) -> str | None:
    """The failure class a create failure carries for the backend's counter, or None."""
    if is_rental_docker_transport_error(exc):
        return TRANSPORT_ERROR_CLASS
    return None


class ContainerGoneBeforeExec(RentalDockerOperationError):
    """The exec target has left the running state for good — `removing`, `exited`, `dead`, or
    already "No such container" — so no exec was attempted (a `restarting` container is waited
    for, a `paused` one is the plain error). ``state`` is the last inspect read while the
    container still answered, None once it is gone: OOMKilled and ExitCode are read from here,
    because the next inspect may find nothing.

    ``kill_detail`` is the text a kill reports: the message without Docker's refused-exec text
    ("is not running"), which the backend reads as the image exiting. The message keeps it for an
    image whose own command ended."""

    def __init__(
        self,
        message: str,
        *,
        container_name: str,
        state: ContainerStateSnapshot | None,
        kill_detail: str | None = None,
    ):
        super().__init__(message)
        self.container_name = container_name
        self.state = state
        self.kill_detail = kill_detail or message


class RentalDockerContainerRestartingError(RentalDockerOperationError):
    """The workload container kept restarting for the whole exec retry budget (DAH-3593).

    Docker answers every exec on a restarting container with the same 409, which says nothing
    about why the workload keeps exiting. The message here names the container state and its last
    exit code instead, so the reader sees the cause (a workload image that crashes at start on this
    node) rather than the daemon's conflict text. The container's own log line is NOT included: the
    text lands in the create failure the backend's GPU-fault check reads, and a renter image must
    not be able to print its way into a provider fault (review, taiberium 21 Sep).
    """


def is_docker_not_found_error(exc: BaseException) -> bool:
    """True when the exception, or any cause under it, is a Docker 404 (no such container/volume)."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, Exception) and _is_docker_not_found_error(current):
            return True
        current = current.__cause__  # explicit `raise ... from` links only
    return False


def is_transport_not_reopened(exc: BaseException) -> bool:
    """True when `exc` is a transport that could not be re-opened, or only plain Docker-call wrappers over one.

    The walk stops at anything else: a failure diagnosed above the transport (the container was OOM-killed, its
    image exited) is the cause even when its own cause is the dropped transport."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (RentalDockerTransportNotReopened, RentalDockerReconnectFailed)):
            return True
        if type(current) not in (RentalDockerOperationError, RentalDockerTransportError):
            return False
        current = current.__cause__  # e.g. pull() wraps it in RentalDockerOperationError
    return False


def is_docker_container_not_running_error(exc: BaseException) -> bool:
    """True when the exception, or any cause under it, is Docker's 409 refusing an exec on a stopped container."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, Exception) and _is_docker_container_not_running_error(current):
            return True
        current = current.__cause__
    return False


def require_rental_docker_ssh_host_key(executor_info: ExecutorSSHInfo) -> str:
    """Return the host key required by rental Docker SDK SSH connections."""
    # ExecutorSSHInfo keeps this optional for non-connectable placeholder/error
    # records; the rental Docker SDK path requires it to build known_hosts.
    host_key = executor_info.ssh_host_key.strip() if executor_info.ssh_host_key else ""
    if not host_key:
        raise RentalDockerConnectionError(
            "Executor is missing ssh_host_key; rental Docker operations require the executor SSH host public key"
        )
    if not reports_registered_host_key(executor_info):
        raise RentalDockerConnectionError("Executor ssh_host_key is not the host key registered for its hostname")
    return host_key


class ContainerImage(NamedTuple):
    """The image a container was created from: its ID and the name it was asked by (`repo:tag` or `repo@sha256:…`)."""

    image_id: str
    image_name: str


@dataclass(slots=True)
class PortBinding:
    container_port: int
    host_port: int
    protocol: str = "tcp"


@dataclass(slots=True)
class VolumeMount:
    source: str
    target: str
    read_only: bool = False
    # an existing folder of the volume, mounted instead of its root (Docker 26 and later)
    subpath: str | None = None


@dataclass(slots=True)
class DriverVolumeMount:
    """An anonymous volume Docker creates from ``driver`` at create and removes with the container (`rm -v`)."""
    target: str
    driver: str
    driver_opts: dict[str, str]


@dataclass(slots=True)
class VolumeFileMount:
    """One file of a named volume, read-only; dockerd resolves it inside the volume (Docker 26 or newer)."""
    source: str
    target: str
    subpath: str


@dataclass(slots=True)
class DeviceMount:
    path_on_host: str
    path_in_container: str | None = None
    permissions: str = "rwm"


@dataclass(slots=True)
class GpuDeviceRequest:
    count: int | None = None
    device_ids: tuple[str, ...] = ()
    capabilities: tuple[tuple[str, ...], ...] = (("gpu",),)


@dataclass(slots=True)
class GpuDockerConfig:
    device_requests: tuple[GpuDeviceRequest, ...] = ()
    device_mounts: tuple[DeviceMount, ...] = ()


@dataclass(slots=True)
class ContainerUlimit:
    name: str
    soft: int
    hard: int


@dataclass(slots=True)
class ContainerRunSpec:
    image: str
    name: str
    command: tuple[str, ...] = ()
    environment: dict[str, str] = field(default_factory=dict)
    ports: tuple[PortBinding, ...] = ()
    volumes: tuple[VolumeMount, ...] = ()
    driver_volumes: tuple[DriverVolumeMount, ...] = ()
    cached_model: list[VolumeFileMount] = field(default_factory=list)
    restart_policy: str | None = "unless-stopped"
    runtime: str | None = None
    cap_add: tuple[str, ...] = ()
    # JSON of a seccomp profile; None keeps the daemon's default. Not in the repr: it is 12 KB
    seccomp_profile: str | None = field(default=None, repr=False)
    sysctls: dict[str, str] = field(default_factory=dict)
    ulimits: tuple[ContainerUlimit, ...] = ()
    devices: tuple[DeviceMount, ...] = ()
    device_requests: tuple[GpuDeviceRequest, ...] = ()
    cpu_count: int | None = None
    memory_gb: int | None = None
    # --memory-swap; equal to memory_gb means the container gets no swap
    memory_swap_gb: int | None = None
    oom_score_adj: int | None = None
    storage_limit_gb: float | None = None  # fractional when a sysbox pod shares it with DinD
    # cgroup pids.max for the container. Caps total tasks (processes + threads) so a tenant fork
    # bomb cannot exhaust the host's global PID space and starve the executor/sshd of forks. None
    # keeps the daemon default (unlimited); the memory cgroup is no ceiling here because on a
    # whole-host rental mem_limit is host-sized.
    pids_limit: int | None = None
    shm_size: str | None = None
    # json-file log options (max-size, max-file); empty keeps the daemon's log driver
    log_opts: dict[str, str] = field(default_factory=dict)
    entrypoint: str | tuple[str, ...] | None = None
    # --init: docker-init as PID 1, reaping orphaned processes
    init: bool = False
    # None keeps the daemon's default bridge (the CVM quote broker talks over unix sockets only)
    network: str | None = None
    # the ID of the pod's own bridge its egress drop was applied to (DAH-6737): the container is bound to this ID, so
    # a same-name bridge made since (no drop on it) is never the one it runs on
    network_id: str | None = None
    # DAH-5117: LIUM_POD_ID_LABEL for a pod or filler, so the stale cleanup knows the container is Lium's
    labels: dict[str, str] = field(default_factory=dict)
    # runs in the Docker thread right before the create call (on the resume, once the container exists);
    # may raise ContainerCreateRefused
    before_create: Callable[[], None] | None = field(default=None, repr=False, compare=False)
    # runs in the Docker thread between the create and the start call with the names of every container
    # on the host; may raise ContainerCreateRefused, and the created container is then left unstarted
    before_start: Callable[[list[str]], None] | None = field(default=None, repr=False, compare=False)
    # runs in the Docker thread right before the start call, on every path (created or adopted); may raise
    # ContainerCreateRefused, and the container is then left unstarted
    before_start_call: Callable[[], None] | None = field(default=None, repr=False, compare=False)
    # a pod_layer_keep.KeptLayer: the create and the start call go through the layer helper on the node (DAH-8672)
    keep_layer: Any = field(default=None, repr=False, compare=False)
    # stamped on this spec's create as RENTAL_CREATE_TOKEN_LABEL: a transport retry adopts only the container it made
    create_token: str = field(default_factory=lambda: uuid.uuid4().hex, repr=False, compare=False)

    def __post_init__(self) -> None:
        # DAH-6302: Docker reads nano_cpus 0 as no limit, so a share that rounded down to 0 gets one core
        if self.cpu_count is not None:
            self.cpu_count = max(self.cpu_count, 1)


@dataclass(slots=True)
class ContainerExecSpec:
    container_name: str
    argv: tuple[str, ...]
    stdin: str | bytes | None = None
    environment: dict[str, str] = field(default_factory=dict)
    # True only when running the command a second time leaves the container as one run would (a
    # convergent script, an overwrite). An exec that appends is never retried on a dropped
    # transport: whether the first run happened cannot be known from this side.
    idempotent: bool = False


@dataclass(slots=True)
class ContainerExecResult:
    exit_status: int
    stdout: str = ""
    stderr: str = ""


@dataclass(slots=True)
class _ContainerExecReadiness:
    ready: bool
    terminal: bool
    detail: str
    # terminal because the container is gone for good (removing / exited / dead), with the State
    # read at that moment; a paused container is terminal without being gone
    gone: bool = False
    state: ContainerStateSnapshot | None = None


# `docker inspect` State.Status values after which the container will not run again by itself.
_CONTAINER_GONE_STATUSES = frozenset({"removing", "exited", "dead"})


# Exit codes a signal from the host leaves (128 + signal): what `docker kill` (SIGKILL), `docker stop`
# (SIGTERM, or the image's STOPSIGNAL — SIGINT/SIGQUIT/SIGHUP on some images) and the kernel's OOM
# killer produce. A CMD that itself exits with one of these cannot be told apart from a stop; the
# classification fails toward "killed by the host" so a renter is never blamed for a kill.
HOST_KILL_EXIT_CODES: dict[int, str] = {129: "SIGHUP", 130: "SIGINT", 131: "SIGQUIT", 137: "SIGKILL", 143: "SIGTERM"}


@dataclass(slots=True)
class ContainerStateSnapshot:
    """`docker inspect` State plus RestartCount, read once at a moment of interest."""

    status: str | None
    running: bool
    restarting: bool
    exit_code: int | None
    restart_count: int
    error: str | None
    oom_killed: bool

    @property
    def killed_by_host(self) -> bool:
        """The kernel OOM killer or a host signal (HOST_KILL_EXIT_CODES: `docker kill` 137, `docker
        stop` 143 …) ended it, not the image's own command."""
        return self.oom_killed or self.exit_code in HOST_KILL_EXIT_CODES

    @property
    def kill_signal(self) -> str | None:
        """The signal name the exit code implies (`SIGKILL`, `SIGTERM` …), or None."""
        return HOST_KILL_EXIT_CODES.get(self.exit_code) if self.exit_code is not None else None

    @property
    def exited_since_start(self) -> bool:
        """The container's main process has ended at least once since `docker run`.

        Not running now (exited/dead/removing), mid-restart, or running again after Docker's
        restart policy brought it back (RestartCount > 0). A `created` container never started,
        so it is not an exit.
        """
        if self.restarting or self.restart_count > 0:
            return True
        return not self.running and (self.status or "").lower() != "created"

    def describe(self) -> str:
        return (
            f"status={self.status!r} running={self.running!r} restarting={self.restarting!r} "
            f"exit_code={self.exit_code!r} restart_count={self.restart_count!r} error={self.error!r}"
        )


class RentalDockerSdkClient:
    def __init__(
        self,
        api_client,
        *,
        pull_timeout_seconds: int | float | None = DEFAULT_DOCKER_PULL_TIMEOUT_SECONDS,
        pull_stall_window_seconds: float = PULL_STALL_WINDOW_SECONDS,
    ):
        self._api_client = api_client
        self._pull_timeout_seconds = pull_timeout_seconds
        self._pull_stall_window_seconds = pull_stall_window_seconds
        # DAH-6025: layer id -> [bytes downloaded, done, bytes extracted], filled by the running pull
        self.pull_progress: dict[str, list] = {}

    async def login(self, *, username: str, password: str, image: str) -> None:
        # docker-py stores the credential under docker.io unless the registry
        # is passed explicitly, so resolve it from the image the pull will use.
        from docker import auth, utils

        repository, _ = utils.parse_repository_tag(image)
        registry, _ = auth.resolve_repository_name(repository)
        registry = None if registry == auth.INDEX_NAME else registry
        await self._call_api(
            operation_label="login" if registry is None else f"login for {registry}",
            api_method=self._api_client.login,
            username=username,
            password=password,
            registry=registry,
            reauth=True,
        )

    async def pull(self, *, image: str) -> None:
        timeout_seconds = self._normalized_pull_timeout_seconds()
        try:
            # a pull is idempotent (dockerd keeps finished layers), so a dropped SSH channel
            # mid-stream gets the same one re-open + retry as other calls, inside the one deadline
            pull_call = self._unless_pull_stalls(
                self._retry_once_on_transport_drop(
                    operation="pull", attempt=lambda: _in_docker_thread(self._pull_sync, image)
                )
            )
            if timeout_seconds is not None:
                await asyncio.wait_for(
                    pull_call,
                    timeout=timeout_seconds,
                )
            else:
                await pull_call
        except asyncio.TimeoutError as exc:
            with suppress(Exception):
                await self.aclose()
            raise RentalDockerOperationError(
                f"Docker SDK pull timed out after {timeout_seconds} seconds"
            ) from exc
        except RentalDockerPullStalled:
            # closing the client ends the pull's SSH stream, as at the deadline
            with suppress(Exception):
                await self.aclose()
            raise
        except Exception as exc:
            raise RentalDockerOperationError(
                _wrap_error_message("Docker SDK pull failed", exc)
            ) from exc

    async def _unless_pull_stalls(self, pull_call: Awaitable[None]) -> None:
        """Run the pull, judging its progress once per stall window; raise RentalDockerPullStalled when a whole
        window moved under PULL_STALL_MIN_BYTES and advanced no step (see _track_pull_progress)."""
        pull_task = asyncio.ensure_future(pull_call)
        try:
            # progress exists only once the registry answered and _pull_sync made a fresh map; until then the
            # attempt is judged by the 1 h deadline alone, so a late-starting docker thread is never a stall
            before = self.pull_progress
            seen, (moved, steps) = before, _pull_moved(before)
            while True:
                finished, _ = await asyncio.wait({pull_task}, timeout=self._pull_stall_window_seconds)
                if finished:
                    return pull_task.result()
                now = _pull_moved(self.pull_progress)
                # a transport retry starts a fresh progress map: judge the new attempt from its own start
                if (
                    self.pull_progress is seen
                    and seen is not before
                    and now[0] - moved < PULL_STALL_MIN_BYTES
                    and now[1] <= steps
                ):
                    raise RentalDockerPullStalled(
                        f"Docker image pull stalled: under {PULL_STALL_MIN_BYTES // (1024 * 1024)} MB moved in "
                        f"{int(self._pull_stall_window_seconds)} s "
                        f"({pull_progress_text(self.pull_progress) or 'no layer listed'})"
                    )
                seen, (moved, steps) = self.pull_progress, now
        finally:
            if not pull_task.done():
                pull_task.cancel()

    async def image_exists(self, *, image: str) -> bool:
        return await self._retry_once_on_transport_drop(
            operation="inspect image",
            attempt=lambda: self._image_exists_once(image=image),
        )

    async def _image_exists_once(self, *, image: str) -> bool:
        try:
            await _in_docker_thread(self._api_client.inspect_image, image)
        except Exception as exc:
            if _is_docker_not_found_error(exc):
                return False
            raise RentalDockerOperationError(
                _wrap_error_message("Docker SDK inspect image failed", exc)
            ) from exc
        return True

    async def local_image_repo_digests(self, *, image: str) -> tuple[str, ...] | None:
        """The local image's RepoDigests (`repo@sha256:…`); None when the image is not on the host, or is only
        a record with no image config (a half-finished pull), so the create pulls it instead of using it."""
        try:
            local_image = await _in_docker_thread(self._api_client.inspect_image, image)
        except Exception as exc:
            if _is_docker_not_found_error(exc):
                return None
            raise RentalDockerOperationError(
                _wrap_error_message("Docker SDK inspect image failed", exc)
            ) from exc
        if local_image.get("Config") is None:
            return None
        return tuple(local_image.get("RepoDigests") or ())

    async def image_default_command(self, *, image: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The local image's (Entrypoint, Cmd) as `docker run` would use them with no override."""
        try:
            image_attrs = await _in_docker_thread(self._api_client.inspect_image, image)
            config = image_attrs.get("Config") or {}
        except Exception as exc:
            raise RentalDockerOperationError(
                _wrap_error_message("Docker SDK inspect image failed", exc)
            ) from exc
        return tuple(config.get("Entrypoint") or ()), tuple(config.get("Cmd") or ())

    async def image_runs_shell(self, *, image: str, runtime: str | None = None) -> bool:
        """Whether the local image runs `sh` from its own PATH, as the start-command wrapper needs, and sets no variable
        `sh` would drop; False when unknown.

        Asked of a throwaway container, so the lookup is the runtime's own (a shell outside /bin, a symlink)."""
        started = time.monotonic()
        answer = False
        try:
            answer = await asyncio.wait_for(
                _in_docker_thread(self._image_runs_shell_sync, image, runtime), timeout=IMAGE_SHELL_PROBE_SECONDS + 5
            )
            return answer
        except Exception as exc:
            if _is_docker_not_found_error(exc):
                reason = "probe not found"
            elif isinstance(exc, TimeoutError) or "Timeout" in type(exc).__name__:
                reason = "timeout"
            else:
                reason = f"error {type(exc).__name__}"  # the type only: a message can carry the host
            _warn_shell_probe_no(image, reason)
            return False
        finally:
            # what a wrapped customer create waited here: a container start only for an image not yet known
            logger.info(
                _m(
                    "Shell probe took",
                    extra=get_extra_info(
                        {
                            "image": image,
                            "runtime": runtime,
                            "answer": answer,
                            "seconds": round(time.monotonic() - started, 3),
                        }
                    ),
                )
            )

    def _image_runs_shell_sync(self, image: str, runtime: str | None) -> bool:
        image_info = self._api_client.inspect_image(image)
        config = image_info.get("Config") or {}
        if not sh_holds_env_names(entry.partition("=")[0] for entry in config.get("Env") or ()):
            _warn_shell_probe_no(image, "environment name sh cannot hold")
            return False
        image_digest = image_info.get("Id")
        known = _IMAGE_RUNS_SHELL.get(image_digest)
        if known is False:
            _warn_shell_probe_no(image, "remembered: no sh")
            return False
        # docker-init is the host's, not the image's: without it ("N/A") the wrapped pod would fail, so this host is asked
        if known and (self._api_client.info().get("InitCommit") or {}).get("ID") not in (None, "N/A"):
            return True
        with suppress(Exception):  # a failed sweep must not decide this probe
            self._remove_leftover_shell_probes_sync()
        created = self._api_client.create_container(
            image=image,
            entrypoint=["sh", "-c", ":"],
            environment={"NVIDIA_VISIBLE_DEVICES": "void"},  # no GPUs, even under a default nvidia runtime
            network_disabled=True,
            labels={IMAGE_SHELL_PROBE_LABEL: "1"},
            # init as the wrapped pod starts (a host whose docker-init is missing answers no, as the pod would fail).
            # No auto-remove: docker-init exits 127 at once without sh, and a removed probe's code cannot be read.
            # Bounded and on the pod's own runtime: it runs the renter's own sh, so an image must not OOM or fork-bomb
            # the pods beside it, and gets the isolation its pod gets
            host_config=self._api_client.create_host_config(
                network_mode="none", init=True, mem_limit="256m", pids_limit=64, runtime=runtime
            ),
        )
        try:
            self._api_client.start(created["Id"])
            # any failure to read the code (a vanished probe included) raises, and the caller reads it as no
            status = self._api_client.wait(created["Id"], timeout=IMAGE_SHELL_PROBE_SECONDS)["StatusCode"]
            if status != 0:
                _warn_shell_probe_no(image, f"exit code {status}")
            if image_digest and status in (0, 127):  # any other end can be the host's: asked again
                _IMAGE_RUNS_SHELL[image_digest] = status == 0
                if image.startswith(f"{FLATTENED_IMAGE_REPO}:"):
                    # the copy's tag is its source's digest: the source's next create needs no probe that cannot start
                    _IMAGE_RUNS_SHELL[f"sha256:{image.partition(':')[2]}"] = status == 0
            return status == 0
        finally:
            try:
                self._api_client.remove_container(created["Id"], force=True, v=True)  # anonymous volumes too
            except Exception as exc:
                if not _is_docker_not_found_error(exc):
                    raise

    def _remove_leftover_shell_probes_sync(self) -> None:
        """Removes probes a validator that died mid-probe left behind, running or exited; the next probe on the host
        runs this, and only probes older than the probe deadline go, so a concurrent create's probe is kept."""
        cutoff = time.time() - IMAGE_SHELL_PROBE_SECONDS - 10
        for container in self._api_client.containers(all=True, filters={"label": IMAGE_SHELL_PROBE_LABEL}):
            # a pod inherits its image's labels: one with a create token is a rental's container, never a probe
            if RENTAL_CREATE_TOKEN_LABEL in (container.get("Labels") or {}):
                continue
            if container.get("Created", cutoff) < cutoff:
                with suppress(Exception):
                    self._api_client.remove_container(container["Id"], force=True, v=True)

    async def registry_digest(self, *, image: str, auth_config: dict[str, str] | None = None) -> str:
        """The digest the registry gives this rent for the image; raises when the registry does not answer it.

        Asked with the rent's credentials, then anonymously (a public image whose attached credential expired), inside
        one deadline. Never with credentials this client holds from elsewhere: docker-py reads `auth_config=None` as
        "use the client's own config", so the anonymous ask sends an explicit `{}`. A dropped SSH session is no
        registry answer: it gets the one re-open and retry every call gets, never the anonymous ask, and a second
        drop reaches the caller as a transport failure.
        """

        credentialed: list[Exception] = []

        async def digest(auth: dict[str, str]) -> str:
            distribution = await _in_docker_thread(self._api_client.inspect_distribution, image, auth_config=auth)
            return distribution["Descriptor"]["digest"]

        async def ask() -> str:
            credentialed.clear()
            if auth_config:
                try:
                    return await digest(auth_config)
                except Exception as exc:
                    if is_rental_docker_transport_error(exc):
                        raise
                    credentialed.append(exc)
            try:
                return await digest({})
            except Exception as anonymous:
                # a connection lost on the anonymous ask is the host's fault whatever the credentialed ask got
                if not credentialed or is_rental_docker_transport_error(anonymous):
                    raise
            # both failed: the registry's answer to this rent's credentials names the cause, never the anonymous one
            raise credentialed[0]

        async def attempt() -> str:
            try:
                return await asyncio.wait_for(ask(), timeout=_REGISTRY_DIGEST_TIMEOUT_SECONDS)
            except asyncio.TimeoutError:
                # the fallback ran out of time: what the registry said to this rent's credentials still names the cause
                if credentialed:
                    raise credentialed[0] from None
                raise

        try:
            # the deadline bounds each attempt, never the re-open between them: a cut re-open would read as the registry's
            return await self._retry_once_on_transport_drop(operation="registry digest", attempt=attempt)
        except Exception as exc:
            raise RentalDockerOperationError(
                _wrap_error_message("Docker SDK registry digest check failed", exc)
            ) from exc

    async def run_container(self, spec: ContainerRunSpec) -> str | None:
        """Creates and starts the container; returns its ID (None if Docker gave none).

        The ContainerCreateRefused of ``spec.before_create`` or ``spec.before_start`` reaches the caller
        unwrapped.
        """
        # The retry adopts a container of this name and image if the first attempt's
        # `containers/create` reached the daemon before the channel dropped: `create` is the one
        # call here that must not run twice, `start` on a running container is a no-op.
        return await self._retry_once_on_transport_drop(
            operation="run container",
            attempt=lambda: self._run_container_once(spec, adopt_existing=False),
            resume=lambda: self._resume_run_container(spec),
        )

    async def _resume_run_container(self, spec: ContainerRunSpec) -> str | None:
        """The retry after the first `containers/create` lost its answer: adopt that create's container.

        dockerd may still be running that create (a create that copies the image's files into a new
        volume takes minutes): it holds the name (409) while inspect answers 404 until the container is
        registered. As long as dockerd keeps the name held, the first create's outcome is still coming,
        so the retry waits for it: adopted once registered, or created here once dockerd released the
        name because that create failed. A delete of the pod does not end the wait: leaving would let
        that container register with nobody to remove it. Either way the caller's delete checkpoint
        after the run removes the container a delete overtook. The wait ends at
        _INFLIGHT_CREATE_DEADLINE_SECONDS: a name dockerd never frees fails the create
        (InflightCreateNameStillHeld) rather than retrying it forever.
        """
        deadline = time.monotonic() + _INFLIGHT_CREATE_DEADLINE_SECONDS
        while True:
            try:
                return await self._run_container_once(spec, adopt_existing=True)
            except RentalDockerOperationError as exc:
                if f'"/{spec.name}" is already in use' not in str(exc):
                    raise
                if time.monotonic() >= deadline:
                    # no 409 text: the caller's own-leftover removal is for a container that exists, not a held name
                    raise InflightCreateNameStillHeld(
                        f"Docker still held the container name {spec.name} "
                        f"{_INFLIGHT_CREATE_DEADLINE_SECONDS} s after the first create lost its answer"
                    ) from exc
            await asyncio.sleep(_INFLIGHT_CREATE_POLL_SECONDS)

    async def _run_container_once(self, spec: ContainerRunSpec, *, adopt_existing: bool) -> str | None:
        try:
            in_thread = _in_docker_thread if spec.keep_layer is None else _in_own_thread
            return await in_thread(self._run_container_sync, spec, adopt_existing=adopt_existing)
        except (RentalDockerOperationError, ContainerCreateRefused):
            raise
        except Exception as exc:
            raise RentalDockerOperationError(
                _wrap_error_message("Docker SDK run container failed", exc)
            ) from exc

    async def exec_in_container(self, spec: ContainerExecSpec) -> ContainerExecResult:
        if not spec.idempotent:
            return await self._exec_in_container_once(spec)
        return await self._retry_once_on_transport_drop(
            operation="exec",
            attempt=lambda: self._exec_in_container_once(spec),
        )

    async def _exec_in_container_once(self, spec: ContainerExecSpec) -> ContainerExecResult:
        last_restart_error: Exception | None = None
        for attempt in range(len(_DOCKER_EXEC_TRANSIENT_RETRY_DELAYS_SECONDS) + 1):
            retry_result: ContainerExecResult | None = None
            # A container can pass start/running checks while still moving through
            # transient restart/runtime states where exec is rejected or runc cannot
            # enter its namespaces/cgroups. Inspect first, then keep a narrow retry
            # for the remaining inspect-vs-exec race.
            await self._wait_for_container_exec_ready(spec.container_name)
            try:
                result = await _in_docker_thread(self._exec_in_container_sync, spec)
            except Exception as exc:
                if not _is_docker_container_restarting_error(exc):
                    message = _wrap_error_message("Docker SDK exec failed", exc)
                    if _is_docker_container_not_running_error(exc) or _is_docker_not_found_error(exc):
                        # The container left (409 "is not running") or was removed (404) between
                        # the readiness inspect and the exec: read its State now, while `inspect`
                        # may still answer.
                        await self._raise_if_container_gone(spec.container_name, message)
                    raise RentalDockerOperationError(message) from exc
                last_restart_error = exc
                retry_reason = "container_restarting"
                retry_error = str(exc)
            else:
                if not _is_transient_oci_exec_result(result):
                    return result
                retry_result = result
                retry_reason = "oci_runtime_exec_transient"
                retry_error = _format_exec_result_failure(result)

            delay_seconds = _retry_delay_for_exec_attempt(attempt)
            if delay_seconds is None:
                # Nonzero exec results keep the existing caller behavior after
                # retry budget is exhausted. Exception-based failures have no
                # result, so preserve the original Docker daemon detail below.
                if retry_result is not None:
                    return retry_result
                break

            _log_transient_exec_retry(
                spec=spec,
                retry_reason=retry_reason,
                retry_error=retry_error,
                attempt=attempt + 1,
                delay_seconds=delay_seconds,
            )
            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)

        assert last_restart_error is not None
        # DAH-3593: the 409 text hides the cause, so the container's state leads. Docker's own text
        # stays in the message: the backend recognises a renter image that exits at start by its
        # `is restarting` (IMAGE_EXITED_MARKERS) and must not blame the provider for it.
        detail = await _in_docker_thread(
            self._describe_restarting_container_sync, spec.container_name
        )
        raise RentalDockerContainerRestartingError(
            f"container restarting, {detail}; "
            f"{_wrap_error_message('Docker SDK exec failed', last_restart_error)}"
        ) from last_restart_error

    def _describe_restarting_container_sync(self, container_name: str) -> str:
        """`exit_code=N` for a container Docker keeps restarting; best effort. Only the daemon's
        exit code, never the container's log output: the message reaches the backend's failure
        detail, which the GPU-fault check reads."""
        try:
            state = self._api_client.inspect_container(container_name).get("State") or {}
            exit_code = state.get("ExitCode")
        except Exception:
            exit_code = None
        return f"exit_code={exit_code}"

    async def ensure_network(self, name: str, host_networks: list[str] | None = None) -> str:
        """The rental network `name` exists with ICC off (and the template with it), as before a create or start; its ID.

        `host_networks` (the host's IPv4 routes) allows a /28 of its own when Docker's pools are used up."""
        return await _in_docker_thread(self._ensure_rental_network_sync, name, host_networks)

    async def start(
        self,
        *,
        container_name: str,
        network: str | None = None,
        network_id: str | None = None,
        timeout: int | None = None,
    ) -> None:
        # starting a running container answers 304, so a second start after a drop is safe; ``timeout`` is for both
        if network:
            await _in_docker_thread(
                self._move_stopped_container_to_network_sync, container_name, network, network_id
            )
        if timeout is None:
            attempt = partial(self._call_api, container_name, operation_label="start", api_method=self._api_client.start)
        else:
            attempt = partial(self._start_within, container_name, timeout, time.monotonic() + timeout)
        try:
            await self._retry_once_on_transport_drop(operation="start", attempt=attempt)
        except RentalDockerOperationError:
            if network and network != RENTAL_NETWORK_NAME:
                # the bridge removed between the move and the start: the same refusal, the host's
                await _in_docker_thread(self._guarded_pod_network_sync, network, network_id)
            raise

    async def _start_within(self, container_name: str, timeout: int, ends_at: float) -> None:
        def start() -> None:
            with self._request_timeout(max(1, round(ends_at - time.monotonic()))):
                self._api_client.start(container_name)

        try:
            return await self._call_api(operation_label="start", api_method=start, in_thread=_in_own_thread)
        except RentalDockerOperationError as exc:
            if not any(isinstance(item, requests.exceptions.ReadTimeout) for item in _iter_exception_chain(exc)):
                raise
        # outside the handler: with the read timeout in its chain it would count as a drop and be retried
        raise RentalDockerStartTimedOut(f"Docker did not answer the start within {timeout} s")

    async def stop(self, *, container_name: str, stop_grace_seconds: int | None = None) -> None:
        # stop_grace_seconds is the SIGTERM grace window: dockerd waits this many seconds for
        # the container to exit before escalating to SIGKILL (docker stop -t semantics). Named
        # distinctly because `timeout` on this class means the HTTP client timeout (create_volume).
        await self._call_api(
            container_name,
            operation_label="stop",
            api_method=self._api_client.stop,
            timeout=stop_grace_seconds,
        )

    async def kill(self, *, container_name: str) -> None:
        await self._call_api(container_name, operation_label="kill", api_method=self._api_client.kill)

    async def remove_container(
        self,
        *,
        container_name: str,
        force: bool = True,
        remove_volumes: bool = True,
    ) -> None:
        await self._call_api(
            container_name,
            operation_label="remove container",
            api_method=self._api_client.remove_container,
            force=force,
            v=remove_volumes,
        )

    async def inspect_container_state(self, *, container_name: str) -> ContainerStateSnapshot:
        return await self._retry_once_on_transport_drop(
            operation="inspect container",
            attempt=lambda: self._inspect_container_state_once(container_name=container_name),
        )

    async def _inspect_container_state_once(self, *, container_name: str) -> ContainerStateSnapshot:
        try:
            return await _in_docker_thread(self._inspect_container_state_sync, container_name)
        except RentalDockerOperationError:
            raise
        except Exception as exc:
            raise RentalDockerOperationError(
                _wrap_error_message("Docker SDK inspect container failed", exc)
            ) from exc

    async def container_identity(self, *, container_name: str) -> str | None:
        """"<Id>@<StartedAt>": a re-create changes the id, a re-start the start time. None once the container is gone."""
        try:
            info = await _in_docker_thread(self._api_client.inspect_container, container_name)
        except Exception as exc:
            if _is_docker_not_found_error(exc):
                return None
            raise RentalDockerOperationError(_wrap_error_message("Docker SDK inspect container failed", exc)) from exc
        container_id = info.get("Id") if isinstance(info, dict) else None
        started_at = (info.get("State") or {}).get("StartedAt") if isinstance(info, dict) else None
        if not container_id or not started_at:
            raise RentalDockerOperationError("Docker inspect did not include the container's Id and StartedAt")
        return f"{container_id}@{started_at}"

    async def container_log_tail(self, *, container_name: str, lines: int) -> str:
        """The container's last `lines` of stdout+stderr, decoded with replacement characters."""
        try:
            raw = await _in_docker_thread(
                self._api_client.logs, container_name, stdout=True, stderr=True, tail=lines
            )
        except Exception as exc:
            raise RentalDockerOperationError(
                _wrap_error_message("Docker SDK container logs failed", exc)
            ) from exc
        return raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw or "")

    async def container_image_id(self, *, container: str) -> str:
        """The image ID (`sha256:…`) the container was created from; a later tag move does not change it."""
        return (await self.container_image(container=container)).image_id

    async def container_image(self, *, container: str) -> ContainerImage:
        try:
            info = await _in_docker_thread(self._api_client.inspect_container, container)
        except Exception as exc:
            raise RentalDockerOperationError(
                _wrap_error_message("Docker SDK inspect container failed", exc)
            ) from exc
        return ContainerImage(
            image_id=str(info.get("Image") or ""), image_name=str((info.get("Config") or {}).get("Image") or "")
        )

    async def container_status(self, *, container_name: str) -> str | None:
        """Return the container's ``State.Status`` (``running``, ``exited``, ``removing``, …), or
        None when dockerd no longer knows the name (404)."""
        try:
            inspect_result = await _in_docker_thread(
                self._api_client.inspect_container, container_name
            )
        except Exception as exc:
            if _is_docker_not_found_error(exc):
                return None
            raise RentalDockerOperationError(
                _wrap_error_message("Docker SDK inspect container failed", exc)
            ) from exc
        state = inspect_result.get("State") if isinstance(inspect_result, dict) else None
        status = state.get("Status") if isinstance(state, dict) else None
        return str(status).lower() if status else ""

    async def mount_source_for_destination(
        self,
        *,
        container_name: str,
        destination: str,
    ) -> str | None:
        return await self._retry_once_on_transport_drop(
            operation="inspect container",
            attempt=lambda: self._mount_source_for_destination_once(
                container_name=container_name,
                destination=destination,
            ),
        )

    async def _mount_source_for_destination_once(
        self,
        *,
        container_name: str,
        destination: str,
    ) -> str | None:
        try:
            return await _in_docker_thread(
                self._mount_source_for_destination_sync,
                container_name,
                destination,
            )
        except Exception as exc:
            raise RentalDockerOperationError(
                _wrap_error_message("Docker SDK inspect container failed", exc)
            ) from exc

    async def create_volume(
        self,
        *,
        volume_name: str,
        driver: str | None = None,
        driver_opts: dict[str, str] | None = None,
        timeout: int | None = None,
        labels: dict[str, str] | None = None,
    ) -> None:
        # The retry adopts a volume of this name and driver if the first `volumes/create` reached
        # the daemon before the channel dropped; a same-name volume on another driver is refused.
        await self._retry_once_on_transport_drop(
            operation="create volume",
            attempt=lambda: self._create_volume_once(
                volume_name=volume_name,
                driver=driver,
                driver_opts=driver_opts,
                timeout=timeout,
                labels=labels,
                adopt_existing=False,
            ),
            resume=lambda: self._create_volume_once(
                volume_name=volume_name,
                driver=driver,
                driver_opts=driver_opts,
                timeout=timeout,
                labels=labels,
                adopt_existing=True,
            ),
        )

    async def _create_volume_once(
        self,
        *,
        volume_name: str,
        driver: str | None,
        driver_opts: dict[str, str] | None,
        timeout: int | None,
        labels: dict[str, str] | None,
        adopt_existing: bool,
    ) -> None:
        try:
            await _in_docker_thread(
                self._create_volume_sync,
                volume_name=volume_name,
                driver=driver,
                driver_opts=driver_opts,
                timeout=timeout,
                labels=labels,
                adopt_existing=adopt_existing,
            )
        except RentalDockerOperationError:
            raise
        except Exception as exc:
            raise RentalDockerOperationError(
                _wrap_error_message("Docker SDK create volume failed", exc)
            ) from exc

    async def _retry_once_on_transport_drop(
        self,
        *,
        operation: str,
        attempt: Callable[[], Awaitable[_T]],
        resume: Callable[[], Awaitable[_T]] | None = None,
    ) -> _T:
        """Run `attempt`; on a dropped SSH transport re-open it and run `resume` (or `attempt`) once.

        Budget per call: the first attempt with its own timeout, one re-open bounded by
        `_DOCKER_SSH_REOPEN_TIMEOUT_SECONDS`, one more attempt with the same timeout — never a
        third. Any other failure propagates unchanged;
        `rental_docker_error_class` still names it for the failure event.
        """
        started = time.monotonic()
        try:
            return await attempt()
        except Exception as exc:
            if not is_rental_docker_transport_error(exc):
                raise
            first_error = exc

        first_error_text = str(first_error)
        reopened = await self._reopen_transport(operation=operation, first_error=first_error)
        logger.warning(
            _m(
                "Docker SDK call retried once after the SSH transport dropped",
                extra=get_extra_info(
                    {
                        "docker_operation": operation,
                        "error_class": TRANSPORT_ERROR_CLASS,
                        "first_error": first_error_text,
                        "first_attempt_ms": int((time.monotonic() - started) * 1000),
                        "transport_reopened": reopened,
                    }
                ),
            )
        )
        try:
            return await (resume or attempt)()
        except Exception as retry_exc:
            if not is_rental_docker_transport_error(retry_exc):
                # the daemon answered this time: its answer is the cause, not the transport
                raise
            raise RentalDockerTransportError(
                f"Docker SDK {operation} failed on a dropped SSH transport and once more after "
                f"re-opening it: {first_error_text}; retry: {retry_exc}"
            ) from retry_exc

    async def _reopen_transport(self, *, operation: str, first_error: Exception) -> bool:
        """Open a new SSH session under the API client in place of the old one.

        Returns False when the client has no rental adapter to re-open (a test double, a non-SSH
        client) — the retry then runs on whatever connection docker-py hands out — or when the
        adapter kept its open session because the new login was refused.
        """
        adapter = getattr(self._api_client, "_custom_adapter", None)
        reopen = getattr(adapter, "reopen_transport", None)
        if not callable(reopen):
            return False
        try:
            return await _in_docker_thread(reopen) is not False
        except Exception as exc:
            raise RentalDockerTransportNotReopened(
                f"Docker SDK {operation} failed on a dropped SSH transport and the transport could "
                f"not be re-opened: {first_error}; re-open: {_error_text(exc)}"
            ) from (
                # the host-fault classifier follows the strict drop: the first error when it is one (a silent host's
                # re-open only times out), else the re-open's own error (a read timeout, then a reset while re-opening)
                first_error if is_rental_docker_transport_drop(first_error) else exc
            )

    async def remove_volume(self, *, volume_name: str, force: bool = False) -> None:
        await self._call_api(
            volume_name,
            operation_label="remove volume",
            api_method=self._api_client.remove_volume,
            force=force,
        )

    async def remove_image_if_untagged(self, *, image_id: str) -> bool:
        """Remove the image by ID when no tag names it any more; dockerd refuses while a container uses it."""
        try:
            image = await _in_docker_thread(self._api_client.inspect_image, image_id)
        except Exception as exc:
            raise RentalDockerOperationError(_wrap_error_message("Docker SDK inspect image failed", exc)) from exc
        # Docker's containerd image store lists an image pulled by digest here too, as name@sha256:…
        if any("@" not in name for name in image.get("RepoTags") or []):
            return False
        await self._call_api(image_id, operation_label="remove image", api_method=self._api_client.remove_image)
        return True

    async def aclose(self) -> None:
        close = getattr(self._api_client, "close", None)
        if close is not None:
            await _in_docker_thread(close)

    async def _call_api(
        self, *args, operation_label: str, api_method, in_thread=_in_docker_thread, **kwargs
    ) -> None:
        try:
            await in_thread(api_method, *args, **kwargs)
        except Exception as exc:
            raise RentalDockerOperationError(
                _wrap_error_message(f"Docker SDK {operation_label} failed", exc)
            ) from exc

    async def _wait_for_container_exec_ready(
        self,
        container_name: str,
        *,
        timeout_seconds: int | float | None = None,
    ) -> None:
        if timeout_seconds is None:
            timeout_seconds = _DOCKER_EXEC_READY_TIMEOUT_SECONDS

        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_seconds
        while True:
            readiness = await _in_docker_thread(
                self._inspect_container_exec_readiness,
                container_name,
            )
            if readiness.ready:
                return
            if readiness.terminal:
                message = f"Docker container is not ready for exec: {readiness.detail}"
                if readiness.gone:
                    raise ContainerGoneBeforeExec(
                        message, container_name=container_name, state=readiness.state
                    )
                raise RentalDockerOperationError(message)

            remaining_seconds = deadline - loop.time()
            if remaining_seconds <= 0:
                raise RentalDockerOperationError(
                    "Docker container did not become ready for exec "
                    f"after {timeout_seconds} seconds: {readiness.detail}"
                )

            await asyncio.sleep(
                min(_DOCKER_EXEC_READY_POLL_INTERVAL_SECONDS, remaining_seconds)
            )

    async def _raise_if_container_gone(self, container_name: str, message: str) -> None:
        """After an exec was refused with "is not running": raise ContainerGoneBeforeExec carrying
        the State read now if the container has left for good; return when it is merely paused,
        restarting, or the inspect itself failed (the caller raises its own error then)."""
        try:
            readiness = await _in_docker_thread(self._inspect_container_exec_readiness, container_name)
        except ContainerGoneBeforeExec as gone:
            raise ContainerGoneBeforeExec(
                f"{message}; {gone}",
                container_name=container_name,
                state=None,
                kill_detail=f"Docker refused the exec; {gone}",
            ) from gone
        except Exception:  # noqa: BLE001 — the exec error is the one to report
            return
        if readiness.gone:
            state_after = f"container state after the refused exec: {readiness.detail}"
            raise ContainerGoneBeforeExec(
                f"{message}; {state_after}",
                container_name=container_name,
                state=readiness.state,
                kill_detail=f"Docker refused the exec; {state_after}",
            )

    def _inspect_container_exec_readiness(
        self,
        container_name: str,
    ) -> _ContainerExecReadiness:
        inspect_container = getattr(self._api_client, "inspect_container", None)
        if inspect_container is None:
            raise RentalDockerOperationError(
                "Docker SDK inspect container is unavailable"
            )

        try:
            inspect_result = inspect_container(container_name)
        except Exception as exc:
            message = _wrap_error_message("Docker SDK inspect container failed", exc)
            if _is_docker_not_found_error(exc):
                # Already removed: nothing left to read, and no exec to attempt.
                raise ContainerGoneBeforeExec(message, container_name=container_name, state=None) from exc
            raise RentalDockerOperationError(message) from exc

        state = inspect_result.get("State") if isinstance(inspect_result, dict) else None
        if not isinstance(state, dict):
            return _ContainerExecReadiness(
                ready=False,
                terminal=False,
                detail="Docker inspect did not include container State",
            )

        running = bool(state.get("Running"))
        restarting = bool(state.get("Restarting"))
        paused = bool(state.get("Paused"))
        dead = bool(state.get("Dead"))
        status = str(state.get("Status") or "").lower()
        gone = dead or status in _CONTAINER_GONE_STATUSES
        ready = running and not restarting and not paused and not gone
        terminal = gone or paused or (not running and not restarting and status != "created")
        return _ContainerExecReadiness(
            ready=ready,
            terminal=terminal,
            detail=_format_container_state_detail(state),
            gone=gone,
            state=_state_snapshot(inspect_result, state) if gone else None,
        )

    def _inspect_container_state_sync(self, container_name: str) -> ContainerStateSnapshot:
        info = self._api_client.inspect_container(container_name)
        state = info.get("State") if isinstance(info, dict) else None
        if not isinstance(state, dict):
            raise RentalDockerOperationError("Docker inspect did not include container State")
        return _state_snapshot(info, state)

    def _mount_source_for_destination_sync(
        self, container_name: str, destination: str
    ) -> str | None:
        info = self._api_client.inspect_container(container_name)
        for mount in info.get("Mounts", []) or ():
            if mount.get("Destination") == destination:
                return mount.get("Name") or mount.get("Source") or None
        return None

    def _run_container_sync(self, spec: ContainerRunSpec, *, adopt_existing: bool = False) -> str | None:
        if spec.network == RENTAL_NETWORK_NAME:
            self._ensure_rental_network_sync(spec.network)
        elif spec.network:
            # a pod's own bridge is created only before its egress drop is applied (ensure_network): one gone since
            # fails this attempt, never comes back here as a bridge the drop was not confirmed on (DAH-6737)
            _require_icc_off(spec.network, self._guarded_pod_network_sync(spec.network, spec.network_id))
        created = None
        adopted_id = self._adopt_container_by_name_sync(spec) if adopt_existing else None
        if adopted_id is None:
            host_config = self._api_client.create_host_config(
                **_build_host_config_kwargs(spec)
            )
            # On the resume dockerd may still hold the name for the first create's container, so the check
            # runs below, once a container exists for the caller's removal by name to find.
            if spec.before_create is not None and not adopt_existing:
                spec.before_create()
            config = dict(
                image=spec.image,
                command=list(spec.command) or None,
                detach=True,
                ports=_container_ports(spec.ports) or None,
                environment=spec.environment or None,
                volumes=_container_volumes(spec.volumes) or None,
                entrypoint=spec.entrypoint or None,
                host_config=host_config,
                labels={
                    **spec.labels,
                    **({RENTAL_CPU_COUNT_LABEL: str(spec.cpu_count)} if spec.cpu_count else {}),
                    # with the create token: an image LABEL of this key cannot hold it, so the check tells ours apart
                    **({RENTAL_MEMORY_GB_LABEL: f"{spec.memory_gb}:{spec.create_token}"} if spec.memory_gb else {}),
                    RENTAL_CREATE_TOKEN_LABEL: spec.create_token,
                },
            )
            try:
                if spec.keep_layer is not None:
                    created = spec.keep_layer.create(
                        self._api_client.api_version, self._api_client.create_container_config(**config)
                    )
                else:
                    created = self._api_client.create_container(name=spec.name, **config)
            except Exception:
                if spec.network and spec.network != RENTAL_NETWORK_NAME:
                    # the bridge removed between the check above and the create: the same refusal, the host's
                    self._guarded_pod_network_sync(spec.network, spec.network_id)
                raise
        container_id = created.get("Id") if isinstance(created, dict) else adopted_id
        container_id = container_id if isinstance(container_id, str) and container_id else None
        # Started by ID, never a same-name successor (a restored container that took the name since the create); a
        # failure carries the ID (created_container_id), so its cleanup removes this container, never the successor.
        try:
            if spec.before_create is not None and adopt_existing:
                spec.before_create()
            if spec.storage_limit_gb:
                covered = {
                    posixpath.normpath(mount.target)
                    for mount in (*spec.volumes, *spec.driver_volumes, *spec.cached_model)
                }
                info = self._api_client.inspect_container(container_id or spec.name)
                # a reboot's helper binds the old container's own volumes to this one, with the renter's data (DAH-9207)
                covered |= {bind.split(":")[1] for bind in (info.get("HostConfig") or {}).get("Binds") or ()}
                volumes = {mount["Destination"] for mount in info.get("Mounts") or () if mount.get("Type") == "volume"}
                if uncovered := sorted(volumes - covered):
                    from docker.utils import version_gte

                    if version_gte(self._api_client.api_version, "1.45"):
                        raise UncoveredImageVolumes(uncovered)
                    # Docker 25 and older drops the folder and mounts the whole workspace there
                    logger.warning("Docker is older than 26: the image of %s keeps its own volumes", spec.name)
            if spec.before_start is not None:
                spec.before_start(
                    [
                        name.lstrip("/")
                        for container in self._api_client.containers(all=True)
                        for name in container.get("Names") or ()
                    ]
                )
            if spec.before_start_call is not None:
                spec.before_start_call()
            try:
                if spec.keep_layer is not None:
                    spec.keep_layer.start()
                else:
                    self._api_client.start(container_id or spec.name)
            except Exception:
                if spec.network and spec.network != RENTAL_NETWORK_NAME:
                    self._guarded_pod_network_sync(spec.network, spec.network_id)
                raise
        except Exception as exc:
            if container_id:
                exc.container_id = container_id
            raise
        return container_id

    def _adopt_container_by_name_sync(self, spec: ContainerRunSpec) -> str | None:
        """The idempotency check before a retried `containers/create`.

        The inspected `Id` ("" when the daemon sent none) when a container named `spec.name` already
        exists and runs `spec.image` — the first attempt's create reached the daemon and only its
        answer was lost — so the retry skips `create` and goes straight to `start`; None otherwise. A same-name container on another image is not
        ours to adopt or remove: the retry refuses it with the conflict named.
        """
        try:
            info = self._api_client.inspect_container(spec.name)
        except Exception as exc:
            if _is_docker_not_found_error(exc):
                return None
            raise
        config = info.get("Config") if isinstance(info, dict) else None
        existing_image = config.get("Image") if isinstance(config, dict) else None
        mode = (info.get("HostConfig") or {}).get("NetworkMode") if isinstance(info, dict) else None
        if spec.network_id and mode != spec.network_id:
            # created on another bridge than the one this create guarded (a restored container under the name)
            raise ContainerNameTakenOnRetry(
                "Docker SDK run container refused after a transport retry: a container named "
                f"{spec.name} already exists on network {mode!r}, not the guarded {spec.network_id!r}"
            )
        labels = (config.get("Labels") if isinstance(config, dict) else None) or {}
        if existing_image == spec.image and labels.get(RENTAL_CREATE_TOKEN_LABEL) != spec.create_token:
            raise ContainerNameHeldByOtherCreate(
                "Docker SDK run container refused after a transport retry: a container named "
                f"{spec.name} already exists, but this create did not make it"
            )
        if existing_image == spec.image:
            existing_id = info.get("Id")
            return existing_id if isinstance(existing_id, str) else ""
        raise ContainerNameTakenOnRetry(
            "Docker SDK run container refused after a transport retry: a container named "
            f"{spec.name} already exists with image {existing_image!r}, not {spec.image!r}"
        )

    def _ensure_rental_network_sync(self, name: str, host_networks: list[str] | None = None) -> str:
        """The container's network exists on the host and has inter-container traffic off.

        Runs before every rental `create_container`, so the isolation holds on a host that has never
        seen a rental, on one whose network was removed by hand, and for two creates racing on the
        same host (the loser's `create_network` conflicts and the network is inspected again). A
        network of that name whose options do not turn ICC off is refused rather than used: running
        the pod on it would silently restore the docker0 behaviour this network exists to end.

        A rental's own bridge (DAH-6737) is created from the `lium-rentals` template, which is ensured
        first. The bridges of ended rentals are removed under the host lock before the pod's guard
        (rental_egress_guard.reserve_pod_bridge), never here.
        """
        options, labels = dict(RENTAL_NETWORK_OPTIONS), dict(RENTAL_NETWORK_LABELS)
        if name != RENTAL_NETWORK_NAME:
            self._ensure_rental_network_sync(RENTAL_NETWORK_NAME, host_networks)
            labels = dict(POD_NETWORK_LABELS)
        network = self._inspect_network_or_none(name)
        if network is None:
            if name != RENTAL_NETWORK_NAME:
                template = self._inspect_network_or_none(RENTAL_NETWORK_NAME) or {}
                if mtu := (template.get("Options") or {}).get(RENTAL_NETWORK_MTU_OPTION):
                    options[RENTAL_NETWORK_MTU_OPTION] = mtu
            try:
                self._api_client.create_network(
                    name,
                    driver="bridge",
                    options=options,
                    labels=labels,
                )
            except Exception as exc:
                network = self._inspect_network_or_none(name)
                if network is None and host_networks is not None and pools_exhausted(exc):
                    network = self._create_network_on_free_subnet_sync(name, options, labels, host_networks)
                if network is None:
                    raise RentalDockerOperationError(
                        _wrap_error_message(f"Docker SDK create network {name} failed", exc)
                    ) from exc
            else:
                network = self._inspect_network_or_none(name)
                if network is None:
                    raise RentalDockerOperationError(
                        f"Docker network {name} was created but cannot be inspected"
                    )
        _require_icc_off(name, network)
        if labels.get(POD_NETWORK_LABEL) and (network.get("Labels") or {}).get(POD_NETWORK_LABEL) != "pod":
            # not made by a guarded create: the guard's inventory of pod bridges would not keep its rules
            raise RentalDockerOperationError(
                f"Docker network {name} exists on the executor without the {POD_NETWORK_LABEL}=pod label; "
                "refusing to run the rental on it. Remove the network once it is empty."
            )
        return network.get("Id") or name

    def _create_network_on_free_subnet_sync(
        self, name: str, options: dict, labels: dict, host_networks: list[str]
    ) -> dict | None:
        from docker.types import IPAMConfig, IPAMPool

        host = [ipaddress.ip_network(net, strict=False) for net in host_networks]
        lost = []
        for attempt in range(1, _POD_NETWORK_FALLBACK_ATTEMPTS + 1):
            # a lost subnet is never tried again: a create still in flight holds it before any listing shows it
            docker = self._docker_subnets()
            subnet = _free_fallback_subnet(host + lost + docker)
            if subnet is None:
                widest = sorted((net for net in host + docker if net.version == 4), key=lambda net: net.prefixlen)[:3]
                raise RentalDockerOperationError(
                    f"Docker SDK create network {name}: Docker's address pools are used up and no /28 of "
                    f"{_POD_NETWORK_FALLBACK_SPACE} is free of the host's {len(host)} routes and Docker's "
                    f"{len(docker)} subnets (widest: {', '.join(map(str, widest))})"
                )
            try:
                self._api_client.create_network(
                    name,
                    driver="bridge",
                    options=options,
                    labels=labels,
                    ipam=IPAMConfig(pool_configs=[IPAMPool(subnet=str(subnet))]),
                )
            except Exception as exc:
                network = self._inspect_network_or_none(name)
                if network is not None:
                    return network
                if attempt == _POD_NETWORK_FALLBACK_ATTEMPTS:
                    raise RentalDockerOperationError(
                        _wrap_error_message(f"Docker SDK create network {name} on {subnet} failed", exc)
                    ) from exc
                lost.append(subnet)
                continue
            return self._inspect_network_or_none(name)
        return None

    def _docker_subnets(self) -> list:
        subnets = []
        for existing in self._api_client.networks():
            for config in (existing.get("IPAM") or {}).get("Config") or []:
                with suppress(ValueError):
                    subnets.append(ipaddress.ip_network(config.get("Subnet") or "", strict=False))
        return subnets

    def _guarded_pod_network_sync(self, name: str, network_id: str | None) -> dict:
        """The pod's own bridge as its egress drop was applied to it, inspected only: never created after the drop.

        Gone, or a same-name bridge with another ID (removed and made again since), refuses the start (DAH-6737)."""
        network = self._inspect_network_or_none(name)
        if network is None or (network_id and network.get("Id") != network_id):
            raise RentalPodBridgeGone(f"Docker network {name} is gone since its egress drop was applied")
        return network

    def _move_stopped_container_to_network_sync(
        self, container_name: str, network: str, network_id: str | None = None
    ) -> bool:
        """Move a stopped container that predates `network` onto it; True when it moved.

        A container keeps the network it was created with across `docker start`, so a pod created
        before rentals ran on `network` would stay on a shared bridge (docker0, or the one
        `lium-rentals` every rental used before DAH-6737) for its whole life. Published ports are host
        config and survive the move. A running container is left alone (a move would cut its live
        connections), and so is one on host, none or another container's namespace: only the shared
        bridges are the old setups this replaces.

        A pod's own bridge is never created here, after its egress drop (DAH-6737): it is inspected, must still be the
        one the drop was applied to (`network_id`), and the container is bound to that ID. A stopped pod whose own
        bridge is gone (a mode naming another bridge) is refused the same way, never started on whatever answers.
        """
        info = self._api_client.inspect_container(container_name)
        state = info.get("State") or {}
        if state.get("Running") or state.get("Restarting"):
            return False
        networks = (info.get("NetworkSettings") or {}).get("Networks") or {}
        mode = (info.get("HostConfig") or {}).get("NetworkMode") or "default"
        own = network != RENTAL_NETWORK_NAME
        if own:
            target = self._guarded_pod_network_sync(network, network_id)
            _require_icc_off(network, target)
            network_id = target.get("Id") or network_id
        if mode not in ("default", "bridge", RENTAL_NETWORK_NAME):
            if own and mode not in (network, network_id, "host", "none") and not mode.startswith("container:"):
                raise RentalPodBridgeGone(f"{container_name} is bound to network {mode}, not its guarded {network}")
            return False
        # a moved pod keeps NetworkMode lium-rentals, which `docker start` resolves: the template is recreated (with
        # the pod's own bridge) when it was pruned while the pod was stopped, moved before or not
        self._ensure_rental_network_sync(RENTAL_NETWORK_NAME)
        if own:
            if network_id in {value.get("NetworkID") for value in networks.values()}:
                return False
        elif network in networks:
            return False
        target_ref = network
        try:
            for name in sorted(networks):
                try:
                    self._api_client.disconnect_container_from_network(container_name, name)
                except Exception:
                    # an old network removed while the pod was stopped holds nothing to leave
                    if self._inspect_network_or_none(name) is not None:
                        raise
            if own:
                # docker-py sends EndpointConfig {}: dockerd then keeps the attachment by network name and resolves the
                # name again at start, a same-name bridge made since included. NetworkID pins it to the guarded one (F-36)
                api = self._api_client
                response = api._post_json(
                    api._url("/networks/{0}/connect", network_id),
                    data={"Container": container_name, "EndpointConfig": {"NetworkID": network_id}},
                )
                api._raise_for_status(response)
            else:
                self._api_client.connect_container_to_network(container_name, target_ref)
        except Exception as exc:
            raise RentalPodNetworkMoveFailed(
                _wrap_error_message(f"Docker SDK move of {container_name} onto network {network} failed", exc)
            ) from exc
        return True

    def _inspect_network_or_none(self, name: str) -> dict | None:
        try:
            return self._api_client.inspect_network(name)
        except Exception as exc:
            if _is_docker_not_found_error(exc):
                return None
            raise

    def _create_volume_sync(
        self,
        *,
        volume_name: str,
        driver: str | None,
        driver_opts: dict[str, str] | None,
        timeout: int | None,
        labels: dict[str, str] | None = None,
        adopt_existing: bool = False,
    ) -> None:
        if adopt_existing and self._adopt_volume_by_name_sync(volume_name, driver):
            return
        with self._request_timeout(timeout):
            self._api_client.create_volume(
                name=volume_name,
                driver=driver,
                driver_opts=driver_opts,
                labels=labels,
            )

    @contextmanager
    def _request_timeout(self, timeout: int | None) -> Iterator[None]:
        original_timeout = getattr(self._api_client, "timeout", None)
        should_override_timeout = timeout is not None and hasattr(
            self._api_client,
            "timeout",
        )
        if should_override_timeout:
            self._api_client.timeout = None if timeout == 0 else timeout
        try:
            yield
        finally:
            if should_override_timeout:
                self._api_client.timeout = original_timeout

    def _adopt_volume_by_name_sync(self, volume_name: str, driver: str | None) -> bool:
        """The idempotency check before a retried `volumes/create`: adopt a same-name volume on
        the requested driver (Docker's default `local` when none was asked for); refuse another."""
        try:
            info = self._api_client.inspect_volume(volume_name)
        except Exception as exc:
            if _is_docker_not_found_error(exc):
                return False
            raise
        existing_driver = info.get("Driver") if isinstance(info, dict) else None
        wanted_driver = driver or "local"
        # a plugin driver is inspected as `<alias>:<tag>` while it may be requested as `<alias>`,
        # which is `<alias>:latest`; another tag is another plugin (vloopback:v2 beside vloopback)
        if isinstance(existing_driver, str) and _with_default_tag(existing_driver) == _with_default_tag(wanted_driver):
            return True
        raise RentalDockerOperationError(
            "Docker SDK create volume refused after a transport retry: a volume named "
            f"{volume_name} already exists on driver {existing_driver!r}, not {wanted_driver!r}"
        )

    def _pull_sync(self, image: str) -> None:
        # docker.APIClient.pull() hardcodes timeout=None for /images/create.
        # Call the same endpoint directly so rental image pulls keep the
        # create_container timeout cap instead of waiting forever.
        from docker import auth, utils

        repository, image_tag = utils.parse_repository_tag(image)
        tag = image_tag or "latest"
        registry, _ = auth.resolve_repository_name(repository)
        response = self._api_client._post(
            self._api_client._url("/images/create"),
            params={"tag": tag, "fromImage": repository},
            headers=_build_pull_headers(self._api_client, registry),
            stream=True,
            timeout=self._normalized_pull_timeout_seconds(),
        )
        self._api_client._raise_for_status(response)

        self.pull_progress = {}
        for event in self._api_client._stream_helper(response, decode=True) or ():
            _raise_pull_event_error(event)
            _track_pull_progress(self.pull_progress, event)

    def _normalized_pull_timeout_seconds(self) -> int | float | None:
        if self._pull_timeout_seconds is None or self._pull_timeout_seconds <= 0:
            return None
        return self._pull_timeout_seconds

    def _exec_in_container_sync(self, spec: ContainerExecSpec) -> ContainerExecResult:
        stdin_data = _encode_exec_stdin(spec.stdin)
        # Every spec routed here is rental bootstrap writing to /root or /etc, so
        # it must not inherit a non-root image USER (DAH-2534). Numeric uid, so no
        # root entry in the image's /etc/passwd is required. The renter's own
        # workload still runs as the image's USER — only these execs are pinned.
        exec_create_result = self._api_client.exec_create(
            container=spec.container_name,
            cmd=list(spec.argv),
            stdin=stdin_data is not None,
            environment=spec.environment or None,
            user="0",
        )
        exec_id = exec_create_result["Id"]

        if stdin_data is None:
            output = self._api_client.exec_start(exec_id, demux=True)
        else:
            exec_socket = self._api_client.exec_start(exec_id, socket=True)
            output = _write_stdin_and_read_exec_output(exec_socket, stdin_data)

        inspect_result = self._api_client.exec_inspect(exec_id)
        stdout, stderr = _decode_exec_output(output)
        return ContainerExecResult(
            exit_status=int(inspect_result.get("ExitCode") or 0),
            stdout=stdout,
            stderr=stderr,
        )


@dataclass(slots=True)
class RentalDockerSdkClientFactory:
    api_client_factory: Callable[..., object] | None = None
    timeout: int = 60
    pull_timeout_seconds: int = DEFAULT_DOCKER_PULL_TIMEOUT_SECONDS

    @asynccontextmanager
    async def connect(
        self,
        *,
        executor_info: ExecutorSSHInfo,
        private_key: str,
    ) -> AsyncIterator[RentalDockerSdkClient]:
        host_key = require_rental_docker_ssh_host_key(executor_info)
        # a hostname is resolved and checked once here; paramiko then dials (and re-dials) these
        # addresses over a socket we open, never a second lookup of the name. The name and its DNS are
        # the miner's: the lookup runs in node_host's pool under that miner's quota (node_owner), so a
        # zone that never answers stalls only its own miner's connects, never another miner's.
        try:
            async with asyncio.timeout(_DOCKER_SSH_REOPEN_TIMEOUT_SECONDS):
                pinned_addresses = await resolve_node_host(executor_info.address, executor_info.ssh_port)
        except TimeoutError as exc:
            raise RentalDockerConnectionError(
                _wrap_error_message(
                    "Docker SDK client construction failed",
                    NodeHostError(
                        f"{executor_info.address} did not resolve within"
                        f" {_DOCKER_SSH_REOPEN_TIMEOUT_SECONDS}s"
                    ),
                )
            ) from exc
        except NodeHostError as exc:
            raise RentalDockerConnectionError(
                _wrap_error_message("Docker SDK client construction failed", exc)
            ) from exc
        with tempfile.TemporaryDirectory(prefix="lium-rental-docker-ssh-") as temp_dir:
            ssh_home = Path(temp_dir)
            ssh_dir = ssh_home / ".ssh"
            ssh_dir.mkdir(mode=0o700)

            key_path = ssh_dir / "id_executor"
            key_path.write_text(private_key)
            key_path.chmod(0o600)

            known_hosts_path = ssh_dir / "known_hosts"
            known_hosts_path.write_text(
                _build_known_hosts_text(
                    host=executor_info.address,
                    port=executor_info.ssh_port,
                    host_key=host_key,
                )
            )
            known_hosts_path.chmod(0o600)
            _validate_paramiko_known_hosts(known_hosts_path)

            create = partial(
                _in_docker_thread,
                self._create_api_client,
                _build_docker_ssh_base_url(executor_info),
                key_path,
                known_hosts_path,
                pinned_addresses,
            )
            try:
                try:
                    api_client = await create()
                except HostDockerUnresponsive:
                    raise
                except Exception as exc:
                    # the client asks the daemon for its version: a drop there costs one more
                    # connect (nothing on the host has changed yet), never a third
                    if not is_rental_docker_transport_error(exc):
                        raise
                    logger.warning(
                        _m(
                            "Docker SDK connect retried once after the SSH transport dropped",
                            extra=get_extra_info(
                                {
                                    "docker_operation": "connect",
                                    "error_class": TRANSPORT_ERROR_CLASS,
                                    "first_error": str(exc),
                                }
                            ),
                        )
                    )
                    api_client = await create()
            except HostDockerUnresponsive:
                raise
            except Exception as exc:
                raise RentalDockerConnectionError(
                    _wrap_error_message("Docker SDK client construction failed", exc)
                ) from exc

            client = RentalDockerSdkClient(
                api_client,
                pull_timeout_seconds=self.pull_timeout_seconds,
            )
            try:
                yield client
            finally:
                await client.aclose()

    def _create_api_client(
        self,
        base_url: str,
        key_path: Path,
        known_hosts_path: Path,
        pinned_addresses: list,
    ):
        if self.api_client_factory is not None:
            return self.api_client_factory(
                base_url=base_url,
                timeout=self.timeout,
                use_ssh_client=False,
            )

        return _default_docker_api_client_factory(
            base_url=base_url,
            timeout=self.timeout,
            use_ssh_client=False,
            key_path=key_path,
            known_hosts_path=known_hosts_path,
            pinned_addresses=pinned_addresses,
        )


# A pod's container must keep running so the SSH keys can be installed and the renter can log
# in. An image whose default command is a bare shell (`pytorch/pytorch`, `nvidia/cuda`:
# CMD ["/bin/bash"]) exits at once without a TTY: the most common failed rent of a renter image
# in early October 2026.
_INTERACTIVE_SHELLS = frozenset(
    {"sh", "bash", "zsh", "/bin/sh", "/bin/bash", "/bin/zsh", "/usr/bin/bash", "/usr/bin/zsh"}
)
KEEP_ALIVE_COMMAND: tuple[str, ...] = ("sleep", "infinity")
# entrypoints that end in `exec "$@"`: with no Cmd they exit at start (the backend's image_startup_check lists the same)
_PASS_THROUGH_ENTRYPOINTS = frozenset({"nvidia_entrypoint.sh"})


def keep_alive_command_for(entrypoint: tuple[str, ...], cmd: tuple[str, ...]) -> tuple[str, ...]:
    """`sleep infinity` when the image's default command would exit at start; () keeps it.

    The command replaces only Cmd, so an entrypoint wrapper that ends in `exec "$@"`
    (nvidia/cuda's) still runs.
    """
    if len(cmd) == 1 and cmd[0] in _INTERACTIVE_SHELLS:
        return KEEP_ALIVE_COMMAND
    if not cmd and not entrypoint:
        return KEEP_ALIVE_COMMAND
    if (
        not cmd
        and len(entrypoint) == 1
        and entrypoint[0].rsplit("/", 1)[-1] in _PASS_THROUGH_ENTRYPOINTS
    ):
        return KEEP_ALIVE_COMMAND
    return ()


# DAH-7429: a pod whose start command ends (a training run that finished, a crash) used to stop the
# container, which read as POD_NOT_RUNNING against the provider. The start command now runs as a child
# of this shell, under docker-init as PID 1 (reaps orphans): its exit code goes to the file below and the
# shell stays up. The command runs in the foreground, as a background job of a non-interactive sh starts with
# SIGINT/SIGQUIT ignored; docker stop reaches it through docker-init's process-group kill
# (START_COMMAND_WRAPPER_ENVIRONMENT), and the shell then exits 0.
START_COMMAND_EXIT_CODE_FILE = "/tmp/.lium_start_command_exit_code"
START_COMMAND_WRAPPER_SCRIPT = (
    f'f={START_COMMAND_EXIT_CODE_FILE}; rm -f "$f"; '
    "trap 'exit 0' TERM INT; "
    '"$@"; echo "$?" > "$f"; '
    # an image may have no `sleep`: then wait on a child that stopped itself, both shell builtins, never a busy loop
    "while sleep 86400; do :; done; sh -c 'kill -STOP $$' & wait"
)
START_COMMAND_WRAPPER_ENVIRONMENT = {"TINI_KILL_PROCESS_GROUP": "1"}
# `sh` from the image's PATH, as the key-setup exec finds it: an image may keep its shell outside /bin, or have none
# (then its pod runs unwrapped, as before, with no exit code: image_runs_shell)
IMAGE_SHELL_PROBE_SECONDS = 20
IMAGE_SHELL_PROBE_LABEL = "io.lium.shell-probe"
# image digest -> whether it runs `sh`: only an image's first create waits for the probe
_IMAGE_RUNS_SHELL: dict[str, bool] = {}


def sh_holds_env_names(names: Iterable[str]) -> bool:
    """Whether `sh` passes all these variables on: dash drops a name such as `discovery.type` from its children."""
    return all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) for name in names)


def _warn_shell_probe_no(image: str, reason: str) -> None:
    logger.warning(
        _m(
            "Shell probe answered no: the pod runs its own command without the keep-alive wrapper",
            extra=get_extra_info({"image": image, "reason": reason}),
        )
    )
START_COMMAND_WRAPPER_ENTRYPOINT = shlex.join(("sh", "-c", START_COMMAND_WRAPPER_SCRIPT, "lium-start"))
# PID 1 must be these themselves; a sysbox pod's image commonly boots systemd
_OWN_PID1_COMMANDS = frozenset({"init", "systemd"})


def wrapped_start_argv(
    custom_entrypoint: str | None,
    custom_command: tuple[str, ...],
    image_default: tuple[tuple[str, ...], tuple[str, ...]] | None,
) -> tuple[str, ...]:
    """The argv Docker would run for the pod (Entrypoint + Cmd, as the daemon merges them), to run under the
    start-command wrapper; () when it is not known (image not read) or must stay PID 1."""
    if custom_entrypoint and custom_entrypoint.strip():
        try:
            argv = tuple(shlex.split(custom_entrypoint)) + custom_command
        except ValueError:
            return ()
    elif image_default is None:
        return ()
    else:
        # a given Cmd replaces the image's; the image Entrypoint stays. An image Cmd that exits at start (a bare
        # shell) runs the keep-alive under the wrapper instead, so a healthy pod reports no exit code
        argv = image_default[0] + (custom_command or keep_alive_command_for(*image_default) or image_default[1])
    if not argv or argv[0].rsplit("/", 1)[-1] in _OWN_PID1_COMMANDS:
        return ()
    return argv


def build_container_command_argv(startup_commands: str | None) -> tuple[str, ...]:
    if not startup_commands or not startup_commands.strip():
        return ()
    import shlex

    try:
        return tuple(shlex.split(startup_commands))
    except ValueError:
        return ()


def build_gpu_docker_config(
    gpu_uuids: tuple[str, ...] | list[str] | None,
    *,
    device_nodes: tuple[str, ...] | list[str] = (),
) -> GpuDockerConfig:
    requested_uuids = tuple(gpu_uuids or ())
    device_request = (
        GpuDeviceRequest(device_ids=requested_uuids)
        if requested_uuids
        else GpuDeviceRequest(count=-1)
    )
    return GpuDockerConfig(
        device_requests=(device_request,),
        device_mounts=tuple(
            DeviceMount(path_on_host=node, path_in_container=node)
            for node in device_nodes
        ),
    )


# The backend's add fence (lium-platform DAH-6441) expires after an hour; this bound is what makes that expiry safe.
AUTHORIZED_KEYS_APPEND_DEADLINE_SECONDS = 60
AUTHORIZED_KEYS_LOCK_WAIT_SECONDS = 30
# the lium CLI's transfer-key lock (TRANSFER_KEY_LOCK, ~/.ssh/.lium-cp.lock): its cp grant and revoke wait for these edits
AUTHORIZED_KEYS_LOCK_FILE = ".lium-cp.lock"


def _authorized_keys_lock(quoted_dir: str, busy_exit: int) -> str:
    """Serializes the add and the remove, so a remove's read-filter-write never drops a key an add appended in between
    and a delayed remove never writes back over a later one. BusyBox's flock has no -w, so poll -n. An image without
    flock edits unlocked, as before: a lock that survives a killed holder would block every later edit."""
    return (
        f"if command -v flock >/dev/null 2>&1; then exec 9>>{quoted_dir}/{AUTHORIZED_KEYS_LOCK_FILE} || exit {busy_exit}; "
        f"waited=0; until flock -n 9; do if [ $waited -ge {AUTHORIZED_KEYS_LOCK_WAIT_SECONDS} ]; then exit "
        f"{busy_exit}; fi; waited=$((waited + 1)); sleep 1; done; fi; "
    )


def build_authorized_keys_exec_spec(
    *,
    container_name: str,
    public_keys: list[str] | tuple[str, ...],
    target_path: str = "/root/.ssh/authorized_keys",
    append_deadline_seconds: int = AUTHORIZED_KEYS_APPEND_DEADLINE_SECONDS,
) -> ContainerExecSpec:
    import shlex

    key_data = "".join(f"{public_key}\n" for public_key in public_keys)
    # chmod up front: key injection now runs before the sshd bootstrap's own
    # `chmod 700` (DAH-2341), and sshd may come up in between.
    quoted_dir = shlex.quote(target_path.rsplit("/", 1)[0])
    # DAH-6441: the keys are read whole first and appended only within the deadline of this exec's own start, so an
    # add whose connection stalled can never append later, after the backend has confirmed a removal of that key.
    # Shell builtins (printf, test) beside the cat/mkdir/chmod the add always needed: the clock is /proc/uptime, so
    # images without date or mktemp still take keys. Read whole with cat: in a Sysbox pod it is a FUSE file that
    # fails the shell's byte-wise `read`.
    script = (
        "start=$(cat /proc/uptime) || exit 1; "
        f"mkdir -p {quoted_dir} && chmod 700 {quoted_dir} && keys=$(cat) || exit 1; "
        + _authorized_keys_lock(quoted_dir, 75)
        + "now=$(cat /proc/uptime) || exit 1; "
        f'if [ $(( ${{now%%.*}} - ${{start%%.*}} )) -gt {append_deadline_seconds} ]; then '
        'echo "authorized_keys append deadline passed" >&2; exit 75; fi; '
        f'printf "%s\\n" "$keys" >> {shlex.quote(target_path)}'
    )
    return ContainerExecSpec(
        container_name=container_name,
        argv=("sh", "-c", script),
        stdin=key_data,
    )


def build_remove_authorized_keys_exec_spec(
    *,
    container_name: str,
    public_keys: list[str] | tuple[str, ...],
    target_path: str = "/root/.ssh/authorized_keys",
) -> ContainerExecSpec:
    import shlex

    key_data = "".join(f"{public_key}\n" for public_key in public_keys)
    quoted_dir = shlex.quote(target_path.rsplit("/", 1)[0])
    quoted_path = shlex.quote(target_path)
    # This shell runs inside the target container. Public keys are supplied via
    # stdin and matched from a temp file, so key contents are never interpolated
    # into host-side Docker shell text or into this argv.
    script = (
        "set -e; "
        f"mkdir -p {quoted_dir}; "
        + _authorized_keys_lock(quoted_dir, 1)
        + f"touch {quoted_path} && "
        "keys=$(mktemp) && filtered=$(mktemp) && "
        "trap 'rm -f \"$keys\" \"$filtered\"' EXIT && "
        "cat > \"$keys\" && "
        f"if grep -vxF -f \"$keys\" {quoted_path} > \"$filtered\"; then "
        ":; else status=$?; "
        "[ \"$status\" -eq 1 ] || exit \"$status\"; fi; "
        f"cat \"$filtered\" > {quoted_path}"
    )
    return ContainerExecSpec(
        container_name=container_name,
        argv=("sh", "-c", script),
        stdin=key_data,
        # filtering the same keys out twice leaves the same file
        idempotent=True,
    )


def build_environment_exec_spec(
    *,
    container_name: str,
    environment: dict[str, str] | None,
) -> ContainerExecSpec | None:
    env_lines = [
        f"{key}={value}"
        for key, value in (environment or {}).items()
        if key and value and key.strip() and str(value).strip()
    ]
    if not env_lines:
        return None
    return ContainerExecSpec(
        container_name=container_name,
        argv=("sh", "-c", ENVIRONMENT_SCRIPT),
        stdin="".join(f"{line}\n" for line in env_lines),
    )


def _default_docker_api_client_factory(**kwargs):
    import docker

    key_path = kwargs.pop("key_path", None)
    known_hosts_path = kwargs.pop("known_hosts_path", None)
    pinned_addresses = kwargs.pop("pinned_addresses", [])
    if key_path is not None and known_hosts_path is not None:
        return _create_docker_api_client_with_rental_ssh_adapter(
            docker_module=docker,
            key_path=key_path,
            known_hosts_path=known_hosts_path,
            pinned_addresses=pinned_addresses,
            **kwargs,
        )

    return docker.APIClient(**kwargs)


def _create_docker_api_client_with_rental_ssh_adapter(
    *,
    docker_module,
    key_path: Path,
    known_hosts_path: Path,
    pinned_addresses: list = (),
    **kwargs,
):
    import docker.api.client as docker_api_client

    # docker-py normally discovers SSH identity/known_hosts via ~/.ssh. Patch
    # its adapter only during construction so this rental client uses our
    # operation-scoped files without mutating process-global HOME.
    adapter_class = _build_rental_ssh_http_adapter_class(
        key_path=key_path,
        known_hosts_path=known_hosts_path,
        pinned_addresses=pinned_addresses,
    )
    version = kwargs.pop("version", None)
    resolve_version = version is None or (isinstance(version, str) and version.lower() == "auto")
    # any valid version skips docker-py's request; the daemon's own is read after the lock
    construct_version = (
        docker_module.constants.MINIMUM_DOCKER_API_VERSION if resolve_version else version
    )
    with _DOCKER_SDK_SSH_ADAPTER_LOCK:
        original_adapter = docker_api_client.SSHHTTPAdapter
        docker_api_client.SSHHTTPAdapter = adapter_class
        try:
            # no network here: the adapter defers its connect
            api_client = docker_module.APIClient(version=construct_version, **kwargs)
        finally:
            docker_api_client.SSHHTTPAdapter = original_adapter

    try:
        adapter = getattr(api_client, "_custom_adapter", None)
        if isinstance(adapter, adapter_class):
            # same errors as before (paramiko's own auth/connect failure), just outside the lock
            adapter.connect_deferred()
        if resolve_version:
            try:
                api_client._version = api_client._retrieve_server_version()
            except Exception as exc:
                if isinstance(adapter, adapter_class) and _daemon_gave_no_answer(adapter, exc):
                    raise HostDockerUnresponsive(
                        f"the host's Docker daemon did not answer its version request: {_error_text(exc)}"
                    ) from exc
                raise
    except BaseException:
        with suppress(Exception):
            api_client.close()
        raise
    return api_client


def _daemon_gave_no_answer(adapter, exc: BaseException) -> bool:
    # the SSH session is still up and the failure is not the channel's: the request reached
    # `docker system dial-stdio` and dockerd did not answer it within the client's timeout, or is down
    import paramiko

    transport = adapter.ssh_client.get_transport() if adapter.ssh_client else None
    return (
        transport is not None
        and transport.is_active()
        and not any(
            isinstance(item, (paramiko.SSHException, RentalDockerTransportDropped))
            for item in _iter_exception_chain(exc)
        )
    )


# The Docker SDK SSH session idles through a long build, so it needs a keepalive.
RENTAL_DOCKER_SSH_KEEPALIVE_INTERVAL_SEC = 30
# Docker answers exec start / attach with these, then streams raw bytes on the same channel.
_DOCKER_RAW_STREAM_CONTENT_TYPES = (
    "application/vnd.docker.raw-stream",
    "application/vnd.docker.multiplexed-stream",
)


def _build_rental_ssh_http_adapter_class(
    *,
    key_path: Path,
    known_hosts_path: Path,
    pinned_addresses: list = (),
):
    """``pinned_addresses``: ``resolve_node_host``'s results for a node registered by hostname.
    Every (re)connect then hands paramiko a socket to one of them, so the name is not looked up
    again; paramiko still checks the host key against the name. Empty for an IP literal."""
    from docker.transport.sshconn import SSHConnection, SSHConnectionPool, SSHHTTPAdapter

    class RentalSSHConnection(SSHConnection):
        """docker-py's SSH channel connection with the dropped-transport cases made typed.

        Upstream `connect()` dereferences whatever `open_session()` hands back and urllib3's
        `getresponse()` calls `settimeout` on `self.sock` unguarded; with the paramiko transport
        gone both end in `'NoneType' object has no attribute 'settimeout'` or a bare `EOFError`.
        Here they raise `RentalDockerTransportDropped`.
        """

        # set while Docker has taken the channel over as a raw stream (exec start, attach)
        hijacked = False

        def connect(self):
            import paramiko

            transport = self.ssh_transport
            if transport is None or not transport.is_active():
                raise RentalDockerTransportDropped(
                    "the SSH session to the executor is closed; no channel for the Docker API"
                )
            try:
                # paramiko's default is its 1 h channel_timeout
                channel = transport.open_session(timeout=_DOCKER_SSH_REOPEN_TIMEOUT_SECONDS)
            except EOFError as exc:
                raise RentalDockerTransportDropped(
                    "the SSH session ended while a Docker API channel was being opened"
                ) from exc
            if channel is None:
                raise RentalDockerTransportDropped(
                    "the SSH session returned no channel for the Docker API"
                )
            channel.settimeout(self.timeout)
            # paramiko waits for the exec's acknowledgement with no deadline; closing the channel ends the wait
            deadline = threading.Timer(_DOCKER_SSH_REOPEN_TIMEOUT_SECONDS, channel.close)
            deadline.start()
            try:
                channel.exec_command("docker system dial-stdio")
            except paramiko.SSHException as exc:
                raise RentalDockerTransportDropped(
                    "the SSH session did not start the Docker API command on its channel"
                ) from exc
            finally:
                deadline.cancel()
            self.sock = channel
            self.hijacked = False

        def getresponse(self):
            if self.sock is None:
                raise RentalDockerTransportDropped(
                    "the Docker API channel closed before the daemon's answer was read"
                )
            response = super().getresponse()
            self.hijacked = response.status == 101 or response.headers.get(
                "Content-Type", ""
            ).startswith(_DOCKER_RAW_STREAM_CONTENT_TYPES)
            return response

        def channel_is_reusable(self) -> bool:
            # the next call must not land in a raw stream, a closed channel or unread bytes
            channel = self.sock
            return not (
                self.hijacked or channel.closed or channel.eof_received or channel.recv_ready()
            )

    class RentalSSHConnectionPool(SSHConnectionPool):
        def _new_conn(self):
            return RentalSSHConnection(self.ssh_transport, self.timeout, self.ssh_host)

        def _get_conn(self, timeout):
            # docker-py's override skips urllib3's dropped-connection check (it would call fileno()
            # on the channel); with one pool for every call, a pooled channel is checked here
            conn = super()._get_conn(timeout)
            if conn.sock is None or conn.channel_is_reusable():
                return conn
            # a hijacked channel belongs to the stream's reader, who closes it
            if not conn.hijacked:
                conn.close()
            return self._new_conn()

    class RentalSSHHTTPAdapter(SSHHTTPAdapter):
        # upstream connects inside __init__, which runs under _DOCKER_SDK_SSH_ADAPTER_LOCK; the
        # builder calls connect_deferred() once the lock is released
        _connect_deferred = False

        def __init__(self, *args, **kwargs):
            self._connect_deferred = True
            super().__init__(*args, **kwargs)

        def connect_deferred(self) -> None:
            if self._connect_deferred:
                self._connect_deferred = False
                self._connect()

        def _connect(self) -> None:
            if self._connect_deferred:
                return
            if self.ssh_client and pinned_addresses:
                self.ssh_params["sock"] = dial_validated(
                    pinned_addresses, _DOCKER_SSH_REOPEN_TIMEOUT_SECONDS
                )
            super()._connect()
            transport = self.ssh_client.get_transport() if self.ssh_client else None
            if transport is not None:
                transport.set_keepalive(RENTAL_DOCKER_SSH_KEEPALIVE_INTERVAL_SEC)

        def _create_paramiko_client(self, base_url):
            import logging
            import urllib.parse

            import paramiko

            logging.getLogger("paramiko").setLevel(logging.WARNING)
            parsed_base_url = urllib.parse.urlparse(base_url)
            self.ssh_client = paramiko.SSHClient()  # dials the socket dial_validated opened  # noqa: TID251
            self.ssh_params = {
                "hostname": parsed_base_url.hostname,
                "port": parsed_base_url.port,
                "username": parsed_base_url.username,
                "key_filename": str(key_path),
                "look_for_keys": False,
                "allow_agent": False,
                # bounds a (re)connect: TCP connect, server banner, key auth
                "timeout": _DOCKER_SSH_REOPEN_TIMEOUT_SECONDS,
                "banner_timeout": _DOCKER_SSH_REOPEN_TIMEOUT_SECONDS,
                "auth_timeout": _DOCKER_SSH_REOPEN_TIMEOUT_SECONDS,
            }
            self.ssh_client.load_host_keys(str(known_hosts_path))
            self.ssh_client.set_missing_host_key_policy(paramiko.RejectPolicy())

        def get_connection(self, url, proxies=None):
            # upstream, minus the shell-out branch this adapter never takes, plus:
            # - one pool per host, not per URL: upstream opened a channel and ran
            #   `docker system dial-stdio` again for every new URL (3 round trips instead of 1);
            # - a pool is built on a live transport (upstream reconnects only when there is none)
            with self.pools.lock:
                pool = self.pools.get(self.ssh_host)
                if pool and pool.ssh_transport is not None and pool.ssh_transport.is_active():
                    return pool
                transport = self.ssh_client.get_transport()
                if transport is None or not transport.is_active():
                    # the build connected once, so the session dropped: a host gone silent fails
                    # this re-connect with a bare "timed out" that must still read as the drop
                    try:
                        self._connect()
                    except Exception as exc:
                        raise RentalDockerReconnectFailed(
                            "the SSH session to the executor dropped and could not be re-opened: "
                            f"{_error_text(exc)}"
                        ) from exc
                pool = RentalSSHConnectionPool(
                    ssh_client=self.ssh_client,
                    timeout=self.timeout,
                    maxsize=self.max_pool_size,
                    host=self.ssh_host,
                )
                self.pools[self.ssh_host] = pool
            return pool

        def reopen_transport(self) -> bool:
            """Drop every pool (their channels sit on the dead transport), open a new SSH session with the
            same key and known_hosts and close the old one; the next call gets a live channel.

            A call can also time out on a session that is still open. When the new login is refused (the
            executor removes the uploaded key 15 min after its upload), that session stays in use: False."""
            import paramiko

            with self.pools.lock:
                self.pools.clear()
            session = self.ssh_client.get_transport()
            try:
                self._connect()
            except paramiko.AuthenticationException:
                if session is None or not session.is_active():
                    raise
                self.ssh_client.close()  # the refused login's transport
                self.ssh_client._transport, session = session, None
                return False
            finally:
                if session is not None:
                    session.close()
            return True

    RentalSSHHTTPAdapter.__name__ = "RentalSSHHTTPAdapter"
    return RentalSSHHTTPAdapter


def _build_host_config_kwargs(spec: ContainerRunSpec) -> dict:
    kwargs = {
        "port_bindings": _port_bindings(spec.ports),
        "binds": _binds(spec.volumes),
        "mounts": _mounts(spec.driver_volumes, spec.cached_model, [volume for volume in spec.volumes if volume.subpath]),
        "restart_policy": _restart_policy(spec.restart_policy),
        "runtime": spec.runtime,
        "cap_add": list(spec.cap_add) or None,
        "security_opt": [f"seccomp={spec.seccomp_profile}"] if spec.seccomp_profile else None,
        "sysctls": spec.sysctls or None,
        "ulimits": _ulimits(spec.ulimits),
        "devices": _devices(spec.devices),
        "device_requests": _device_requests(spec.device_requests),
        "nano_cpus": spec.cpu_count * 1_000_000_000 if spec.cpu_count else None,
        "mem_limit": f"{spec.memory_gb}g" if spec.memory_gb else None,
        # Docker refuses --memory-swap without --memory. The byte on top: at exactly 0 swap, runc and sysbox-runc leave
        # MemorySwapMax off the systemd unit, so a daemon-reload on the host lifts the limit
        # (opencontainers/cgroups#74); 1 byte is kept on the unit and the kernel rounds it down to 0.
        "memswap_limit": (
            spec.memory_swap_gb * 1024**3 + 1 if spec.memory_gb and spec.memory_swap_gb else None
        ),
        "oom_score_adj": spec.oom_score_adj,
        "pids_limit": spec.pids_limit if spec.pids_limit else None,
        "storage_opt": (
            {"size": docker_size(spec.storage_limit_gb)}
            if spec.storage_limit_gb
            else None
        ),
        "shm_size": spec.shm_size,
        "log_config": {"type": "json-file", "config": spec.log_opts} if spec.log_opts else None,
        "network_mode": spec.network_id or spec.network,
        "init": True if spec.init else None,
    }
    return {key: value for key, value in kwargs.items() if value is not None}


def _free_fallback_subnet(taken: list) -> ipaddress.IPv4Network | None:
    taken = [net for net in taken if net.version == 4]
    for block in _POD_NETWORK_FALLBACK_SPACE.subnets(new_prefix=16):
        near = [net for net in taken if net.overlaps(block)]
        if any(net.supernet_of(block) for net in near):
            continue
        for candidate in block.subnets(new_prefix=_POD_NETWORK_FALLBACK_PREFIX):
            if not any(candidate.overlaps(net) for net in near):
                return candidate
    return None


def pools_exhausted(exc: Exception) -> bool:
    text = str(exc)
    return any(marker in text for marker in _POOLS_EXHAUSTED_MARKERS)


def parse_host_ipv4_networks(ip_route_output: str) -> list[str]:
    networks = []
    for line in ip_route_output.splitlines():
        tokens = line.split()
        unicast = not tokens or tokens[0] not in _ROUTE_TYPES or tokens[0] == "unicast"
        # a resolver reached through the gateway has no route of its own; a bridge over it would take the host's DNS
        if tokens and tokens[0] in _ROUTE_TYPES or tokens[:1] == ["nameserver"]:
            tokens = tokens[1:]
        # an onlink gateway, default route's too, sits in no route of its own
        gateways = [tokens[i + 1] for i, token in enumerate(tokens[:-1]) if token == "via"]
        for address in ([] if not tokens or tokens[0] == "default" else tokens[:1]) + gateways:
            with suppress(ValueError):
                network = ipaddress.ip_network(address, strict=False)
                # a full-tunnel VPN's 0.0.0.0/1 + 128.0.0.0/1 is a default route: more specific bridges win over it.
                # A blackhole or unreachable /1 is a deliberate drop and stays avoided
                if network.prefixlen > 1 or not unicast:
                    networks.append(str(network))
    return networks


def rental_network_isolated(network: dict) -> bool:
    """A Docker network inspect the rental create runs pods on; RentalNetworkCheck lists a node by the same rule."""
    options = network.get("Options") or {}
    return network.get("Driver") == "bridge" and options.get(RENTAL_NETWORK_ICC_OPTION) == "false"


def _require_icc_off(name: str, network: dict) -> None:
    if rental_network_isolated(network):
        return
    options = network.get("Options") or {}
    raise RentalDockerOperationError(
        f"Docker network {name} exists on the executor but is not a bridge with "
        f"{RENTAL_NETWORK_ICC_OPTION}=false (driver={network.get('Driver')!r}, options={options!r}); "
        "refusing to run the rental on it. Remove the network once it is empty so the validator "
        "recreates it with inter-container traffic off."
    )


def _ulimits(ulimits: tuple[ContainerUlimit, ...]) -> list | None:
    if not ulimits:
        return None
    from docker.types import Ulimit

    return [Ulimit(name=ulimit.name, soft=ulimit.soft, hard=ulimit.hard) for ulimit in ulimits]


def _container_ports(ports: tuple[PortBinding, ...]) -> list[tuple[int, str]]:
    return [(port.container_port, port.protocol) for port in ports]


def _port_bindings(ports: tuple[PortBinding, ...]) -> dict[str, int]:
    return {_port_key(port): port.host_port for port in ports}


def _port_key(port: PortBinding) -> str:
    return f"{port.container_port}/{port.protocol}"


def _container_volumes(volumes: tuple[VolumeMount, ...]) -> list[str]:
    return [volume.target for volume in volumes if not volume.subpath]


def _binds(volumes: tuple[VolumeMount, ...]) -> list[str]:
    return [
        f"{volume.source}:{volume.target}:{'ro' if volume.read_only else 'rw'}"
        for volume in volumes
        if not volume.subpath
    ]


def _mounts(
    volumes: tuple[DriverVolumeMount, ...], files: Sequence[VolumeFileMount], folders: Sequence[VolumeMount] = ()
) -> list | None:
    if not folders and not volumes and not files:
        return None
    from docker.types import DriverConfig, Mount

    return [Mount(target=folder.target, source=folder.source, subpath=folder.subpath) for folder in folders] + [
        Mount(target=volume.target, source=None, driver_config=DriverConfig(volume.driver, volume.driver_opts))
        for volume in volumes
    ] + [
        Mount(target=file.target, source=file.source, read_only=True, no_copy=True, subpath=file.subpath)
        for file in files
    ]


def _restart_policy(policy: str | None) -> dict[str, str] | None:
    if not policy:
        return None
    return {"Name": policy}


def _devices(devices: tuple[DeviceMount, ...]) -> list[str]:
    return [_device_arg(device) for device in devices]


def _device_arg(device: DeviceMount) -> str:
    target = device.path_in_container or device.path_on_host
    return f"{device.path_on_host}:{target}:{device.permissions}"


def _device_requests(device_requests: tuple[GpuDeviceRequest, ...]) -> list:
    if not device_requests:
        return []

    from docker.types import DeviceRequest

    return [
        DeviceRequest(
            count=device_request.count,
            device_ids=list(device_request.device_ids) or None,
            capabilities=[list(capability) for capability in device_request.capabilities],
        )
        for device_request in device_requests
    ]


def _encode_exec_stdin(value: str | bytes | None) -> bytes | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value
    return value.encode()


def _write_stdin_and_read_exec_output(exec_socket, stdin_data: bytes):
    try:
        _write_socket_data(exec_socket, stdin_data)
        _shutdown_socket_write(exec_socket)
        return _read_exec_socket_output(exec_socket)
    finally:
        close = getattr(exec_socket, "close", None)
        if close is not None:
            close()


def _write_socket_data(exec_socket, data: bytes) -> None:
    if not data:
        return

    write_socket = _socket_write_target(exec_socket)
    sendall = getattr(write_socket, "sendall", None)
    if sendall is not None:
        sendall(data)
        return

    write = getattr(write_socket, "write", None)
    if write is not None:
        write(data)
        flush = getattr(write_socket, "flush", None)
        if flush is not None:
            flush()
        return

    send = getattr(write_socket, "send", None)
    if send is None:
        raise TypeError("Docker SDK exec socket does not support stdin writes")

    sent = 0
    while sent < len(data):
        bytes_sent = send(data[sent:])
        if bytes_sent == 0:
            raise RuntimeError("Docker SDK exec socket write failed")
        sent += bytes_sent


def _shutdown_socket_write(exec_socket) -> None:
    write_socket = _socket_write_target(exec_socket)

    shutdown_write = getattr(write_socket, "shutdown_write", None)
    if shutdown_write is not None:
        shutdown_write()
        return

    shutdown = getattr(write_socket, "shutdown", None)
    if shutdown is not None:
        shutdown(socket_module.SHUT_WR)


def _socket_write_target(exec_socket):
    return getattr(exec_socket, "_sock", exec_socket)


def _read_exec_socket_output(exec_socket):
    from docker.utils.socket import consume_socket_output, demux_adaptor, frames_iter

    demuxed_frames = (
        demux_adaptor(stream, frame)
        for stream, frame in frames_iter(exec_socket, tty=False)
    )
    return consume_socket_output(demuxed_frames, demux=True)


def _decode_exec_output(output) -> tuple[str, str]:
    if isinstance(output, tuple):
        stdout, stderr = output
    else:
        stdout, stderr = output, b""
    return _decode_output_part(stdout), _decode_output_part(stderr)


def _decode_output_part(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return str(value)


def _build_pull_headers(api_client, registry: str) -> dict[str, str]:
    auth_configs = getattr(api_client, "_auth_configs", None)
    if not auth_configs or getattr(auth_configs, "is_empty", True):
        return {}

    from docker import auth

    header = auth.get_config_header(api_client, registry)
    return {"X-Registry-Auth": header} if header else {}


def _raise_pull_event_error(event) -> None:
    if not isinstance(event, dict):
        return

    message = event.get("error")
    error_detail = event.get("errorDetail")
    if not message and isinstance(error_detail, dict):
        message = error_detail.get("message")
    if not message:
        return

    from docker.errors import APIError

    raise APIError("Docker image pull failed", explanation=str(message))


# "Download complete" comes before extraction; a layer is done once registered
_LAYER_DONE_STATUSES = ("Pull complete", "Already exists")


_LAYER_STATUSES = (
    "Pulling fs layer", "Waiting", "Downloading", "Verifying Checksum", "Download complete", "Extracting",
    *_LAYER_DONE_STATUSES,
)


def _track_pull_progress(progress: dict[str, list], event) -> None:
    """Per layer: [bytes downloaded, done, bytes extracted, steps, last status, last non-byte counter]. A step is
    work advancing in a unit other than bytes: the layer moving to a new status, or a non-byte counter growing."""
    if not isinstance(event, dict) or not event.get("id"):
        return
    status = str(event.get("status") or "")
    # "Pulling from <repo>" carries the tag as its id, not a layer
    if status not in _LAYER_STATUSES:
        return
    layer = progress.setdefault(event["id"], [0, False, 0, 0, None, 0])
    if status != layer[4]:
        layer[3] += 1
        layer[4] = status
    detail = event.get("progressDetail") or {}
    current = detail.get("current")
    if not isinstance(current, int):
        current = None
    if current is not None and detail.get("units") not in (None, "", "B", "bytes"):
        # containerd image store: Extracting counts elapsed seconds ("units": "s"), which are not bytes
        if current > layer[5]:
            layer[3] += 1
            layer[5] = current
    elif status == "Downloading" and current is not None:
        layer[0] = current
    elif status == "Extracting" and current is not None:
        layer[2] = current
    if status == "Extracting":
        # a cached blob can still need unpacking: Already exists -> Extracting -> Pull complete
        layer[1] = False
    elif status in _LAYER_DONE_STATUSES:
        layer[1] = True


def pull_progress_text(progress: dict[str, list] | None) -> str | None:
    """'3 of 7 layers done, 1.2 GB downloaded', or None before Docker has listed any layer."""
    if not progress:
        return None
    layers = list(progress.values())
    done = sum(1 for layer in layers if layer[1])
    downloaded_gb = sum(layer[0] for layer in layers) / 1e9
    return f"{done} of {len(layers)} layers done, {downloaded_gb:.1f} GB downloaded"


def _pull_moved(progress: dict[str, list]) -> tuple[int, int]:
    """(bytes downloaded plus bytes extracted, steps): what the stall check compares across a window. Byte counters
    sum only byte counters of their own layer and phase; every other advance is a step."""
    return sum(layer[0] + layer[2] for layer in progress.values()), sum(layer[3] for layer in progress.values())


def _with_default_tag(driver: str) -> str:
    return driver if ":" in driver else f"{driver}:latest"


def _is_docker_not_found_error(exc: Exception) -> bool:
    if exc.__class__.__name__ in {"ImageNotFound", "NotFound"}:
        return True
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None) == 404


def _is_docker_container_restarting_error(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    message = str(exc).lower()
    is_restart_conflict = (
        "is restarting" in message
        and "wait until the container is running" in message
    )
    if status_code is not None:
        return status_code == 409 and is_restart_conflict
    return "409" in message and "conflict" in message and is_restart_conflict


def _is_docker_container_not_running_error(exc: Exception) -> bool:
    """Docker's 409 for an exec on a container that has stopped: `Container <id> is not running`
    (exec create) or `container is not running` (exec start); a restarting one is the other 409."""
    if _is_docker_container_restarting_error(exc):
        return False
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    message = str(exc).lower()
    is_not_running = "is not running" in message
    if status_code is not None:
        return status_code == 409 and is_not_running
    return "409" in message and "conflict" in message and is_not_running


def _is_transient_oci_exec_result(result: ContainerExecResult) -> bool:
    if result.exit_status == 0:
        return False

    message = f"{result.stdout}\n{result.stderr}".lower()
    if "oci runtime exec failed" not in message:
        return False

    return any(
        transient_marker in message
        for transient_marker in (
            "executing setns process caused",
            "cgroup.procs",
            "init.scope (deleted)",
        )
    )


def _format_exec_result_failure(result: ContainerExecResult) -> str:
    return (
        f"exit_status={result.exit_status}; "
        f"stderr={result.stderr}; stdout={result.stdout}"
    )


def _state_snapshot(info: dict, state: dict) -> ContainerStateSnapshot:
    exit_code = state.get("ExitCode")
    # DAH-7429: the keep-alive wrapper never ends by itself, its 0 is a stop's TERM: read it as the 143 a Sysbox pod left
    # before it was wrapped (container_gone_cause). Every other wrapped pod keeps the code Docker reports
    if (
        exit_code == 0
        and state.get("Status") in _CONTAINER_GONE_STATUSES
        and (info.get("HostConfig") or {}).get("Runtime") == "sysbox-runc"
        and (info.get("Config") or {}).get("Entrypoint") == shlex.split(START_COMMAND_WRAPPER_ENTRYPOINT)
    ):
        exit_code = 143
    restart_count = info.get("RestartCount")
    return ContainerStateSnapshot(
        status=state.get("Status"),
        running=bool(state.get("Running")),
        restarting=bool(state.get("Restarting")),
        exit_code=int(exit_code) if isinstance(exit_code, int) else None,
        restart_count=int(restart_count) if isinstance(restart_count, int) else 0,
        error=state.get("Error") or None,
        oom_killed=bool(state.get("OOMKilled")),
    )


def _format_container_state_detail(state: dict) -> str:
    fields = {
        "status": state.get("Status"),
        "running": state.get("Running"),
        "restarting": state.get("Restarting"),
        "paused": state.get("Paused"),
        "dead": state.get("Dead"),
        "exit_code": state.get("ExitCode"),
        "error": state.get("Error"),
    }
    return " ".join(f"{key}={value!r}" for key, value in fields.items())


def _retry_delay_for_exec_attempt(attempt: int) -> int | float | None:
    if attempt >= len(_DOCKER_EXEC_TRANSIENT_RETRY_DELAYS_SECONDS):
        return None
    return _DOCKER_EXEC_TRANSIENT_RETRY_DELAYS_SECONDS[attempt]


def _log_transient_exec_retry(
    *,
    spec: ContainerExecSpec,
    retry_reason: str,
    retry_error: str,
    attempt: int,
    delay_seconds: int | float,
) -> None:
    logger.warning(
        _m(
            "Docker SDK exec hit transient container state; retrying",
            extra=get_extra_info(
                {
                    "container_name": spec.container_name,
                    "attempt": attempt,
                    "retry_delay_seconds": delay_seconds,
                    "retry_reason": retry_reason,
                    "error": retry_error,
                }
            ),
        )
    )


def _build_docker_ssh_base_url(executor_info: ExecutorSSHInfo) -> str:
    return f"ssh://{executor_info.ssh_username}@{executor_info.address}:{executor_info.ssh_port}"


def _build_known_hosts_text(*, host: str, port: int, host_key: str) -> str:
    key = host_key.strip()
    entries = [f"{host} {key}"]
    if port != 22:
        entries.append(f"[{host}]:{port} {key}")
    return "\n".join(entries) + "\n"


def _validate_paramiko_known_hosts(known_hosts_path: Path) -> None:
    try:
        import paramiko

        host_keys = paramiko.HostKeys(str(known_hosts_path))
        if not host_keys:
            raise ValueError("no usable host keys loaded")
    except Exception as exc:
        raise RentalDockerConnectionError(
            _wrap_error_message(
                "Executor SSH host key is not usable by Docker SDK SSH",
                exc,
            )
        ) from exc


def _error_text(exc: BaseException) -> str:
    return str(exc) or exc.__class__.__name__


def _wrap_error_message(message: str, exc: Exception) -> str:
    return f"{message}: {_error_text(exc)}"
