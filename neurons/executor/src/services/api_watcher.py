"""Restart the executor container only when its own API does not answer (DAH-7125, DAH-5182 phase 2).

This replaces the Docker healthcheck plus willfarrell/autoheal. A Docker healthcheck runs through `docker exec`. When
a renter's writes saturate the host disk, exec cannot start ("timed out starting health check") while the node API
still answers in milliseconds. The container then went unhealthy and autoheal restarted it once Docker recovered,
killing sshd and the validator's SSH session.

The watcher runs in the monitor container. The probe is a plain HTTP request to the executor's address, with no exec,
no inspect and no write. Docker is asked only after a probe fails, to confirm which container and address to probe.
A Docker that does not answer is "unknown" and never counts toward a restart. A restart needs FAILURES_BEFORE_RESTART
counted failures past the container's start period, as the healthcheck did (~2.5 min). Only one restart runs at a time,
the next one waits out an exponential backoff, and the node is probed once more right before acting, so an API that
recovered meanwhile is never restarted.

The compose healthcheck is back, as evidence only (no autoheal): it probes the API on the loopback from inside the
container, so a firewall on the path cannot fail it. A refused port counts only when it says unhealthy. A stalled exec
can mark a live executor unhealthy, but that API still answers here, so the stall never restarts it.
"""

import socket
import threading
import time
import urllib.parse
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

EXECUTOR_SERVICE_LABEL = "com.docker.compose.service=executor"
PROJECT_LABEL = "com.docker.compose.project"

PROBE_INTERVAL_S = 30
PROBE_TIMEOUT_S = 10
FAILURES_BEFORE_RESTART = 5
START_PERIOD_S = 120
BACKOFF_FIRST_S = 300
BACKOFF_MAX_S = 3600
RESTART_STOP_TIMEOUT_S = 30

ALIVE = "alive"
DOWN = "down"
# the connection never got through: the path between the two containers, not the API
UNREACHABLE = "unreachable"
# refused: nothing listens, or a firewall on the path rejects (a TCP reset or ICMP port-unreachable looks the same)
REFUSED = "refused"
AUTOHEAL_SERVICE_LABEL = "com.docker.compose.service=autoheal"

def probe_http(url: str, timeout: float = PROBE_TIMEOUT_S) -> str:
    """ALIVE when the API answers at all (an error status is still an answer). DOWN when it took the connection and
    never answered (a hung API): the handshake reached the executor's own kernel. REFUSED says nothing listens or the
    path rejects; the watcher asks Docker which one it is (ExecutorApiWatcher._down). UNREACHABLE when the
    connection never got through: a host firewall that drops container-to-container traffic (29 Nov 2026, node
    8aa3ceb8: restarted every few minutes while the validator reached it) looks like that, never like a dead API.
    A plain socket, so no environment proxy can answer for the executor."""
    parts = urllib.parse.urlsplit(url)
    try:
        sock = socket.create_connection((parts.hostname, parts.port), timeout=timeout)
    except ConnectionRefusedError:
        return REFUSED
    except OSError:
        return UNREACHABLE
    with sock:
        try:
            sock.sendall(f"GET {parts.path or '/'} HTTP/1.0\r\nHost: {parts.netloc}\r\n\r\n".encode())
            return ALIVE if sock.recv(1) else DOWN
        except OSError:
            return DOWN


@dataclass(frozen=True)
class Target:
    container_id: str
    name: str
    ip: str
    running: bool
    started_at: float  # epoch seconds of State.StartedAt
    unhealthy: bool = False  # the container's own healthcheck says so, where it has one
    has_healthcheck: bool = False  # a stack started before the compose healthcheck has none


def _epoch(started_at: str) -> float:
    # Docker writes nanoseconds and a Z; fromisoformat takes at most microseconds
    head, _, fraction = started_at.rstrip("Z").partition(".")
    return datetime.fromisoformat(f"{head}.{(fraction or '0')[:6]}+00:00").timestamp()


def target_of(container, project: str | None) -> Target | None:
    attrs = container.attrs
    networks = attrs.get("NetworkSettings", {}).get("Networks") or {}
    # the stack's own network first: the monitor is on it too
    ordered = [networks[name] for name in networks if name == f"{project}_default"] + list(networks.values())
    ip = next((net.get("IPAddress") for net in ordered if net.get("IPAddress")), "")
    state = attrs.get("State", {})
    if not ip:
        return None
    return Target(
        container_id=container.id,
        name=container.name,
        ip=ip,
        running=state.get("Status") == "running",
        started_at=_epoch(state.get("StartedAt") or "1970-01-01T00:00:00Z"),
        unhealthy=(state.get("Health") or {}).get("Status") == "unhealthy",
        has_healthcheck=bool(state.get("Health")),
    )


class ExecutorApiWatcher:
    def __init__(
        self,
        client,
        port: int,
        probe: Callable[[str], str] = probe_http,
        wall_clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
        spawn: Callable[[Callable[[], None]], None] = lambda run: threading.Thread(target=run, daemon=True).start(),
        report: Callable[[str, str], None] = lambda event, reason: None,
        own_container: str | None = None,
    ):
        self.client = client
        self.port = port
        self.probe = probe
        self.wall_clock = wall_clock
        self.monotonic = monotonic
        self.spawn = spawn
        self.report = report
        self.own_container = own_container or socket.gethostname()
        self.project: str | None = None
        self.target: Target | None = None
        self.failures = 0
        self.backoff = BACKOFF_FIRST_S
        self.next_restart_at = 0.0
        self.restarting = False
        self.legacy_autoheal_gone = False
        self.answers = 0
        self.path_reported = False

    def _url(self, target: Target) -> str:
        return f"http://{target.ip}:{self.port}/version"

    def _resolve(self) -> Target | None:
        """The executor of this monitor's own stack, from Docker; None when Docker does not answer or has none."""
        try:
            if self.project is None:
                self.project = self.client.containers.get(self.own_container).labels.get(PROJECT_LABEL)
            if not self.project:
                return None  # without its own stack it could pick a neighbour's executor
            labels = [EXECUTOR_SERVICE_LABEL, f"{PROJECT_LABEL}={self.project}"]
            for container in self.client.containers.list(all=True, filters={"label": labels}):
                target = target_of(container, self.project)
                if target is not None:
                    return target
        except Exception:
            return None
        return None

    def _remove_legacy_autoheal(self) -> None:
        """The autoheal service left the compose file, but compose keeps its container; this stack's own is removed
        here, tick after tick until it is gone, never a neighbour's. It is harmless meanwhile: no executor carries
        its label any more."""
        if self.legacy_autoheal_gone or not self.project:
            return
        try:
            labels = [AUTOHEAL_SERVICE_LABEL, f"{PROJECT_LABEL}={self.project}"]
            for container in self.client.containers.list(all=True, filters={"label": labels}):
                container.remove(force=True)
                self.report("legacy_autoheal_removed", container.name)
            self.legacy_autoheal_gone = True
        except Exception:
            pass  # Docker busy or the removal failed: the next tick tries again

    def _healthy(self) -> None:
        self.answers += 1  # a restart decided before this answer is void
        self.path_reported = False
        self.failures = 0
        self.backoff = BACKOFF_FIRST_S
        self.next_restart_at = 0.0

    @staticmethod
    def _down(result: str, target: Target) -> bool:
        """A refused connect from a running container is the path's: run.sh runs the executor in the foreground, so an
        executor that stopped listening has exited its container. It counts only when the container's own healthcheck
        agrees, evidence that does not go through the path."""
        return result == DOWN or (result == REFUSED and target.unhealthy)

    def _report_path_once(self, event: str, reason: str) -> None:
        if not self.path_reported:
            self.path_reported = True
            self.report(event, reason)

    def tick(self) -> str | None:
        """One probe. Returns "restart" when it started a restart, else None."""
        if self.target is None:
            self.target = self._resolve()
            if self.target is None:
                return None  # unknown: nothing to probe yet
        self._remove_legacy_autoheal()
        result = self.probe(self._url(self.target))
        if result == ALIVE:
            self._healthy()
            return None
        # the address can be stale (a restart or recreate moves it): confirm it before counting a failure
        current = self._resolve()
        if current is None:
            return None  # Docker does not answer: unknown, not a failure of the API
        if (current.container_id, current.ip) != (self.target.container_id, self.target.ip):
            self.target = current
            self.failures = 0
            return None
        self.target = current
        if result == UNREACHABLE:
            # the validator reaches the executor on its published port, not this path: never a restart, and it breaks
            # the run, so DOWNs hours apart on a lossy path never add up to five (review 4732096169)
            self.failures = 0
            address = f"{current.name}: {current.ip}:{self.port}"
            self._report_path_once("executor_api_probe_unreachable", f"{address} not reachable")
            return None
        if not current.running or self.wall_clock() - current.started_at < START_PERIOD_S:
            # a stopped container is the restart policy's (and the stale-task recovery's); a young one is starting
            self.failures = 0
            return None
        if not self._down(result, current):
            # the executor is up and healthy by Docker's own account while its port refuses: never a restart. A stack
            # from before the compose healthcheck has no account to give: no restart either, until it is recreated
            self.failures = 0
            address = f"{current.name}: {current.ip}:{self.port}"
            if current.has_healthcheck:
                self._report_path_once("executor_api_probe_refused_executor_up", f"{address} refused")
            else:
                self._report_path_once("executor_api_probe_refused_no_healthcheck", f"{address} refused")
            return None
        self.failures += 1
        if self.failures < FAILURES_BEFORE_RESTART or self.restarting or self.monotonic() < self.next_restart_at:
            return None
        # the worker's own probe right before it calls Docker is the last look: a second one here only cost another
        # probe timeout before the restart (review 6058311232)
        self.restarting = True
        decided_at = self.answers
        self.spawn(lambda: self._restart(current, decided_at))
        return "restart"

    def _restart(self, target: Target, decided_at: int) -> None:
        try:
            container = self.client.containers.get(target.container_id)
            # the worker can run long after the decision (a slow Docker): an answer seen since, or one now, voids it
            now = target_of(container, self.project) or target
            if self.answers != decided_at or not self._down(self.probe(self._url(target)), now):
                self.report("executor_api_restart_skipped", f"{target.name}: the API answered again or was unreachable")
                return
            # the backoff paces restarts that happen: a skipped one restarted nothing, so the next one is not delayed
            self.next_restart_at = self.monotonic() + self.backoff
            self.backoff = min(self.backoff * 2, BACKOFF_MAX_S)
            container.restart(timeout=RESTART_STOP_TIMEOUT_S)
            self.report("executor_api_restart", f"{target.name}: API did not answer for {self.failures} probes")
        except Exception as ex:
            self.report("executor_api_restart_failed", f"{target.name}: {ex}")
        finally:
            self.restarting = False
            self.failures = 0
            self.target = None  # the restart can move the address


def watch_executor_api_forever(
    client,
    port: int,
    report: Callable[[str, str], None],
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
    **watcher_args,
) -> None:
    watcher = ExecutorApiWatcher(client, port, report=report, monotonic=monotonic, **watcher_args)
    while True:
        started = monotonic()
        try:
            watcher.tick()
        except Exception as ex:
            report("executor_api_watch_error", str(ex))
        # a probe every PROBE_INTERVAL_S from the start of the last one: a probe timeout must not stretch the
        # interval, or five failures take far past ~2.5 min (review 6058311232)
        sleep(max(0.0, started + PROBE_INTERVAL_S - monotonic()))
