"""Restart the executor container only when its own API does not answer (DAH-7125, DAH-5182 phase 2).

This replaces the Docker healthcheck plus willfarrell/autoheal. A Docker healthcheck runs through `docker exec`. When
a renter's writes saturate the host disk, exec cannot start ("timed out starting health check") while the node API
still answers in milliseconds. The container then went unhealthy and autoheal restarted it once Docker recovered,
killing sshd and the validator's SSH session.

The watcher runs in the monitor container. The probe is a plain HTTP request to the executor's address, with no exec,
no inspect and no write. Docker is asked only after a probe fails, to confirm which container and address to probe.
A Docker that does not answer is "unknown" and never counts toward a restart. A restart needs FAILURES_BEFORE_RESTART
counted failures past the container's start period, as the healthcheck did (~2.5 min). Only one restart runs at a time,
and the node is probed once more right before acting, so an API that recovered meanwhile is never restarted.

A failed probe counts only after this monitor has seen the API answer since the container's current start (Docker's
State.StartedAt). A path that never answered proves nothing about the API: a host firewall or network that blocks the
monitor from the executor's address while the validator reaches the node restarted a live executor every hour, killing
its rentals (node 8e3437c7, 27-29 Nov). Any restart (this watcher's, acknowledged by Docker or not, the restart policy's
or the provider's) moves StartedAt past the last answer, so a restart that did not bring the API back is never repeated.

Only a probe that got a connection and no answer counts. A connection that was never established is the path's, not
the API's: it resets the count, so an intermittent path that answered once never adds up to a restart (node 8aa3ceb8,
29 Nov). An executor that stopped listening has exited its container, which is the restart policy's.
"""

import socket
import threading
import time
import urllib.parse
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from services.dial import trusted_socket

EXECUTOR_SERVICE_LABEL = "com.docker.compose.service=executor"
PROJECT_LABEL = "com.docker.compose.project"

PROBE_INTERVAL_S = 30
PROBE_TIMEOUT_S = 10
FAILURES_BEFORE_RESTART = 5
START_PERIOD_S = 120
RESTART_STOP_TIMEOUT_S = 30

ALIVE = "alive"
DOWN = "down"
AUTOHEAL_SERVICE_LABEL = "com.docker.compose.service=autoheal"

# the connection was never established (refused, reset or timed out): that is the path between the two containers,
# not the API, so it never counts toward a restart
UNREACHABLE = "unreachable"


def probe_http(url: str, timeout: float = PROBE_TIMEOUT_S) -> str:
    """ALIVE when the API answers at all (an error status is still an answer). DOWN when it took the connection and
    never answered. UNREACHABLE when the connection was never established. A plain socket, so no environment proxy
    can answer for the executor."""
    parts = urllib.parse.urlsplit(url)
    try:
        sock = trusted_socket((parts.hostname, parts.port), timeout)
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
    )


class ExecutorApiWatcher:
    def __init__(
        self,
        client,
        port: int,
        probe: Callable[[str], str] = probe_http,
        wall_clock: Callable[[], float] = time.time,
        spawn: Callable[[Callable[[], None]], None] = lambda run: threading.Thread(target=run, daemon=True).start(),
        report: Callable[[str, str], None] = lambda event, reason: None,
        own_container: str | None = None,
    ):
        self.client = client
        self.port = port
        self.probe = probe
        self.wall_clock = wall_clock
        self.spawn = spawn
        self.report = report
        self.own_container = own_container or socket.gethostname()
        self.project: str | None = None
        self.target: Target | None = None
        self.failures = 0
        self.last_answer_at = 0.0  # wall clock of the API's last answer to this monitor
        self.restarting = False
        self.legacy_autoheal_gone = False
        self.answers = 0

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
        self.failures = 0
        self.last_answer_at = self.wall_clock()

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
            # an intermittent path: failures hours apart, between answers, must never add up to a restart
            self.failures = 0
            return None
        if not current.running or self.wall_clock() - current.started_at < START_PERIOD_S:
            # a stopped container is the restart policy's (and the stale-task recovery's); a young one is starting
            self.failures = 0
            return None
        self.failures += 1
        # an answer before the current start belongs to an earlier run: it says nothing about this one
        answered = self.last_answer_at > current.started_at
        if self.failures == FAILURES_BEFORE_RESTART and not answered:
            withheld = f"{current.name}: {self._url(current)} has not answered this monitor since the container started"
            self.report("executor_api_restart_withheld", withheld)
        if self.failures < FAILURES_BEFORE_RESTART or self.restarting or not answered:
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
            if self.answers != decided_at or self.probe(self._url(target)) != DOWN:
                self.report("executor_api_restart_skipped", f"{target.name}: the API answered again")
                return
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
    watcher = ExecutorApiWatcher(client, port, report=report, **watcher_args)
    while True:
        started = monotonic()
        try:
            watcher.tick()
        except Exception as ex:
            report("executor_api_watch_error", str(ex))
        # a probe every PROBE_INTERVAL_S from the start of the last one: a probe timeout must not stretch the
        # interval, or five failures take far past ~2.5 min (review 6058311232)
        sleep(max(0.0, started + PROBE_INTERVAL_S - monotonic()))
