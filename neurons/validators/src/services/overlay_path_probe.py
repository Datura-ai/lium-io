"""DAH-8578: does the cluster overlay connect between two pods of a RoCE segment?

`roce_link_probe` runs on the host network, but a renter's pod sits behind a Docker bridge. On GB10 hosts the
RDMA link measured 98 Gbit/s while no IP packet of a pod reached the other host, so WireGuard never connected.
This probe sends UDP the way the overlay does: from a bridge container to the WireGuard port the other host
publishes. It must be that port: providers open only UDP 51820 between their hosts, as our docs ask.
Both ends send, as two WireGuard peers do: on a host that takes only replies, the pod's own packets let the peer's in.
A pair whose overlay does not connect loses its measured link in the specs (DAH-8657): the backend sells a cluster only
on measured links. The last answer of each pair is kept: a cycle with no time for the probe does not put a silent pair
on sale again, and the pairs probed longest ago go first.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import shlex
import time
from collections import defaultdict

import asyncssh
from pydantic import BaseModel

from core.utils import _m, get_extra_info
from services.cluster_fabric import WIREGUARD_LISTEN_PORT
from services.const import PROBE_CONTAINER_NAME
from services.redis_service import RedisService, RedisWrites, create_started_at_key
from services.rental_docker_sdk import RENTAL_NETWORK_NAME
from services.roce_link_probe import (
    PROBE_CONCURRENT_PAIRS,
    PROBE_MINIMUM_BUDGET_SECONDS,
    SPEC_KEY as ROCE_MEASUREMENTS_KEY,
    _connected,
    budget_left_for_probe,
    probe_image_of,
    roce_fabric_host_of,
    rounds_to_measure,
)
from services.task.models import JobResult

logger = logging.getLogger(__name__)

# The shared prefix keeps the container in LIUM_INFRA_CONTAINER_PREFIXES.
OVERLAY_PROBE_CONTAINER_NAME = f"{PROBE_CONTAINER_NAME}_overlay"
# Three rounds give each host at least two peers, also in an odd segment, which shows the host that fails. All pairs would
# not fit the cycle.
OVERLAY_PROBE_ROUNDS = 3
DATAGRAMS = 5
CLIENT_LIFETIME_SECONDS = 15
COMMAND_TIMEOUT_SECONDS = 20
# The longest a renter's create waits if the lock is never released.
CREATE_LOCK_TTL_SECONDS = COMMAND_TIMEOUT_SECONDS + 15
# A slow Redis must not delay the start past the lock's TTL, nor hold a cancelled sweep.
REDIS_TIMEOUT_SECONDS = 5
# The client starts after two Redis calls and one command: a server that ends before it makes a good pair look silent.
SERVER_LIFETIME_SECONDS = COMMAND_TIMEOUT_SECONDS + 2 * REDIS_TIMEOUT_SECONDS + 5
# How long the last answer of a pair stands in for a probe. Three rounds a cycle reach 24 rounds in that time, so an
# answer does not end before the next probe of its pair.
REMEMBERED_ANSWER_SECONDS = 2 * 3600
# The time of the last probe gives the order of the rounds, so it must outlive one pass through every round.
REMEMBERED_PROBE_SECONDS = 24 * 3600

_ECHO_SERVER = f"""
import socket, sys
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("0.0.0.0", {WIREGUARD_LISTEN_PORT}))
s.settimeout(0.5)
while True:
    data, receiver = b"lium-peer", (sys.argv[1], {WIREGUARD_LISTEN_PORT})
    try:
        data, receiver = s.recvfrom(64)
    except OSError:
        pass
    try:
        s.sendto(data, receiver)
    except OSError:
        pass
"""
# The server's own packets can queue up before an echo, so each datagram is read for until its echo or one second.
_ECHO_CLIENT = f"""
import socket, sys, time
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("0.0.0.0", {WIREGUARD_LISTEN_PORT}))
replies = 0
for number in range({DATAGRAMS}):
    deadline = time.monotonic() + 1
    echoed = False
    try:
        s.sendto(b"lium-overlay-%d" % number, (sys.argv[1], {WIREGUARD_LISTEN_PORT}))
        while not echoed:
            s.settimeout(max(deadline - time.monotonic(), 0.001))
            echoed = s.recvfrom(64)[0].startswith(b"lium-overlay-")
    except OSError:
        pass
    replies += echoed
print("replies=%d" % replies)
"""
_REPLIES = re.compile(r"^replies=(\d+)$", re.MULTILINE)
REMOVE_CONTAINER = f"docker rm -f {OVERLAY_PROBE_CONTAINER_NAME} >/dev/null 2>&1"
# A cluster rent runs this before it checks that the port is free (docker_service). `docker rm` returns at once
# when another removal is in progress, so it waits until the container is gone, at most about 5 s.
REMOVE_CONTAINER_AND_WAIT = (
    f"for _ in $(seq 25); do {REMOVE_CONTAINER}; "
    f"docker container inspect {OVERLAY_PROBE_CONTAINER_NAME} >/dev/null 2>&1 || break; sleep 0.2; done"
)
# PID 1 is the host's: its table also lists a port that no container holds, such as a WireGuard of the provider.
_OVERLAY_PORT_STATE = (
    "[ /proc/1/root/ -ef / ] && echo unknown || "
    f"awk '$2 ~ /:{WIREGUARD_LISTEN_PORT:04X}$/ {{busy=1}} END {{print busy ? \"busy\" : \"free\"}}' "
    "/proc/1/net/udp /proc/1/net/udp6"
)


class OverlayPath(BaseModel):
    """What one pair showed. `replies` is None when a probe container did not run, which says nothing of the path."""

    replies: int | None
    server_overlay_port: str
    client_overlay_port: str
    error: str


class ProbedPair(BaseModel):
    server_uuid: str
    client_uuid: str
    path: OverlayPath

    @property
    def hosts(self) -> frozenset[str]:
        return frozenset((self.server_uuid, self.client_uuid))


class RememberedProbe(BaseModel):
    """The last probe of one pair. `replies` is its last answer, which a later probe that did not run leaves as it is."""

    replies: int | None
    replied_at_epoch_seconds: float
    probed_at_epoch_seconds: float

    def has_an_answer_at(self, epoch_seconds: float) -> bool:
        return (
            self.replies is not None and epoch_seconds - self.replied_at_epoch_seconds <= REMEMBERED_ANSWER_SECONDS
        )


def _container_command(probe_image: str, lifetime_seconds: int, options: str, script: str, *arguments: str) -> str:
    # `--pull never`: the RoCE probe has just used this image, and a pull here would eat the cycle.
    # A pod runs on a bridge made from the rental network, never on docker0, and a host's firewall can tell them apart.
    network = f"net=bridge; docker network inspect {RENTAL_NETWORK_NAME} >/dev/null 2>&1 && net={RENTAL_NETWORK_NAME}; "
    return network + f"docker run --rm {options} --network $net " + shlex.join(
        [
            *("--pull", "never"),
            *("--name", OVERLAY_PROBE_CONTAINER_NAME),
            *("-p", f"{WIREGUARD_LISTEN_PORT}:{WIREGUARD_LISTEN_PORT}/udp"),
            *("--entrypoint", "timeout", probe_image, str(lifetime_seconds)),
            *("python3", "-c", script, *arguments),
        ]
    )


def replies_of(client_output: str) -> int | None:
    match = _REPLIES.search(client_output)
    return int(match.group(1)) if match else None


async def _overlay_port_state(ssh: asyncssh.SSHClientConnection) -> str:
    # A round that raised can leave our own container on the port: not the host's fault.
    command = f"{REMOVE_CONTAINER_AND_WAIT}; {_OVERLAY_PORT_STATE}"
    completed = await ssh.run(command, check=False, timeout=COMMAND_TIMEOUT_SECONDS)
    return str(completed.stdout or "").strip() or "unknown"


async def _taken_by_a_renter(redis_service: RedisService, miner_hotkey: str, executor_uuid: str) -> bool:
    """A create that runs now, or one that began in the last 15 minutes: its pod is not in this cycle's rented list."""
    return (
        await redis_service.renting_in_progress(miner_hotkey, executor_uuid)
        or await redis_service.get(create_started_at_key(miner_hotkey, executor_uuid)) is not None
    )


async def _start(
    ssh: asyncssh.SSHClientConnection, executor_uuid: str, command: str, redis_service: RedisService, miner_hotkey: str
) -> asyncssh.SSHCompletedProcess | None:
    """Run a probe container, unless a renter took the host: a cluster pod needs the same port.

    A renter's create holds the same lock, so none can begin between the check and the start. One that waited
    for the lock removes the probe container itself.
    """
    lock = redis_service.executor_create_lock(executor_uuid, ttl_seconds=CREATE_LOCK_TTL_SECONDS)
    async with asyncio.timeout(REDIS_TIMEOUT_SECONDS):
        if not await lock.acquire(blocking=False):
            return None
    try:
        async with asyncio.timeout(REDIS_TIMEOUT_SECONDS):
            if await _taken_by_a_renter(redis_service, miner_hotkey, executor_uuid):
                return None
        # `timeout` of `run` begins only when the channel is open, and the lock's TTL runs from the start.
        async with asyncio.timeout(COMMAND_TIMEOUT_SECONDS):
            return await ssh.run(f"{REMOVE_CONTAINER}; {command}", check=False, timeout=COMMAND_TIMEOUT_SECONDS)
    finally:
        with contextlib.suppress(Exception):  # the lock ends at its TTL
            async with asyncio.timeout(REDIS_TIMEOUT_SECONDS):
                await lock.release()


async def _probe_pair(
    server: JobResult,
    client: JobResult,
    server_address: str,
    client_address: str,
    pkey: asyncssh.SSHKey,
    redis_service: RedisService,
    miner_hotkey: str,
) -> OverlayPath:
    async with _connected(server.executor_info, pkey) as server_ssh, _connected(
        client.executor_info, pkey
    ) as client_ssh:
        server_port, client_port = await asyncio.gather(
            _overlay_port_state(server_ssh), _overlay_port_state(client_ssh)
        )
        path = OverlayPath(
            replies=None, server_overlay_port=server_port, client_overlay_port=client_port, error=""
        )
        if "busy" in (server_port, client_port):
            return path
        started = await _start(
            server_ssh,
            server.executor_info.uuid,
            _container_command(probe_image_of(server), SERVER_LIFETIME_SECONDS, "-d", _ECHO_SERVER, client_address),
            redis_service,
            miner_hotkey,
        )
        if started is None:
            return path
        if started.exit_status != 0:
            return path.model_copy(update={"error": str(started.stderr or "").strip()[:500]})
        completed = await _start(
            client_ssh,
            client.executor_info.uuid,
            _container_command(probe_image_of(client), CLIENT_LIFETIME_SECONDS, "", _ECHO_CLIENT, server_address),
            redis_service,
            miner_hotkey,
        )
        # Not in a `finally`: a cancelled sweep must return at once, and `timeout` ends both containers anyway.
        await server_ssh.run(REMOVE_CONTAINER, check=False, timeout=COMMAND_TIMEOUT_SECONDS)
    if completed is None:
        return path
    return path.model_copy(
        update={
            "replies": replies_of(str(completed.stdout or "")),
            "error": str(completed.stderr or "").strip()[:500],
        }
    )


def _has_a_measured_rdma_link(server: JobResult, client: JobResult) -> bool:
    """The backend sells a pair as a cluster only on a measured link, so the overlay of any other pair is no matter."""
    return any(
        entry.get("peer_executor_uuid") == client.executor_info.uuid and entry.get("gigabits_per_second") is not None
        for entry in (server.spec or {}).get(ROCE_MEASUREMENTS_KEY) or []
    )


async def _probe_and_log_pair(
    server: JobResult,
    client: JobResult,
    pkey: asyncssh.SSHKey,
    log_extra: dict,
    redis_service: RedisService,
    miner_hotkey: str,
    paths: list[ProbedPair],
) -> None:
    server_host, client_host = roce_fabric_host_of(server), roce_fabric_host_of(client)
    if server_host is None or client_host is None or not _has_a_measured_rdma_link(server, client):
        return
    pair_extra = {
        **log_extra,
        "server_executor": server.executor_info.uuid,
        "client_executor": client.executor_info.uuid,
    }
    try:
        path = await _probe_pair(
            server, client, server_host.roce_address, client_host.roce_address, pkey, redis_service, miner_hotkey
        )
        taken = False
        if path.replies == 0 or "busy" in (path.server_overlay_port, path.client_overlay_port):
            # A renter who came after the cycle began holds the port, and their create removes the echo server.
            async with asyncio.timeout(REDIS_TIMEOUT_SECONDS):
                taken = await _taken_by_a_renter(
                    redis_service, miner_hotkey, server.executor_info.uuid
                ) or await _taken_by_a_renter(redis_service, miner_hotkey, client.executor_info.uuid)
    except Exception as error:
        logger.warning(_m("Overlay path probe failed", extra=get_extra_info({**pair_extra, "error": str(error)})))
        # Kept as a probe with no answer: a pair that fails every time must not hold its round first in the order.
        path = OverlayPath(replies=None, server_overlay_port="unknown", client_overlay_port="unknown", error="")
        paths.append(
            ProbedPair(server_uuid=server.executor_info.uuid, client_uuid=client.executor_info.uuid, path=path)
        )
        return
    if not taken:
        paths.append(
            ProbedPair(server_uuid=server.executor_info.uuid, client_uuid=client.executor_info.uuid, path=path)
        )
    logger.info(
        _m("Overlay path probed", extra=get_extra_info({**pair_extra, **path.model_dump(), "taken_by_a_renter": taken}))
    )


def _drop_links_without_an_overlay(
    results: list[JobResult],
    paths: list[ProbedPair],
    silent_before: list[frozenset[str]],
    answered_before: set[str],
) -> list[str]:
    """No measured link for a pair without a reply, nor for any pair of a host whose overlay port is held, or that got no
    reply at all from two or more peers of which one answered another host. Returns those hosts. A probe that did not run
    changes nothing. `silent_before` are the pairs whose last answer was no reply: each loses only its own link. A host
    of `answered_before` got a reply in its last probe of some pair, so its silent pairs do not take its other links."""
    silent_pairs = [{pair.server_uuid, pair.client_uuid} for pair in paths if pair.path.replies == 0]
    answered = {host for pair in paths if pair.path.replies for host in (pair.server_uuid, pair.client_uuid)}
    silent_peers: dict[str, set[str]] = defaultdict(set)
    for server_uuid, client_uuid in silent_pairs:
        silent_peers[server_uuid].add(client_uuid)
        silent_peers[client_uuid].add(server_uuid)
    # A peer that answered nobody may be the one that fails: only a peer that answered another host puts it on this host.
    cut_off = {
        host
        for host, peers in silent_peers.items()
        if len(peers) > 1 and host not in answered | answered_before and peers & answered
    }
    cut_off |= {pair.server_uuid for pair in paths if pair.path.server_overlay_port == "busy"}
    cut_off |= {pair.client_uuid for pair in paths if pair.path.client_overlay_port == "busy"}
    for result in results:
        for link in (result.spec or {}).get(ROCE_MEASUREMENTS_KEY) or []:
            pair = {result.executor_info.uuid, link.get("peer_executor_uuid")}
            if pair in silent_pairs or pair in silent_before or pair & cut_off:
                link["gigabits_per_second"] = None
    return sorted(cut_off)


def _remembered_probe_key(miner_hotkey: str, hosts: frozenset[str]) -> str:
    return f"overlay_path_probe:{miner_hotkey}:" + "|".join(sorted(hosts))


def _remembered_probe_of(stored: bytes | None) -> RememberedProbe | None:
    try:
        return RememberedProbe.model_validate_json(stored) if stored else None
    except ValueError:
        return None


async def _remembered_probes(
    results: list[JobResult], redis_service: RedisService, miner_hotkey: str
) -> dict[frozenset[str], RememberedProbe]:
    """The last probe of each free pair. Without Redis it raises, and the cycle changes no link: a probe that then did
    not run would write over a kept answer."""
    pairs = [
        frozenset((server.executor_info.uuid, client.executor_info.uuid))
        for pairs_of_round in rounds_to_measure(results)
        for server, client in pairs_of_round
    ]
    async with asyncio.timeout(REDIS_TIMEOUT_SECONDS):
        stored = await redis_service.mget([_remembered_probe_key(miner_hotkey, hosts) for hosts in pairs])
    remembered = {hosts: _remembered_probe_of(value) for hosts, value in zip(pairs, stored)}
    return {hosts: probe for hosts, probe in remembered.items() if probe is not None}


async def _remember(
    paths: list[ProbedPair],
    remembered: dict[frozenset[str], RememberedProbe],
    redis_service: RedisService,
    miner_hotkey: str,
    log_extra: dict,
) -> None:
    now = time.time()
    writes = RedisWrites()
    for pair in paths:
        before = remembered.get(pair.hosts)
        if before and pair.path.replies is None:
            probe = before.model_copy(update={"probed_at_epoch_seconds": now})
        else:
            probe = RememberedProbe(
                replies=pair.path.replies, replied_at_epoch_seconds=now, probed_at_epoch_seconds=now
            )
        writes.set(
            _remembered_probe_key(miner_hotkey, pair.hosts), probe.model_dump_json(), ex=REMEMBERED_PROBE_SECONDS
        )
    if not len(writes):
        return
    try:
        async with asyncio.timeout(REDIS_TIMEOUT_SECONDS):
            await redis_service.write_atomically(writes)
    except Exception as error:
        logger.warning(_m("Overlay path probes not kept", extra=get_extra_info({**log_extra, "error": repr(error)})))


def _rounds_probed_longest_ago_first(
    results: list[JobResult], remembered: dict[frozenset[str], RememberedProbe]
) -> list[list[tuple[JobResult, JobResult]]]:
    def oldest_probe_epoch_seconds(pairs: list[tuple[JobResult, JobResult]]) -> float:
        # A round with no pair to sell has nothing to probe: it goes last.
        return min(
            (
                probe.probed_at_epoch_seconds
                if (probe := remembered.get(frozenset((server.executor_info.uuid, client.executor_info.uuid))))
                else 0.0
                for server, client in pairs
                if _has_a_measured_rdma_link(server, client)
            ),
            default=float("inf"),
        )

    return sorted(rounds_to_measure(results), key=oldest_probe_epoch_seconds)


async def _probe_every_round(
    results: list[JobResult],
    pkey: asyncssh.SSHKey,
    log_extra: dict,
    redis_service: RedisService,
    miner_hotkey: str,
    paths: list[ProbedPair],
    remembered: dict[frozenset[str], RememberedProbe],
) -> None:
    concurrent_pairs = asyncio.Semaphore(PROBE_CONCURRENT_PAIRS)

    async def probe_within_the_limit(server: JobResult, client: JobResult) -> None:
        async with concurrent_pairs:
            await _probe_and_log_pair(server, client, pkey, log_extra, redis_service, miner_hotkey, paths)

    for pairs in _rounds_probed_longest_ago_first(results, remembered)[:OVERLAY_PROBE_ROUNDS]:
        await asyncio.gather(*(probe_within_the_limit(server, client) for server, client in pairs))


async def probe_and_log(
    results: list[JobResult],
    decrypted_private_key: str,
    log_extra: dict,
    job_started_at: float,
    redis_service: RedisService,
    miner_hotkey: str,
) -> None:
    """Probe the free RoCE hosts in the time the link sweeps left. An error never reaches the miner's job."""
    paths: list[ProbedPair] = []
    remembered: dict[frozenset[str], RememberedProbe] = {}
    try:
        if not rounds_to_measure(results):
            return
        remembered = await _remembered_probes(results, redis_service, miner_hotkey)
        budget_seconds = budget_left_for_probe(job_started_at)
        if budget_seconds >= PROBE_MINIMUM_BUDGET_SECONDS:
            pkey = asyncssh.import_private_key(decrypted_private_key)
            await asyncio.wait_for(
                _probe_every_round(results, pkey, log_extra, redis_service, miner_hotkey, paths, remembered),
                timeout=budget_seconds,
            )
    except Exception as error:
        logger.warning(_m("Overlay path probe stopped", extra=get_extra_info({**log_extra, "error": repr(error)})))
    await _remember(paths, remembered, redis_service, miner_hotkey, log_extra)
    answered_now = {pair.hosts for pair in paths if pair.path.replies is not None}
    now = time.time()
    answers_before = {
        hosts: probe.replies
        for hosts, probe in remembered.items()
        if probe.has_an_answer_at(now) and hosts not in answered_now
    }
    silent_before = [hosts for hosts, replies in answers_before.items() if not replies]
    answered_before = {host for hosts, replies in answers_before.items() if replies for host in hosts}
    if cut_off := _drop_links_without_an_overlay(results, paths, silent_before, answered_before):
        logger.warning(_m("Hosts without a cluster overlay", extra=get_extra_info({**log_extra, "executors": cut_off})))
