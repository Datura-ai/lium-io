"""DAH-8578: does the cluster overlay connect between two pods of a RoCE segment? Log only.

`roce_link_probe` runs on the host network, but a renter's pod sits behind a Docker bridge. On GB10 hosts the
RDMA link measured 98 Gbit/s while no IP packet of a pod reached the other host, so WireGuard never connected.
This probe sends UDP the way the overlay does: from a bridge container to the WireGuard port the other host
publishes. It must be that port: providers open only UDP 51820 between their hosts, as our docs ask.
Nothing is written into the specs: the log shows how many hosts a gate would take out of the cluster listing.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import shlex

import asyncssh
from pydantic import BaseModel

from core.utils import _m, get_extra_info
from services.cluster_fabric import WIREGUARD_LISTEN_PORT
from services.const import PROBE_CONTAINER_NAME
from services.redis_service import RedisService, create_started_at_key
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
# Two rounds give each host two peers, which shows the host that fails. All pairs would not fit the cycle.
OVERLAY_PROBE_ROUNDS = 2
DATAGRAMS = 5
CONTAINER_LIFETIME_SECONDS = 15
COMMAND_TIMEOUT_SECONDS = 20
# The longest a renter's create waits if the lock is never released.
CREATE_LOCK_TTL_SECONDS = COMMAND_TIMEOUT_SECONDS + 15
# A slow Redis must not delay the start past the lock's TTL, nor hold a cancelled sweep.
REDIS_TIMEOUT_SECONDS = 5

_ECHO_SERVER = f"""
import socket
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("0.0.0.0", {WIREGUARD_LISTEN_PORT}))
while True:
    data, sender = s.recvfrom(64)
    s.sendto(data, sender)
"""
_ECHO_CLIENT = f"""
import socket, sys
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("0.0.0.0", {WIREGUARD_LISTEN_PORT}))
s.settimeout(1)
replies = 0
for number in range({DATAGRAMS}):
    try:
        s.sendto(b"lium-overlay-%d" % number, (sys.argv[1], {WIREGUARD_LISTEN_PORT}))
        replies += s.recvfrom(64)[0].startswith(b"lium-overlay-")
    except OSError:
        pass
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


def _container_command(probe_image: str, options: str, script: str, *arguments: str) -> str:
    # `--pull never`: the RoCE probe has just used this image, and a pull here would eat the cycle.
    return shlex.join(
        [
            *("docker", "run", "--rm", *options.split(), "--pull", "never"),
            *("--name", OVERLAY_PROBE_CONTAINER_NAME),
            *("-p", f"{WIREGUARD_LISTEN_PORT}:{WIREGUARD_LISTEN_PORT}/udp"),
            *("--entrypoint", "timeout", probe_image, str(CONTAINER_LIFETIME_SECONDS)),
            *("python3", "-c", script, *arguments),
        ]
    )


def replies_of(client_output: str) -> int | None:
    match = _REPLIES.search(client_output)
    return int(match.group(1)) if match else None


async def _overlay_port_state(ssh: asyncssh.SSHClientConnection) -> str:
    completed = await ssh.run(_OVERLAY_PORT_STATE, check=False, timeout=COMMAND_TIMEOUT_SECONDS)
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
            _container_command(probe_image_of(server), "-d", _ECHO_SERVER),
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
            _container_command(probe_image_of(client), "", _ECHO_CLIENT, server_address),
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
) -> None:
    server_host = roce_fabric_host_of(server)
    if server_host is None or not _has_a_measured_rdma_link(server, client):
        return
    pair_extra = {
        **log_extra,
        "server_executor": server.executor_info.uuid,
        "client_executor": client.executor_info.uuid,
    }
    try:
        path = await _probe_pair(server, client, server_host.roce_address, pkey, redis_service, miner_hotkey)
    except Exception as error:
        logger.warning(_m("Overlay path probe failed", extra=get_extra_info({**pair_extra, "error": str(error)})))
        return
    logger.info(_m("Overlay path probed", extra=get_extra_info({**pair_extra, **path.model_dump()})))


async def _probe_every_round(
    results: list[JobResult],
    pkey: asyncssh.SSHKey,
    log_extra: dict,
    redis_service: RedisService,
    miner_hotkey: str,
) -> None:
    concurrent_pairs = asyncio.Semaphore(PROBE_CONCURRENT_PAIRS)

    async def probe_within_the_limit(server: JobResult, client: JobResult) -> None:
        async with concurrent_pairs:
            await _probe_and_log_pair(server, client, pkey, log_extra, redis_service, miner_hotkey)

    for pairs in rounds_to_measure(results)[:OVERLAY_PROBE_ROUNDS]:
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
    try:
        budget_seconds = budget_left_for_probe(job_started_at)
        if budget_seconds < PROBE_MINIMUM_BUDGET_SECONDS or not rounds_to_measure(results):
            return
        pkey = asyncssh.import_private_key(decrypted_private_key)
        await asyncio.wait_for(
            _probe_every_round(results, pkey, log_extra, redis_service, miner_hotkey), timeout=budget_seconds
        )
    except Exception as error:
        logger.warning(_m("Overlay path probe stopped", extra=get_extra_info({**log_extra, "error": repr(error)})))
