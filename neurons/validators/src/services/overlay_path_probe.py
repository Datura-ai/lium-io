"""DAH-8578: does the cluster overlay connect between two pods of a RoCE segment? Log only.

`roce_link_probe` runs on the host network, but a renter's pod sits behind a Docker bridge. On GB10 hosts the
RDMA link measured 98 Gbit/s while no IP packet of a pod reached the other host, so WireGuard never connected.
This probe sends UDP the way the overlay does: from a bridge container to a port the other host publishes.
Nothing is written into the specs: the log shows how many hosts a gate would take out of the cluster listing.
"""

from __future__ import annotations

import asyncio
import logging
import re
import shlex

import asyncssh
from pydantic import BaseModel

from core.utils import _m, get_extra_info
from services.cluster_fabric import WIREGUARD_LISTEN_PORT
from services.const import PROBE_CONTAINER_NAME
from services.roce_link_probe import (
    PROBE_CONCURRENT_PAIRS,
    PROBE_IMAGE,
    PROBE_MINIMUM_BUDGET_SECONDS,
    _connected,
    budget_left_for_probe,
    roce_fabric_host_of,
    rounds_to_measure,
)
from services.task.models import JobResult

logger = logging.getLogger(__name__)

# The shared prefix keeps the container in LIUM_INFRA_CONTAINER_PREFIXES.
OVERLAY_PROBE_CONTAINER_NAME = f"{PROBE_CONTAINER_NAME}_overlay"
# Not the WireGuard port itself: a cluster rent refuses a host where a container holds it.
OVERLAY_PROBE_PORT = 18516
# Two rounds give each host two peers, which shows the host that fails. All pairs would not fit the cycle.
OVERLAY_PROBE_ROUNDS = 2
DATAGRAMS = 5
CONTAINER_LIFETIME_SECONDS = 30
COMMAND_TIMEOUT_SECONDS = 20

_ECHO_SERVER = f"""
import socket
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("0.0.0.0", {OVERLAY_PROBE_PORT}))
while True:
    data, sender = s.recvfrom(64)
    s.sendto(data, sender)
"""
_ECHO_CLIENT = f"""
import socket, sys
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("0.0.0.0", {OVERLAY_PROBE_PORT}))
s.settimeout(1)
replies = 0
for number in range({DATAGRAMS}):
    try:
        s.sendto(b"%d" % number, (sys.argv[1], {OVERLAY_PROBE_PORT}))
        s.recvfrom(64)
        replies += 1
    except OSError:
        pass
print("replies=%d" % replies)
"""
_REPLIES = re.compile(r"^replies=(\d+)$", re.MULTILINE)
_REMOVE_CONTAINER = f"docker rm -f {OVERLAY_PROBE_CONTAINER_NAME} >/dev/null 2>&1"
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


def _container_command(options: str, script: str, *arguments: str) -> str:
    # `--pull never`: the RoCE probe has just used this image, and a pull here would eat the cycle.
    return shlex.join(
        [
            *("docker", "run", "--rm", *options.split(), "--pull", "never"),
            *("--name", OVERLAY_PROBE_CONTAINER_NAME),
            *("-p", f"{OVERLAY_PROBE_PORT}:{OVERLAY_PROBE_PORT}/udp"),
            *("--entrypoint", "timeout", PROBE_IMAGE, str(CONTAINER_LIFETIME_SECONDS)),
            *("python3", "-c", script, *arguments),
        ]
    )


def replies_of(client_output: str) -> int | None:
    match = _REPLIES.search(client_output)
    return int(match.group(1)) if match else None


async def _overlay_port_state(ssh: asyncssh.SSHClientConnection) -> str:
    completed = await ssh.run(_OVERLAY_PORT_STATE, check=False, timeout=COMMAND_TIMEOUT_SECONDS)
    return str(completed.stdout or "").strip() or "unknown"


async def _probe_pair(server: JobResult, client: JobResult, server_address: str, pkey: asyncssh.SSHKey) -> OverlayPath:
    async with _connected(server.executor_info, pkey) as server_ssh, _connected(
        client.executor_info, pkey
    ) as client_ssh:
        server_overlay_port, client_overlay_port = await asyncio.gather(
            _overlay_port_state(server_ssh), _overlay_port_state(client_ssh)
        )
        try:
            started = await server_ssh.run(
                f"{_REMOVE_CONTAINER}; {_container_command('-d', _ECHO_SERVER)}",
                check=False,
                timeout=COMMAND_TIMEOUT_SECONDS,
            )
            completed = await client_ssh.run(
                f"{_REMOVE_CONTAINER}; {_container_command('', _ECHO_CLIENT, server_address)}",
                check=False,
                timeout=COMMAND_TIMEOUT_SECONDS,
            )
        finally:
            await asyncio.gather(
                *(
                    ssh.run(_REMOVE_CONTAINER, check=False, timeout=COMMAND_TIMEOUT_SECONDS)
                    for ssh in (server_ssh, client_ssh)
                ),
                return_exceptions=True,
            )
    return OverlayPath(
        replies=replies_of(str(completed.stdout or "")) if started.exit_status == 0 else None,
        server_overlay_port=server_overlay_port,
        client_overlay_port=client_overlay_port,
        error=f"{started.stderr or ''}{completed.stderr or ''}".strip()[:500],
    )


async def _probe_and_log_pair(server: JobResult, client: JobResult, pkey: asyncssh.SSHKey, log_extra: dict) -> None:
    server_host = roce_fabric_host_of(server)
    if server_host is None:
        return
    pair_extra = {
        **log_extra,
        "server_executor": server.executor_info.uuid,
        "client_executor": client.executor_info.uuid,
    }
    try:
        path = await _probe_pair(server, client, server_host.roce_address, pkey)
    except Exception as error:
        logger.warning(_m("Overlay path probe failed", extra=get_extra_info({**pair_extra, "error": str(error)})))
        return
    logger.info(_m("Overlay path probed", extra=get_extra_info({**pair_extra, **path.model_dump()})))


async def _probe_every_round(results: list[JobResult], pkey: asyncssh.SSHKey, log_extra: dict) -> None:
    concurrent_pairs = asyncio.Semaphore(PROBE_CONCURRENT_PAIRS)

    async def probe_within_the_limit(server: JobResult, client: JobResult) -> None:
        async with concurrent_pairs:
            await _probe_and_log_pair(server, client, pkey, log_extra)

    for pairs in rounds_to_measure(results)[:OVERLAY_PROBE_ROUNDS]:
        await asyncio.gather(*(probe_within_the_limit(server, client) for server, client in pairs))


async def probe_and_log(
    results: list[JobResult], decrypted_private_key: str, log_extra: dict, job_started_at: float
) -> None:
    """Probe the free RoCE hosts in the time the link sweeps left. An error never reaches the miner's job."""
    try:
        budget_seconds = budget_left_for_probe(job_started_at)
        if budget_seconds < PROBE_MINIMUM_BUDGET_SECONDS or not rounds_to_measure(results):
            return
        pkey = asyncssh.import_private_key(decrypted_private_key)
        await asyncio.wait_for(_probe_every_round(results, pkey, log_extra), timeout=budget_seconds)
    except Exception as error:
        logger.warning(_m("Overlay path probe stopped", extra=get_extra_info({**log_extra, "error": repr(error)})))
