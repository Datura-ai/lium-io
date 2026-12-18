"""DAH-2667: measure a RoCE fabric instead of inferring it.

A RoCE fabric has no subnet manager, so the fleet can only infer one: same miner, same IPv4
segment, one address per host. That is evidence, not proof — a switch without lossless queueing
(PFC/ECN) carries no RDMA at all, and NCCL then falls back to TCP over the cluster overlay while
every device check still passes. The renter pays cluster price for a job nothing in the logs
explains.

So the validator measures the wire before the backend sells it: `ib_write_bw` between the two
hosts, over the same rail and GID the cluster image hands NCCL, run from
`daturaai/lium-rdma-probe`. The result is written into the specs of BOTH hosts, and the backend
groups a RoCE pair only when each side carries a fresh measurement naming the other.

Two facts shape when this runs. The measurement only matters for a pair that can be sold, and a
pair is sellable only while both hosts are free — which is exactly when the probe can take the
cards without touching a renter's job. So it runs at the end of a miner's cycle, over that miner's
idle executors, and never touches a rented one.
"""

from __future__ import annotations

import asyncio
import logging
import re
import shlex
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from ipaddress import IPv4Address, IPv6Address, ip_network

import asyncssh
from datura.requests.miner_requests import ExecutorSSHInfo
from pydantic import BaseModel

from core.config import settings
from core.utils import _m, get_extra_info
from services.const import PROBE_CONTAINER_NAME
from services.node_host import node_ssh_connect
from services.task.models import JobResult

logger = logging.getLogger(__name__)

PROBE_IMAGE = "daturaai/lium-rdma-probe:0.0.1"
# The image's own entrypoint, named again because the server run replaces it with `timeout`.
PROBE_ENTRYPOINT = "/usr/local/bin/lium-roce-probe"
# Both sides open this for the out-of-band handshake; the data path is card to card and never
# touches it. Well above the ephemeral range so it cannot collide with a renter's published port.
PROBE_HANDSHAKE_PORT = 18515
# A write count, not a duration: the probe proves the wire carries RDMA at all, and a validator
# cycle has seconds for a miner's whole segment, not minutes. 1000 writes of 64 KiB finish in well
# under a second on any wire worth selling; the reported rate is a side effect kept for the logs.
PROBE_ITERATIONS = 1000
# Covers the one slow step — the first pull of the 38 MB image on a host that has never seen it.
PROBE_TIMEOUT_SECONDS = 120
# The whole sweep's ceiling. The real budget is whatever the cycle still has left (see
# `budget_left_for_probe`), because the caller's timeout cancels the miner's entire job and scores
# it zero.
PROBE_BUDGET_SECONDS = 180
# What `core/validator.py` subtracts from `JOB_TIME_OUT` for its own `asyncio.wait`: every job
# still running then is cancelled and that miner scores zero. Keep the two in step.
CYCLE_JOB_WAIT_SECONDS = 50
# What the sweep leaves behind for the rest of the job: removing the validator's key from every
# host and returning the results still have to happen inside the cycle's wait.
PROBE_TAIL_MARGIN_SECONDS = 30
# Below this there is no room for even one pair, so the sweep is skipped rather than started and
# cut off halfway.
PROBE_MINIMUM_BUDGET_SECONDS = 20
# How many pairs one sweep measures at once. A pair costs two SSH sessions and about 8 s, nearly all
# of it connection and container start, so one pair at a time fits about 21 pairs in the budget.
PROBE_CONCURRENT_PAIRS = 16
# `ibv_reg_mr` pins the buffer it registers, so a real card needs both of these or the
# registration fails and no pair ever measures (DAH-2571). Soft-RoCE does not need them,
# which is why an emulated device hides the gap.
RDMA_DOCKER_FLAGS = "--cap-add IPC_LOCK --ulimit memlock=-1:-1"
SPEC_KEY = "roce_link_measurements"

ROCE_LINK_LAYER = "ethernet"
# The prefix length is reported nowhere, so a segment is taken as a /24 — the same guess the
# backend's grouping makes, and it errs towards splitting rather than towards inventing a fabric.
ROCE_SEGMENT_PREFIX_LENGTH = 24
# `ib_write_bw --report_gbits` prints one data row: bytes, iterations, peak, average, message rate.
_BANDWIDTH_ROW = re.compile(r"^\s*\d+\s+\d+\s+[\d.]+\s+([\d.]+)\s+[\d.]+\s*$", re.MULTILINE)


class RoceLinkMeasurement(BaseModel):
    """What one host measured against ONE neighbour, as it travels in that host's specs.

    `gigabits_per_second` is None when the run failed: a pair that could not talk is a fact the
    backend needs, not an absence. Every pair of the segment gets an entry, so the backend can ask
    whether the exact nodes a renter picked have been proven against each other.
    """

    peer_executor_uuid: str
    peer_address: str
    gigabits_per_second: float | None
    measured_at: str


@dataclass(frozen=True, slots=True)
class RoceFabricHost:
    """A host that can be measured: one live RoCE rail, one address, one segment."""

    roce_address: str
    segment: str


def is_active(port: dict) -> bool:
    return str(port.get("state") or "").split(":")[-1].strip().upper() == "ACTIVE"


def _is_roce(port: dict) -> bool:
    return str(port.get("link_layer") or "").strip().lower() == ROCE_LINK_LAYER


def _address_of(port: dict) -> IPv4Address | None:
    """The card's own IPv4 address, decoded from the GID table rather than taken by index.

    mlx5 puts the IPv4-mapped entry at 2-3 and Intel irdma at 1, so the index names nothing. An
    address the card gave itself names nothing either: 169.254/16 is what a NIC without a lease
    holds, and every unconfigured card of a provider would otherwise land on one invented segment.
    """
    for gid in port.get("gids") or []:
        try:
            mapped_address: IPv4Address | None = IPv6Address(str(gid).strip()).ipv4_mapped
        except ValueError:
            continue
        if mapped_address is None:
            continue
        if mapped_address.is_link_local or mapped_address.is_loopback or mapped_address.is_unspecified:
            continue
        return mapped_address
    return None


def roce_fabric_host_of(result: JobResult) -> RoceFabricHost | None:
    """The RoCE fabric this host sits on, or None when it holds none worth measuring.

    Silent for a host that also holds a live InfiniBand port — such a host is sold on THAT fabric,
    and `lium-fabric-env` inside the pod agrees. Silent too when its rails answer on two segments:
    which one a job would run on is ambiguous, so the backend refuses to sell it either way.
    """
    live_ports: list[dict] = [
        port for port in (result.spec or {}).get("infiniband_ports") or [] if is_active(port)
    ]
    if any(not _is_roce(port) for port in live_ports):
        return None

    addresses: list[IPv4Address] = [
        address for port in live_ports if (address := _address_of(port)) is not None
    ]
    if not addresses:
        return None

    segments: set[str] = {
        str(ip_network(f"{address}/{ROCE_SEGMENT_PREFIX_LENGTH}", strict=False))
        for address in addresses
    }
    if len(segments) != 1:
        return None
    return RoceFabricHost(roce_address=str(addresses[0]), segment=segments.pop())


def rounds_to_measure(results: list[JobResult]) -> list[list[tuple[JobResult, JobResult]]]:
    """EVERY pair of free hosts on one segment, in rounds whose pairs share no host.

    Every pair, because the backend sells the whole segment as one cluster — proving a-b and c-d
    says nothing about a-c. Free hosts only: a rented host is carrying someone's job, and the pair
    could not be sold anyway. Two hosts claiming ONE address are not neighbours but two machines
    behind different NATs, so both are dropped — the same rule the backend's grouping applies, and
    for the same reason.

    Rounds, because a host runs one probe at a time (one container name, one handshake port) while
    pairs with no host in common can run together. A segment of n hosts takes n-1 rounds in place
    of n(n-1)/2 turns, and round k holds round k of every segment, so a two-host segment is
    measured in the first round and does not wait behind a large one.
    """
    hosts_by_segment: dict[str, list[tuple[JobResult, RoceFabricHost]]] = {}
    for result in results:
        if result.is_rented:
            continue
        host = roce_fabric_host_of(result)
        if host is None:
            continue
        hosts_by_segment.setdefault(host.segment, []).append((result, host))

    rounds: list[list[tuple[JobResult, JobResult]]] = []
    for members in hosts_by_segment.values():
        addressed = _without_addresses_claimed_twice(members)
        addressed.sort(key=lambda member: member[1].roce_address)
        segment_rounds = _rounds_of_disjoint_pairs([result for result, _ in addressed])
        for index, segment_round in enumerate(segment_rounds):
            if index == len(rounds):
                rounds.append([])
            rounds[index].extend(segment_round)
    return rounds


def _rounds_of_disjoint_pairs(hosts: list[JobResult]) -> list[list[tuple[JobResult, JobResult]]]:
    """Round-robin schedule (circle method): every pair once, each host once per round."""
    # An odd count gets an empty seat; the host paired with it sits that round out.
    seats: list[JobResult | None] = [*hosts, None] if len(hosts) % 2 else list(hosts)
    rounds: list[list[tuple[JobResult, JobResult]]] = []
    for _ in range(len(seats) - 1):
        rounds.append(
            [
                (server, client)
                for server, client in zip(seats[: len(seats) // 2], reversed(seats))
                if server is not None and client is not None
            ]
        )
        seats = [seats[0], seats[-1], *seats[1:-1]]
    return rounds


def _without_addresses_claimed_twice(
    members: list[tuple[JobResult, RoceFabricHost]],
) -> list[tuple[JobResult, RoceFabricHost]]:
    claimants: dict[str, int] = {}
    for _, host in members:
        claimants[host.roce_address] = claimants.get(host.roce_address, 0) + 1
    return [member for member in members if claimants[member[1].roce_address] == 1]


def measured_gigabits_per_second(ib_write_bw_output: str) -> float | None:
    """The average bandwidth of a finished run, or None when the run printed no result row."""
    match = _BANDWIDTH_ROW.search(ib_write_bw_output)
    if match is None:
        return None
    return float(match.group(1))


def attach_measurement(
    result: JobResult, measurement: RoceLinkMeasurement, spec_key: str = SPEC_KEY
) -> None:
    """Add one peer's result to this host's specs, where the backend's grouping reads them.

    Appended, never assigned: a host is measured against every other host of its segment in one
    cycle, and keeping only the last of those would leave the backend unable to tell whether the
    two nodes a renter picked were ever proven against EACH OTHER. An entry for a peer already
    listed replaces that peer's entry, so the list holds this cycle's answer per peer and no more.
    """
    if result.spec is None:
        result.spec = {}
    kept: list[dict] = [
        entry
        for entry in result.spec.get(spec_key) or []
        # by identity, not address: hosts in different networks can share a private address
        if entry.get("peer_executor_uuid") != measurement.peer_executor_uuid
    ]
    result.spec[spec_key] = kept + [measurement.model_dump(mode="json")]


def _server_command() -> str:
    # `timeout` in front of the probe, because the server waits for a client forever and the
    # cleanup below can be cancelled with the sweep. A container that outlives its measurement
    # holds a card a renter is about to take, so it ends itself even if nobody comes back for it.
    return (
        f"docker rm -f {PROBE_CONTAINER_NAME} >/dev/null 2>&1; "
        f"docker run --rm -d --name {PROBE_CONTAINER_NAME} --network host --device /dev/infiniband "
        f"{RDMA_DOCKER_FLAGS} --entrypoint timeout {PROBE_IMAGE} {PROBE_TIMEOUT_SECONDS} "
        f"{PROBE_ENTRYPOINT} server {PROBE_HANDSHAKE_PORT} {PROBE_ITERATIONS}"
    )


def _client_command(server_roce_address: str) -> str:
    return (
        f"docker run --rm --network host --device /dev/infiniband {RDMA_DOCKER_FLAGS} {PROBE_IMAGE} "
        f"client {PROBE_HANDSHAKE_PORT} {PROBE_ITERATIONS} {shlex.quote(server_roce_address)}"
    )


# The 0.0.1 entrypoint has no queue-count option. Read the same first rail and
# GID from its fabric helper. Pass the peer as an argument, never as shell code.
_FOUR_QP_SCRIPT = """
set -euo pipefail
fabric=$(python3 /usr/local/bin/lium-fabric-env)
rails=$(sed -n 's/^NCCL_IB_HCA==*//p' <<< "$fabric")
gid=$(sed -n 's/^NCCL_IB_GID_INDEX=//p' <<< "$fabric")
[[ -n "$rails" && -n "$gid" ]] || exit 1
rail=${rails%%,*}
exec ib_write_bw -d "${rail%%:*}" -i "${rail##*:}" -x "$gid" -p "$1" -n "$2" --report_gbits -q 4 "${@:3}"
"""


def _four_qp_command(peer: str | None = None) -> str:
    name = f"-d --name {PROBE_CONTAINER_NAME} " if peer is None else ""
    command = (
        f"docker run --rm {name}--network host --device /dev/infiniband {RDMA_DOCKER_FLAGS} "
        f"--entrypoint timeout {PROBE_IMAGE} {PROBE_TIMEOUT_SECONDS} "
        f"bash -c {shlex.quote(_FOUR_QP_SCRIPT)} probe {PROBE_HANDSHAKE_PORT} {PROBE_ITERATIONS}"
    )
    if peer is None:
        return f"docker rm -f {PROBE_CONTAINER_NAME} >/dev/null 2>&1; {command}"
    return f"{command} {shlex.quote(peer)}"


async def _measure_pair(
    server: JobResult,
    client: JobResult,
    decrypted_private_key: str,
    log_extra: dict,
    *,
    four_qp: bool = False,
) -> float | None:
    """Run the probe across one pair and return the bandwidth the client saw."""
    server_host = roce_fabric_host_of(server)
    if server_host is None:
        return None

    pkey = asyncssh.import_private_key(decrypted_private_key)
    async with _connected(server.executor_info, pkey) as server_ssh:
        await server_ssh.run(
            _four_qp_command() if four_qp else _server_command(),
            check=False,
            timeout=PROBE_TIMEOUT_SECONDS,
        )
        try:
            async with _connected(client.executor_info, pkey) as client_ssh:
                completed = await client_ssh.run(
                    _four_qp_command(server_host.roce_address)
                    if four_qp
                    else _client_command(server_host.roce_address),
                    check=False,
                    timeout=PROBE_TIMEOUT_SECONDS,
                )
        finally:
            # The server holds a card until it is stopped, and a probe must never outlive its own
            # measurement on a host a renter is about to take.
            await server_ssh.run(
                f"docker rm -f {PROBE_CONTAINER_NAME} >/dev/null 2>&1",
                check=False,
                timeout=PROBE_TIMEOUT_SECONDS,
            )

    if four_qp and completed.exit_status != 0:
        return None
    gigabits = measured_gigabits_per_second(str(completed.stdout or ""))
    if gigabits is None:
        logger.info(
            _m(
                "RoCE link probe measured nothing",
                extra=get_extra_info(
                    {
                        **log_extra,
                        "server_executor": server.executor_info.uuid,
                        "client_executor": client.executor_info.uuid,
                        "stderr": str(completed.stderr or "")[:500],
                    }
                ),
            ),
        )
    return gigabits


@asynccontextmanager
async def _connected(
    executor_info: ExecutorSSHInfo, pkey: asyncssh.SSHKey
) -> AsyncIterator[asyncssh.SSHClientConnection]:
    async with node_ssh_connect(
        host=executor_info.address,
        port=executor_info.ssh_port,
        username=executor_info.ssh_username,
        client_keys=[pkey],
        known_hosts=None,
    ) as connection:
        yield connection


def budget_left_for_probe(job_started_at: float) -> float:
    """How long the sweep may run: its own ceiling, or the time this job has left if that is less.

    A miner whose executor tasks took most of the cycle has no room for a full sweep, and taking it
    anyway would push the job past the wait in `core/validator.py` — which cancels it and scores
    that miner zero. Fewer measured pairs is the cheap failure; a lost cycle is not.
    """
    seconds_spent: float = time.monotonic() - job_started_at
    seconds_left: float = (
        settings.JOB_TIME_OUT - CYCLE_JOB_WAIT_SECONDS - seconds_spent - PROBE_TAIL_MARGIN_SECONDS
    )
    return min(float(PROBE_BUDGET_SECONDS), seconds_left)


async def measure_and_attach(
    results: list[JobResult], decrypted_private_key: str, log_extra: dict, job_started_at: float
) -> list[list[tuple[JobResult, JobResult]]] | None:
    """Measure every free RoCE pair of this miner and record each result in both hosts' specs.

    Best effort throughout. The whole sweep sits inside one `asyncio.wait_for`, because the caller's
    own timeout cancels the miner's ENTIRE job and scores it zero for the cycle — a probe must never
    cost a miner its score. Pairs measured before the budget ran out keep their entries; the rest
    are simply not proven this cycle.

    `job_started_at` is `time.monotonic()` taken when this miner's job began, and it is what keeps
    the sweep inside the cycle that is already running.
    """
    budget_seconds: float = 0.0
    # Nothing in here may reach the caller: an exception in the probe would abort the miner's whole
    # job and score it zero for the cycle, which is a far worse outcome than an unmeasured pair.
    try:
        rounds = rounds_to_measure(results)
        if not rounds:
            return

        budget_seconds = budget_left_for_probe(job_started_at)
        if budget_seconds < PROBE_MINIMUM_BUDGET_SECONDS:
            logger.info(
                _m(
                    "RoCE link probe skipped, the cycle has no time left",
                    extra=get_extra_info({**log_extra, "budget_seconds": budget_seconds}),
                ),
            )
            return

        logger.info(
            _m(
                "Measuring RoCE links before the backend sells them",
                extra=get_extra_info(
                    {
                        **log_extra,
                        "pairs": sum(len(pairs) for pairs in rounds),
                        "rounds": len(rounds),
                        "budget_seconds": budget_seconds,
                    }
                ),
            ),
        )
        await asyncio.wait_for(
            _measure_every_round(rounds, decrypted_private_key, log_extra),
            timeout=budget_seconds,
        )
        return rounds
    except asyncio.TimeoutError:
        logger.warning(
            _m(
                "RoCE link probe ran out of its budget",
                extra=get_extra_info({**log_extra, "budget_seconds": budget_seconds}),
            ),
        )
    except Exception as error:
        logger.warning(
            _m("RoCE link probe failed", extra=get_extra_info({**log_extra, "error": str(error)})),
        )


async def _measure_every_round(
    rounds: list[list[tuple[JobResult, JobResult]]],
    decrypted_private_key: str,
    log_extra: dict,
    *,
    four_qp: bool = False,
) -> None:
    """Run the rounds in turn and the pairs of one round together."""
    concurrent_pairs = asyncio.Semaphore(PROBE_CONCURRENT_PAIRS)

    async def measure_within_the_limit(server: JobResult, client: JobResult) -> None:
        async with concurrent_pairs:
            measure = _compare_pair if four_qp else _measure_and_record_pair
            await measure(server, client, decrypted_private_key, log_extra)

    for pairs in rounds:
        await asyncio.gather(
            *(measure_within_the_limit(server, client) for server, client in pairs)
        )


async def _measure_and_record_pair(
    server: JobResult, client: JobResult, decrypted_private_key: str, log_extra: dict
) -> None:
    """Measure one pair and record the answer — including a failure — on both hosts."""
    server_host = roce_fabric_host_of(server)
    client_host = roce_fabric_host_of(client)
    if server_host is None or client_host is None:
        return

    try:
        gigabits: float | None = await _measure_pair(
            server, client, decrypted_private_key, log_extra
        )
    except Exception as error:
        gigabits = None
        logger.warning(
            _m(
                "RoCE link probe failed",
                extra=get_extra_info(
                    {
                        **log_extra,
                        "server_executor": server.executor_info.uuid,
                        "client_executor": client.executor_info.uuid,
                        "error": str(error),
                    }
                ),
            ),
        )

    measured_at: str = datetime.now(timezone.utc).isoformat()
    attach_measurement(
        server,
        RoceLinkMeasurement(
            peer_executor_uuid=client.executor_info.uuid,
            peer_address=client_host.roce_address,
            gigabits_per_second=gigabits,
            measured_at=measured_at,
        ),
    )
    attach_measurement(
        client,
        RoceLinkMeasurement(
            peer_executor_uuid=server.executor_info.uuid,
            peer_address=server_host.roce_address,
            gigabits_per_second=gigabits,
            measured_at=measured_at,
        ),
    )
    logger.info(
        _m(
            "RoCE link measured" if gigabits is not None else "RoCE link did not answer",
            extra=get_extra_info(
                {
                    **log_extra,
                    "server_executor": server.executor_info.uuid,
                    "client_executor": client.executor_info.uuid,
                    "gigabits_per_second": gigabits,
                }
            ),
        ),
    )


async def compare_four_qp(
    rounds: list[list[tuple[JobResult, JobResult]]],
    decrypted_private_key: str,
    log_extra: dict,
    deadline: float,
) -> None:
    """Compare free pairs only after the normal RoCE and EFA checks finish."""
    try:
        budget = deadline - time.monotonic()
        if budget < PROBE_MINIMUM_BUDGET_SECONDS:
            return
        if rounds:
            await asyncio.wait_for(
                _measure_every_round(rounds, decrypted_private_key, log_extra, four_qp=True),
                timeout=budget,
            )
    except Exception as error:
        logger.warning("RoCE four-QP comparison incomplete: %s", type(error).__name__)


async def _compare_pair(
    server: JobResult, client: JobResult, decrypted_private_key: str, log_extra: dict
) -> None:
    # Never create or refresh evidence of connectivity in the diagnostic pass.
    entries = []
    for host, peer in ((server, client), (client, server)):
        entry = next(
            (
                m
                for m in (host.spec or {}).get(SPEC_KEY, [])
                if m.get("peer_executor_uuid") == peer.executor_info.uuid
            ),
            None,
        )
        if entry is None or entry.get("gigabits_per_second") is None:
            return
        entries.append(entry)
    try:
        rate = await _measure_pair(server, client, decrypted_private_key, log_extra, four_qp=True)
    except Exception as error:
        logger.warning("RoCE four-QP measurement failed: %s", type(error).__name__)
        rate = None
    for entry in entries:
        entry["four_qp_gigabits_per_second"] = rate
    logger.info(
        _m(
            "RoCE link comparison",
            extra=get_extra_info(
                {
                    **log_extra,
                    "server_executor": server.executor_info.uuid,
                    "client_executor": client.executor_info.uuid,
                    "gigabits_per_second": entries[0]["gigabits_per_second"],
                    "four_qp_gigabits_per_second": rate,
                }
            ),
        )
    )
