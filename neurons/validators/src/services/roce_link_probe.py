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
from contextlib import asynccontextmanager, suppress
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
# ARM hosts (GB10): a tag of its own, the x86 one has no ARM build.
PROBE_IMAGE_ARM64 = "daturaai/lium-rdma-probe:0.0.2-arm64"
# Both sides open this for the out-of-band handshake; the data path is card to card and never
# touches it. Well above the ephemeral range so it cannot collide with a renter's published port.
PROBE_HANDSHAKE_PORT = 18515
# A write count, not a duration: the probe proves the wire carries RDMA at all, and a validator
# cycle has seconds for a miner's whole segment, not minutes. 1000 writes of 64 KiB finish in well
# under a second on any wire worth selling; the reported rate is a side effect kept for the logs.
PROBE_ITERATIONS = 1000
# One queue pair stays on one cable, so on a bond of two active cables it shows half the speed (DAH-8447).
PROBE_QUEUE_PAIRS = 4
# What the pair is measured with again when a bad cable stopped only some of the queue pairs.
FALLBACK_QUEUE_PAIRS = 1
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
# What the link sweep leaves for `overlay_path_probe`, which runs after it and takes up to 35 s for a large miner.
OVERLAY_PROBE_SECONDS = 40
# What the early sweep leaves: the end-of-job sweep takes its minimum before the overlay probe runs.
EARLY_SWEEP_RESERVE_SECONDS = OVERLAY_PROBE_SECONDS + PROBE_MINIMUM_BUDGET_SECONDS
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
_WRITES_FINISHED_BEFORE_THE_ERROR = re.compile(r"Completion with error at client.*?Failed status 12:.*?\bccnt=(\d+)", re.DOTALL)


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
    # The lowest as text: a cluster rent dials that one, so both probes test the address a renter gets.
    return RoceFabricHost(roce_address=min(str(address) for address in addresses), segment=segments.pop())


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


def _rounds_not_measured_yet(results: list[JobResult]) -> list[list[tuple[JobResult, JobResult]]]:
    unmeasured_rounds = [
        [
            (server, client)
            for server, client in pairs
            if not (_names_peer(server, client) and _names_peer(client, server))
        ]
        for pairs in rounds_to_measure(results)
    ]
    return [pairs for pairs in unmeasured_rounds if pairs]


def _names_peer(result: JobResult, peer: JobResult) -> bool:
    # The result handler drops entries a host reports, so an entry here is this job's early sweep.
    return any(
        entry.get("peer_executor_uuid") == peer.executor_info.uuid
        for entry in (result.spec or {}).get(SPEC_KEY) or []
    )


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


def link_carried_nothing(ib_write_bw_errors: str) -> bool:
    """Whether a second run would only take time from the other pairs of the sweep: the client reached
    no server, or the peer confirmed none of the writes (`ccnt` counts the finished ones)."""
    if "Couldn't connect to" in ib_write_bw_errors:
        return True
    match = _WRITES_FINISHED_BEFORE_THE_ERROR.search(ib_write_bw_errors)
    return match is not None and int(match.group(1)) == 0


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


def probe_image_of(host: JobResult) -> str:
    return PROBE_IMAGE_ARM64 if (host.spec or {}).get("machine_arch") == "aarch64" else PROBE_IMAGE


# The images' own entrypoint takes no queue pair count, so this script picks the rail and GID the same way.
# $1 is the queue pair count. The rest is the server address on the client and empty on the server.
_BANDWIDTH_SCRIPT = f"""
set -euo pipefail
queue_pairs=$1
shift
fabric=$(python3 /usr/local/bin/lium-fabric-env)
rails=$(sed -n 's/^NCCL_IB_HCA==*//p' <<< "$fabric")
gid_index=$(sed -n 's/^NCCL_IB_GID_INDEX=//p' <<< "$fabric")
if [[ -z "$rails" || -z "$gid_index" ]]; then
    echo "this host names no single RoCE rail, nothing to measure" >&2
    exit 1
fi
rail=${{rails%%,*}}
exec ib_write_bw -d "${{rail%%:*}}" -i "${{rail##*:}}" -x "$gid_index" -p {PROBE_HANDSHAKE_PORT} \
    -n {PROBE_ITERATIONS} -q "$queue_pairs" --report_gbits "$@"
"""


def _server_command(probe_image: str, queue_pairs: int) -> str:
    # `timeout` in front of the probe, because the server waits for a client forever and the
    # cleanup below can be cancelled with the sweep. A container that outlives its measurement
    # holds a card a renter is about to take, so it ends itself even if nobody comes back for it.
    return (
        f"docker rm -f {PROBE_CONTAINER_NAME} >/dev/null 2>&1; "
        # A server that has just ended is removed by Docker itself, and its name is taken until then.
        f"for _ in $(seq 25); do docker inspect {PROBE_CONTAINER_NAME} >/dev/null 2>&1 || break; sleep 0.2; done; "
        f"docker run --rm -d --name {PROBE_CONTAINER_NAME} --network host --device /dev/infiniband "
        f"{RDMA_DOCKER_FLAGS} --entrypoint timeout {probe_image} {PROBE_TIMEOUT_SECONDS} "
        f"bash -c {shlex.quote(_BANDWIDTH_SCRIPT)} probe {queue_pairs}"
    )


def _client_command(probe_image: str, server_roce_address: str, queue_pairs: int) -> str:
    return (
        f"docker run --rm --network host --device /dev/infiniband {RDMA_DOCKER_FLAGS} "
        f"--entrypoint bash {probe_image} "
        f"-c {shlex.quote(_BANDWIDTH_SCRIPT)} probe {queue_pairs} {shlex.quote(server_roce_address)}"
    )


async def _run_pair(
    server_ssh: asyncssh.SSHClientConnection,
    client_ssh: asyncssh.SSHClientConnection,
    server: JobResult,
    client: JobResult,
    server_roce_address: str,
    queue_pairs: int,
) -> asyncssh.SSHCompletedProcess:
    """One run needs a server of its own: a server ends with its client."""
    server_command = _server_command(probe_image_of(server), queue_pairs)
    client_command = _client_command(probe_image_of(client), server_roce_address, queue_pairs)
    await server_ssh.run(server_command, check=False, timeout=PROBE_TIMEOUT_SECONDS)
    return await client_ssh.run(client_command, check=False, timeout=PROBE_TIMEOUT_SECONDS)


async def _measure_pair(
    server: JobResult,
    client: JobResult,
    decrypted_private_key: str,
    log_extra: dict,
) -> float | None:
    """Run the probe across one pair and return the bandwidth the client saw.

    A run on several queue pairs can fail where one queue pair works: a bond with one bad cable does.
    The pair would leave cluster sale, so it is then measured again with one queue pair.
    """
    server_host = roce_fabric_host_of(server)
    if server_host is None:
        return None

    pair_log_extra = {
        **log_extra,
        "server_executor": server.executor_info.uuid,
        "client_executor": client.executor_info.uuid,
    }
    pkey = asyncssh.import_private_key(decrypted_private_key)
    async with _connected(server.executor_info, pkey) as server_ssh:
        try:
            async with _connected(client.executor_info, pkey) as client_ssh:
                completed = await _run_pair(
                    server_ssh, client_ssh, server, client, server_host.roce_address, PROBE_QUEUE_PAIRS
                )
                if measured_gigabits_per_second(str(completed.stdout or "")) is None and not link_carried_nothing(
                    str(completed.stderr or "")
                ):
                    logger.warning(
                        _m(
                            "RoCE pair gave no rate with several queue pairs, measuring it with one",
                            extra=get_extra_info({**pair_log_extra, "stderr": str(completed.stderr or "")[:500]}),
                        ),
                    )
                    completed = await _run_pair(
                        server_ssh, client_ssh, server, client, server_host.roce_address, FALLBACK_QUEUE_PAIRS
                    )
        finally:
            # The server holds a card until it is stopped, and a probe must never outlive its own
            # measurement on a host a renter is about to take.
            await server_ssh.run(
                f"docker rm -f {PROBE_CONTAINER_NAME} >/dev/null 2>&1",
                check=False,
                timeout=PROBE_TIMEOUT_SECONDS,
            )

    gigabits = measured_gigabits_per_second(str(completed.stdout or ""))
    if gigabits is None:
        logger.info(
            _m(
                "RoCE link probe measured nothing",
                extra=get_extra_info({**pair_log_extra, "stderr": str(completed.stderr or "")[:500]}),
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


def seconds_left_for_probes(job_started_at: float) -> float:
    """The time this job has left for all its probes together.

    A miner whose executor tasks took most of the cycle has no room for a full sweep, and taking it
    anyway would push the job past the wait in `core/validator.py` — which cancels it and scores
    that miner zero. Fewer measured pairs is the cheap failure; a lost cycle is not.
    """
    seconds_spent: float = time.monotonic() - job_started_at
    return settings.JOB_TIME_OUT - CYCLE_JOB_WAIT_SECONDS - seconds_spent - PROBE_TAIL_MARGIN_SECONDS


def budget_left_for_probe(job_started_at: float, reserved_seconds: float = 0) -> float:
    """How long the sweep may run: its own ceiling, or the time this job has left after the reserve if that is less."""
    return min(float(PROBE_BUDGET_SECONDS), seconds_left_for_probes(job_started_at) - reserved_seconds)


async def measure_and_attach(
    results: list[JobResult],
    decrypted_private_key: str,
    log_extra: dict,
    job_started_at: float,
    reserved_seconds: float = OVERLAY_PROBE_SECONDS,
) -> None:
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
        rounds = _rounds_not_measured_yet(results)
        if not rounds:
            return

        budget_seconds = seconds_left_for_probes(job_started_at)
        if budget_seconds < PROBE_MINIMUM_BUDGET_SECONDS:
            logger.info(
                _m(
                    "RoCE link probe skipped, the cycle has no time left",
                    extra=get_extra_info({**log_extra, "budget_seconds": budget_seconds}),
                ),
            )
            return

        # A pair without a reply loses its link only in the overlay probe: a sweep that takes all the time sells it.
        budget_seconds = min(PROBE_BUDGET_SECONDS, max(budget_seconds - reserved_seconds, PROBE_MINIMUM_BUDGET_SECONDS))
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


async def gather_with_early_sweep(
    tasks: list[asyncio.Task], decrypted_private_key: str, log_extra: dict, job_started_at: float
) -> list[JobResult | BaseException | None]:
    """`asyncio.gather(*tasks, return_exceptions=True)` that sweeps the hosts already done while a
    few slow tasks still run.

    Waiting for every task let a few slow hosts of a large miner leave the end-of-job sweep a
    fraction of its budget. So once only the sweep's full budget and its reserve are left, the finished hosts are
    measured; the other tasks keep running, and the end-of-job sweep takes only the pairs still
    unmeasured. Awaited in place: a cancel of the job stops the sweep and the tasks together.
    """
    gathered = asyncio.gather(*tasks, return_exceptions=True)
    sweep_at: float = (
        job_started_at
        + settings.JOB_TIME_OUT
        - CYCLE_JOB_WAIT_SECONDS
        - PROBE_TAIL_MARGIN_SECONDS
        - PROBE_BUDGET_SECONDS
        - EARLY_SWEEP_RESERVE_SECONDS
    )
    try:
        await asyncio.wait([gathered], timeout=max(0.0, sweep_at - time.monotonic()))
        if not gathered.done():
            finished: list[JobResult] = [
                task.result()
                for task in tasks
                if task.done()
                and not task.cancelled()
                and task.exception() is None
                and isinstance(task.result(), JobResult)
            ]
            await measure_and_attach(
                finished,
                decrypted_private_key,
                {**log_extra, "sweep": "early"},
                job_started_at,
                reserved_seconds=EARLY_SWEEP_RESERVE_SECONDS,
            )
        return await gathered
    except BaseException:
        gathered.cancel()
        # as a plain gather: the caller frees the nodes next, so every task must end its cleanup first
        with suppress(asyncio.CancelledError):
            await gathered
        raise


async def _measure_every_round(
    rounds: list[list[tuple[JobResult, JobResult]]], decrypted_private_key: str, log_extra: dict
) -> None:
    """Run the rounds in turn and the pairs of one round together."""
    concurrent_pairs = asyncio.Semaphore(PROBE_CONCURRENT_PAIRS)

    async def measure_within_the_limit(server: JobResult, client: JobResult) -> None:
        async with concurrent_pairs:
            await _measure_and_record_pair(server, client, decrypted_private_key, log_extra)

    for pairs in rounds:
        await asyncio.gather(*(measure_within_the_limit(server, client) for server, client in pairs))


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
