"""DAH-6266: what do the nodes behind one uplink download when they all download at once? Log only.

The speed tests read one node at a time, so nodes that share an uplink each pass the floor alone (103-370 Mbps)
and got about 40 Mbps each when a filler started on all of them. At the end of a miner's cycle job, while the key is
still installed, this starts the same download on every unrented node behind one /24 at the same moment.
Nothing is written into the specs or read by a score.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import shlex
import time
from collections import defaultdict
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass
from ipaddress import IPv4Address, ip_network

import asyncssh

from core.utils import _m, get_extra_info
from services.redis_service import RedisService
from services.roce_link_probe import _connected, budget_left_for_probe
from services.task.checks.container_download_speed import ENDPOINTS, download_speed_command
from services.task.checks.verifyx import MIN_VERIFYX_EMA_DOWNLOAD_SPEED_MBPS
from services.task.models import JobResult

logger = logging.getLogger(__name__)

INTERVAL_SECONDS = 24 * 3600
CONCURRENT_UPLINKS = 8
# Several streams, so that one slow TCP flow is not taken for a slow node. A node stops at 512 MiB, about 350 Mbps
# over the window: well above the floor, and the most one measurement costs a provider's traffic.
STREAMS = 4
STREAM_CAP_BYTES = 128 * 1024 * 1024
DOWNLOAD_SECONDS = 12
# Connect, and start the container; a node that needs longer is left out and the others start without it.
READY_TIMEOUT_SECONDS = 30
NODE_TIMEOUT_SECONDS = READY_TIMEOUT_SECONDS + DOWNLOAD_SECONDS + 10
# sshd answers a channel close once the container has ended; a dead node never answers
CLOSE_TIMEOUT_SECONDS = DOWNLOAD_SECONDS + 3
UPLINK_SECONDS = NODE_TIMEOUT_SECONDS + CLOSE_TIMEOUT_SECONDS
READY = "lium_uplink_ready"
MARKER = "lium_uplink"
_ERROR_CHARS = 200

# busybox sh. The container waits on stdin, so the start does not depend on the node's clock; a lost SSH session
# closes stdin and ends it.
_SCRIPT = (
    "up() { cut -d' ' -f1 /proc/uptime; }; "
    f"echo {READY}; read go || exit 0; s=$(up); "
    f"for i in $(seq {STREAMS}); do "
    f"timeout {DOWNLOAD_SECONDS} wget -q -O - {shlex.quote(dict(ENDPOINTS)['hf'])} 2>/tmp/e$i "
    f"| head -c {STREAM_CAP_BYTES} | wc -c >/tmp/n$i & done; wait; e=$(up); "
    f"echo \"{MARKER} $(cat /tmp/n* | awk '{{s+=$1}} END {{print s+0}}') $s $e "
    f"$(cat /tmp/e* | head -c {_ERROR_CHARS} | tr '\\n' ' ')\""
)


@dataclass(frozen=True)
class NodeDownload:
    executor_uuid: str
    # the VerifyX average, read while the node downloads on its own schedule
    alone_mbps: float | None
    # None: not measured, `error` says why
    together_mbps: float | None
    error: str | None


def uplink_of(address: str) -> str:
    try:
        return str(ip_network(f"{IPv4Address(address)}/24", strict=False))
    except ValueError:
        return address


def shared_uplinks(results: list[JobResult]) -> dict[str, list[JobResult]]:
    """The unrented nodes of each uplink that has at least two, the largest group first."""
    groups: dict[str, dict[tuple[str, int], JobResult]] = defaultdict(dict)
    for result in results:
        node = result.executor_info
        if not result.is_rented and result.spec:
            groups[uplink_of(node.address)][(node.address, node.ssh_port)] = result
    shared = [(uplink, list(nodes.values())) for uplink, nodes in groups.items() if len(nodes) > 1]
    return dict(sorted(shared, key=lambda group: len(group[1]), reverse=True))


def parse_download(stdout: str) -> tuple[float | None, str | None]:
    """(Mbps, error) of one node's marker line."""
    for line in stdout.splitlines():
        if not line.startswith(f"{MARKER} "):
            continue
        _, got, start, end, *error = line.split(" ", 4)
        try:
            megabits, seconds = int(got) * 8 / 1e6, float(end) - float(start)
        except ValueError:
            break
        if megabits <= 0:
            return None, "".join(error).strip() or "nothing downloaded"
        return round(megabits / max(seconds, 0.01), 1), None
    return None, "no reading"


@contextlib.asynccontextmanager
async def _started(ssh: asyncssh.SSHClientConnection, command: str) -> AsyncIterator[asyncssh.SSHClientProcess]:
    """The running command; on exit, also a cancelled one, it has ended or CLOSE_TIMEOUT_SECONDS have passed."""
    process = await ssh.create_process(command)
    try:
        yield process
    finally:
        process.close()
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(CLOSE_TIMEOUT_SECONDS):
                await process.wait_closed()


async def _wait_until_ready(process: asyncssh.SSHClientProcess, settled: asyncio.Event) -> bool:
    try:
        async for line in process.stdout:
            if line.strip() == READY:
                return True
        return False
    finally:
        settled.set()  # before the close, which a dead node can hold


async def _measure_node(
    result: JobResult, pkey: asyncssh.SSHKey, settled: asyncio.Event, start: asyncio.Event
) -> NodeDownload:
    """`settled` is set once the node waits for `start` or has failed, so one bad node never holds the others."""
    alone_mbps = ((result.spec or {}).get("network") or {}).get("ema_verifyx_download_speed")
    command = download_speed_command(sysbox=False, script=_SCRIPT, stdin=True)
    mbps, error = None, None
    try:
        async with asyncio.timeout(NODE_TIMEOUT_SECONDS):
            async with asyncio.timeout(READY_TIMEOUT_SECONDS) as ready_timeout:
                async with _connected(result.executor_info, pkey) as ssh, _started(ssh, command) as process:
                    if await _wait_until_ready(process, settled):
                        ready_timeout.reschedule(None)
                        await start.wait()
                        process.stdin.write("go\n")
                    completed = await process.wait()
        mbps, error = parse_download(str(completed.stdout or ""))
        if mbps is None and completed.stderr:
            error = str(completed.stderr).strip()[-_ERROR_CHARS:]
    except Exception as failure:  # noqa: BLE001 — an unmeasured node is a row with its reason
        error = repr(failure)[:_ERROR_CHARS]
    finally:
        settled.set()
    return NodeDownload(str(result.executor_info.uuid), alone_mbps, mbps, error)


async def measure_together(nodes: list[JobResult], pkey: asyncssh.SSHKey) -> list[NodeDownload]:
    start = asyncio.Event()
    settled = [asyncio.Event() for _ in nodes]
    async with asyncio.TaskGroup() as group:
        downloads = [
            group.create_task(_measure_node(node, pkey, event, start))
            for node, event in zip(nodes, settled, strict=True)
        ]
        for event in settled:
            await event.wait()
        start.set()
    return [download.result() for download in downloads]


async def _measure_every_due_uplink(
    results: list[JobResult], pkey: asyncssh.SSHKey, log_extra: dict, deadline: float, redis_service: RedisService,
    miner_hotkey: str,
) -> None:
    limit = asyncio.Semaphore(CONCURRENT_UPLINKS)

    async def measure(uplink: str, nodes: list[JobResult]) -> None:
        async with limit:
            # an uplink that does not fit into this cycle stays due for the next one
            if deadline - time.monotonic() < UPLINK_SECONDS:
                return
            if not await redis_service.set(
                f"shared_uplink_download:{miner_hotkey}:{uplink}", "1", ex=INTERVAL_SECONDS, nx=True
            ):
                return
            downloads = await measure_together(nodes, pkey)
        speeds = [d.together_mbps for d in downloads if d.together_mbps is not None]
        logger.info(
            _m(
                "SHARED_UPLINK_DOWNLOAD",
                extra=get_extra_info(
                    {
                        **log_extra,
                        "uplink": uplink,
                        "nodes_measured": len(speeds),
                        "nodes_rented": sum(
                            r.is_rented and uplink_of(r.executor_info.address) == uplink for r in results
                        ),
                        "total_mbps": round(sum(speeds), 1),
                        "floor_mbps": MIN_VERIFYX_EMA_DOWNLOAD_SPEED_MBPS,
                        "nodes_under_floor": sum(speed < MIN_VERIFYX_EMA_DOWNLOAD_SPEED_MBPS for speed in speeds),
                        "nodes": [asdict(d) for d in downloads],
                    }
                ),
            )
        )

    async def measure_or_warn(uplink: str, nodes: list[JobResult]) -> None:
        # a failure on one uplink leaves the others measuring
        try:
            await measure(uplink, nodes)
        except Exception as error:
            logger.warning(
                _m("Shared uplink not measured", extra=get_extra_info({**log_extra, "uplink": uplink, "error": repr(error)}))
            )

    # a task group, unlike gather, returns only when every task has ended: the caller removes the SSH key next
    async with asyncio.TaskGroup() as group:
        for uplink, nodes in shared_uplinks(results).items():
            group.create_task(measure_or_warn(uplink, nodes))


async def probe_and_log(
    results: list[JobResult],
    decrypted_private_key: str,
    log_extra: dict,
    job_started_at: float,
    redis_service: RedisService,
    miner_hotkey: str,
) -> None:
    """Measure the due uplinks in the time the link sweeps left. An error never reaches the miner's job."""
    try:
        budget_seconds = budget_left_for_probe(job_started_at)
        if budget_seconds < UPLINK_SECONDS or not shared_uplinks(results):
            return
        pkey = asyncssh.import_private_key(decrypted_private_key)
        await asyncio.wait_for(
            _measure_every_due_uplink(
                results, pkey, log_extra, time.monotonic() + budget_seconds, redis_service, miner_hotkey
            ),
            timeout=budget_seconds,
        )
    except Exception as error:
        logger.warning(_m("Shared uplink probe stopped", extra=get_extra_info({**log_extra, "error": repr(error)})))
