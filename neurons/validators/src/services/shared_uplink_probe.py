"""Log the download speed of a miner's nodes that share an uplink."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import shlex
import time
from collections import defaultdict
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import asdict, dataclass
from ipaddress import IPv4Address, ip_network

import asyncssh

from core.utils import _m, get_extra_info
from services.overlay_path_probe import REDIS_TIMEOUT_SECONDS
from services.redis_service import PENDING_RENTER_CREATE, RedisService, create_started_at_key
from services.roce_link_probe import _connected, budget_left_for_probe
from services.task.checks.container_download_speed import download_speed_command
from services.task.checks.verifyx import MIN_VERIFYX_EMA_DOWNLOAD_SPEED_MBPS
from services.task.models import JobResult

logger = logging.getLogger(__name__)

INTERVAL_SECONDS = 24 * 3600
CONCURRENT_UPLINKS = 8
STREAMS = 4
STREAM_CAP_BYTES = 128 * 1024 * 1024
DOWNLOAD_SECONDS = 12
READY_TIMEOUT_SECONDS = 30
NODE_TIMEOUT_SECONDS = READY_TIMEOUT_SECONDS + DOWNLOAD_SECONDS + 10
# sshd answers a channel close once the container has ended; a dead node never answers
CLOSE_TIMEOUT_SECONDS = DOWNLOAD_SECONDS + 3
# a container whose session is lost ends itself within this
STOP_SECONDS = 2
UPLINK_SECONDS = NODE_TIMEOUT_SECONDS + CLOSE_TIMEOUT_SECONDS
READY = "lium_uplink_ready"
MARKER = "lium_uplink"
_ERROR_CHARS = 200
RENTED = "rented"

# A file smaller than the cap: cut by `head -c`, a larger one leaves the node with more than is counted.
_DOWNLOAD_URL = (  # 125,162,496 bytes
    "https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/64-8bits.tflite"
)

# busybox sh; a lost SSH session closes stdin, which ends the container at any point. As PID 1 the shell needs the trap.
_SCRIPT = (
    "up() { cut -d' ' -f1 /proc/uptime; }; "
    f"echo {READY}; read go || exit 0; "
    "exec 3<&0; trap 'exit 1' TERM; { read _ <&3; kill $$; } & "
    "s=$(up); p=; "
    f"for i in $(seq {STREAMS}); do "
    f"timeout {DOWNLOAD_SECONDS} wget -q -O - {shlex.quote(_DOWNLOAD_URL)} 2>/tmp/e$i "
    f"| head -c {STREAM_CAP_BYTES} | wc -c >/tmp/n$i & p=\"$p $!\"; done; wait $p; e=$(up); "
    f"echo \"{MARKER} $(cat /tmp/n* | awk '{{s+=$1}} END {{print s+0}}') $s $e "
    f"$(cat /tmp/e* | head -c {_ERROR_CHARS} | tr '\\n' ' ')\""
)


@dataclass(frozen=True)
class NodeDownload:
    executor_uuid: str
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
                if ssh.is_closed():
                    await asyncio.sleep(STOP_SECONDS)


async def _wait_until_ready(process: asyncssh.SSHClientProcess, ready: asyncio.Future[bool]) -> bool:
    is_ready = False
    try:
        async for line in process.stdout:
            if line.strip() == READY:
                is_ready = True
                break
        return is_ready
    finally:
        if not ready.done():  # a cancelled probe has cancelled it
            ready.set_result(is_ready)  # before the close, which a dead node can hold


def _alone_mbps(result: JobResult) -> float | None:
    return ((result.spec or {}).get("network") or {}).get("ema_verifyx_download_speed")


async def _measure_node(
    result: JobResult,
    pkey: asyncssh.SSHKey,
    ready: asyncio.Future[bool],
    refused: asyncio.Future[dict[str, str]],
) -> NodeDownload:
    """`ready` is set once the node waits for `refused` or has failed, so one bad node never holds the others."""
    alone_mbps = _alone_mbps(result)
    command = download_speed_command(sysbox=False, script=_SCRIPT, stdin=True)
    mbps, error = None, None
    try:
        async with asyncio.timeout(NODE_TIMEOUT_SECONDS):
            async with asyncio.timeout(READY_TIMEOUT_SECONDS) as ready_timeout:
                async with _connected(result.executor_info, pkey) as ssh, _started(ssh, command) as process:
                    if await _wait_until_ready(process, ready):
                        ready_timeout.reschedule(None)
                        # shield: this node's timeout must not cancel the future the others wait for
                        reason = (await asyncio.shield(refused)).get(result.executor_info.uuid)
                        if reason:
                            return NodeDownload(str(result.executor_info.uuid), alone_mbps, None, reason)
                        process.stdin.write("go\n")
                    completed = await process.wait()
        mbps, error = parse_download(str(completed.stdout or ""))
        if mbps is None and completed.stderr:
            error = str(completed.stderr).strip()[-_ERROR_CHARS:]
    except Exception as failure:  # noqa: BLE001 — an unmeasured node is a row with its reason
        error = repr(failure)[:_ERROR_CHARS]
    finally:
        if not ready.done():
            ready.set_result(False)
    return NodeDownload(str(result.executor_info.uuid), alone_mbps, mbps, error)


async def measure_together(
    nodes: list[JobResult], pkey: asyncssh.SSHKey, admit: Callable[[list[JobResult]], AbstractAsyncContextManager[dict[str, str]]]
) -> list[NodeDownload]:
    """`admit` gets the nodes that are ready and answers why one of them does not download."""
    loop = asyncio.get_running_loop()
    refused = loop.create_future()
    ready = [loop.create_future() for _ in nodes]
    async with asyncio.TaskGroup() as group:
        downloads = [
            group.create_task(_measure_node(node, pkey, node_ready, refused))
            for node, node_ready in zip(nodes, ready, strict=True)
        ]
        are_ready = [await node_ready for node_ready in ready]
        async with admit([node for node, is_ready in zip(nodes, are_ready, strict=True) if is_ready]) as reasons:
            refused.set_result(reasons)
    return [download.result() for download in downloads]


def _reasons(downloads: list[NodeDownload]) -> dict[str, str | None]:
    return {download.executor_uuid: download.error for download in downloads}


@contextlib.asynccontextmanager
async def _creates_held_off(redis_service: RedisService, nodes: list[JobResult]) -> AsyncIterator[list[JobResult]]:
    """The nodes whose create lock is held here: a renter's create sets its marks under that lock."""
    locks = [
        redis_service.executor_create_lock(node.executor_info.uuid, ttl_seconds=2 * REDIS_TIMEOUT_SECONDS)
        for node in nodes
    ]
    try:
        async with asyncio.timeout(REDIS_TIMEOUT_SECONDS):
            held = await asyncio.gather(*(lock.acquire(blocking=False) for lock in locks))
        yield [node for node, is_held in zip(nodes, held, strict=True) if is_held]
    finally:
        with contextlib.suppress(TimeoutError):  # a lock ends at its TTL
            async with asyncio.timeout(REDIS_TIMEOUT_SECONDS):
                # one that is not held here answers with an error
                await asyncio.gather(*(lock.release() for lock in locks), return_exceptions=True)


async def _measure_every_due_uplink(
    results: list[JobResult], pkey: asyncssh.SSHKey, log_extra: dict, deadline: float, redis_service: RedisService,
    miner_hotkey: str,
) -> None:
    limit = asyncio.Semaphore(CONCURRENT_UPLINKS)

    async def reason_taken(node: JobResult) -> str | None:
        uuid = node.executor_info.uuid
        pending = await redis_service.get_pending_pods(miner_hotkey, uuid)
        started = await redis_service.get(create_started_at_key(miner_hotkey, uuid))
        if started is not None or any(pod.get(PENDING_RENTER_CREATE) for pod in pending):
            return RENTED
        return "another create or GPU operation runs" if pending else None

    async def taken_of(nodes: list[JobResult]) -> dict[str, str]:
        reasons = await asyncio.gather(*(reason_taken(node) for node in nodes))
        return {node.executor_info.uuid: reason for node, reason in zip(nodes, reasons, strict=True) if reason}

    async def measure(uplink: str, nodes: list[JobResult]) -> None:
        async with limit:
            if deadline - time.monotonic() < UPLINK_SECONDS:
                return
            interval_key = f"shared_uplink_download:{miner_hotkey}:{uplink}"
            if await redis_service.get(interval_key) is not None:
                return
            taken = await taken_of(nodes)
            free = [node for node in nodes if node.executor_info.uuid not in taken]
            left_out = [
                NodeDownload(str(node.executor_info.uuid), _alone_mbps(node), None, taken[node.executor_info.uuid])
                for node in nodes
                if node.executor_info.uuid in taken
            ]
            if len(free) < 2:
                raise RuntimeError(f"fewer than two free nodes: {_reasons(left_out)}")
            has_started = False

            @contextlib.asynccontextmanager
            async def admit(ready: list[JobResult]) -> AsyncIterator[dict[str, str]]:
                nonlocal has_started
                refused = {node.executor_info.uuid: "create lock held" for node in ready}
                async with _creates_held_off(redis_service, ready) as held:
                    for node in held:
                        del refused[node.executor_info.uuid]
                    async with asyncio.timeout(REDIS_TIMEOUT_SECONDS):
                        await redis_service.set(interval_key, "1", ex=INTERVAL_SECONDS)
                        # last, so that nothing is awaited between this read and the start
                        refused |= await taken_of(held)
                    has_started = len(ready) - len(refused) > 1
                    if not has_started:
                        refused = {node.executor_info.uuid: "no second node" for node in ready} | refused
                    yield refused

            try:
                downloads = await measure_together(free, pkey, admit) + left_out
            finally:
                if not has_started:
                    await redis_service.delete(interval_key)
            if not has_started:
                raise RuntimeError(f"fewer than two nodes ready and free: {_reasons(downloads)}")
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
                        )
                        + sum(d.error == RENTED for d in downloads),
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
    """An error never reaches the miner's job."""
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
