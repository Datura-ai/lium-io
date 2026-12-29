import asyncio
import json
import logging
import resource
import statistics
import sys
import time
from typing import BinaryIO

from core.utils import _m, configure_logs_of_other_modules, get_extra_info
from services.executor_connectivity.models import PortPair
from services.node_host import current_node_owner, node_owner, open_public_connection

logger = logging.getLogger(__name__)

# per-operation budgets, started only once the probe holds a socket slot, so a probe queued for a slot is never
# recorded as a dead port without having put a packet on the wire
PROBE_CONNECT_SECONDS = 3
PROBE_READ_SECONDS = 3
# a node's answer is "<token>:<port>"; reading more than this lets a node grow the validator's memory
PROBE_BODY_LIMIT = 256
# the status line and headers (the node's nc answer sends about 80 bytes)
PROBE_HEAD_LIMIT = 4096
# Sockets the probes may hold at once. A wave probes every node's ports together, and with no bound it opened them
# all at once and ran out of file descriptors (Errno 24, 27 Nov). There is no per-node bound: it queued a large
# node's own probes past its batch deadline (review). DAH-7852: a quarter of prod's soft limit let the post-restart
# wave and its re-probes put ~16k probes in flight at once; one process cannot read that many replies inside their
# 3 s budgets, so live ports failed and the re-probes fed the burst (7 Dec, rolled back). Bench, 16000 loopback
# probes: 16384 at once passed 2903 (aiohttp) / 11199 (streams); 4000 at once passed all 16000 either way. Never more
# than a quarter of the soft limit.
PROBE_SOCKETS = 4000
_FD_SOFT_LIMIT = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
MAX_PROBE_SOCKETS = (
    PROBE_SOCKETS if _FD_SOFT_LIMIT == resource.RLIM_INFINITY else min(PROBE_SOCKETS, _FD_SOFT_LIMIT // 4)
)

# Runs in the probe process: the protocol goes over the original stdout, and fd 1 then points at stderr, so a stray
# print or log line in an imported module can never corrupt a reply.
_CHILD_BOOT = """
import importlib, json, os, sys
sys.path[:] = json.loads(sys.argv[1])
replies = os.fdopen(os.dup(1), "wb", buffering=0)
os.dup2(2, 1)
importlib.import_module(sys.argv[2]).child_main(int(sys.argv[3]), sys.stdin.buffer, replies)
"""
# one reply carries a node's whole wave (a result and a duration per port)
_PIPE_LIMIT = 2**24


class ProbeChildGone(Exception):
    """The probe process exited (crash, OOM kill) before it answered a wave."""


class ProbeEngine:
    """The probes themselves, on whatever loop calls them: the probe process's loop in production (see PortTester)."""

    def __init__(self, max_sockets: int | None = None):
        self._max_sockets = max_sockets
        # a probe waits here before it opens its socket, and the probe budget (per connect and per read) starts only
        # after that, so waiting never fails a port
        self._sockets: asyncio.Semaphore | None = None

    async def probe(self, host: str, port: PortPair, token: str) -> bool:
        if self._sockets is None:
            self._sockets = asyncio.Semaphore(self._max_sockets or MAX_PROBE_SOCKETS)
        async with self._sockets:
            return await self._probe_unbounded(host, port, token)

    async def probe_many(self, host: str, ports: list[PortPair], token: str) -> tuple[list[bool], list[float]]:
        durations: list[float] = []

        async def timed(port: PortPair) -> bool:
            started = time.monotonic()
            try:
                return await self.probe(host, port, token)
            finally:
                durations.append(time.monotonic() - started)

        return list(await asyncio.gather(*[timed(p) for p in ports])), durations

    async def _probe_unbounded(self, host: str, port: PortPair, token: str) -> bool:
        """One plain TCP connection and a minimal HTTP request (DAH-7852): an aiohttp request cost the probe process
        about 1.5x the CPU (16000 loopback probes: 8.7 s against 5.9 s). Nothing is kept between probes (no cookie, no
        pooled connection), and a redirect is never followed: the answer at the node's own address counts.
        """
        expected = f"{token}:{port.internal}"
        writer = None
        try:
            # a name is dialled only at the public address it was checked against, a literal only when it is public
            reader, writer = await open_public_connection(
                host, port.external, connect_timeout=PROBE_CONNECT_SECONDS, limit=PROBE_HEAD_LIMIT
            )
            authority = f"[{host}]" if ":" in host and not host.startswith("[") else host
            # HTTP/1.0: the answer is never chunked, and it ends at its Content-Length or when the node closes.
            # Asked for uncompressed, so the cap counts the bytes the node sent
            writer.write(
                f"GET / HTTP/1.0\r\nHost: {authority}:{port.external}\r\nAccept-Encoding: identity\r\n\r\n".encode()
            )
            # one bound for the whole answer: a node dripping a byte at a time cannot hold a shared slot longer (review)
            async with asyncio.timeout(PROBE_READ_SECONDS):
                head = await reader.readuntil(b"\r\n\r\n")
                if not head.startswith(b"HTTP/1."):
                    return False
                length = _content_length(head)
                body = b""
                while len(body) <= PROBE_BODY_LIMIT and (length is None or len(body) < length):
                    chunk = await reader.read(PROBE_BODY_LIMIT + 1 - len(body))
                    if not chunk:
                        break
                    body += chunk
            if len(body) > PROBE_BODY_LIMIT:
                return False
            return body[:length].decode(errors="replace").strip() == expected
        except Exception:
            return False
        finally:
            if writer is not None:
                writer.close()


def _content_length(head: bytes) -> int | None:
    """The answer's Content-Length, None without one; a malformed one raises (the probe fails)."""
    for line in head.split(b"\r\n")[1:]:
        name, _, value = line.partition(b":")
        if name.strip().lower() == b"content-length":
            length = int(value)
            if length < 0:
                raise ValueError("negative Content-Length")
            return length
    return None


def child_main(max_sockets: int, requests: BinaryIO, replies: BinaryIO) -> None:
    """The probe process: one JSON line per request on ``requests``, one JSON line per answered wave on ``replies``.

    Request: {"id", "host", "ports": [[internal, external], ...], "token", "owner"} or {"cancel": id}.
    Reply: {"id", "ok": [bool per port], "durations": [seconds]}. Ends when the validator closes ``requests``.
    """
    # the validator's own logging (JSON, its levels), so the probe process's lines parse like the validator's (review)
    configure_logs_of_other_modules()
    asyncio.run(_serve(ProbeEngine(max_sockets), requests, replies))


async def _serve(engine: ProbeEngine, requests: BinaryIO, replies: BinaryIO) -> None:
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=_PIPE_LIMIT)
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), requests)
    # Replies go out through the loop: a blocking write froze every probe once the pipe buffer (~64 KB) was full,
    # which is when the validator is busy and reads late (review)
    transport, protocol = await loop.connect_write_pipe(asyncio.streams.FlowControlMixin, replies)
    writer = asyncio.StreamWriter(transport, protocol, None, loop)
    waves: dict[int, asyncio.Task] = {}

    async def run(request: dict) -> None:
        try:
            ports = [PortPair(*p) for p in request["ports"]]
            # a hostname node's DNS counts against the miner the validator is probing for, as in its own process
            with node_owner(request.get("owner")):
                ok, durations = await engine.probe_many(request["host"], ports, request["token"])
            writer.write(json.dumps({"id": request["id"], "ok": ok, "durations": durations}).encode() + b"\n")
            await writer.drain()
        finally:
            waves.pop(request["id"], None)

    while line := await reader.readline():
        request = json.loads(line)
        if "cancel" in request:
            if task := waves.pop(request["cancel"], None):
                task.cancel()
        else:
            waves[request["id"]] = asyncio.create_task(run(request))


class PortTester:
    """Tests port connectivity via HTTP, in a probe process of its own.

    Probes never run in the validator's process: on its loop a wave of probe callbacks delayed every other reply
    (Redis replies sat unread), and on a thread of its own the probes waited for the interpreter lock whenever the
    validator was busy, so they ran past their 3 s budgets and live ports counted as dead (review: 138 of 2000 ok).
    The process has its own interpreter and its own file descriptors; the validator only writes a request line and
    reads the answer.
    """

    def __init__(self):
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock: asyncio.Lock | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._waves: dict[int, tuple[asyncio.subprocess.Process, asyncio.Future]] = {}
        self._next_id = 0

    def _child_argv(self) -> list[str]:
        return [sys.executable, "-c", _CHILD_BOOT, json.dumps(sys.path), __name__, str(MAX_PROBE_SOCKETS)]

    async def _child(self) -> asyncio.subprocess.Process:
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            # the process's pipes belong to the loop that started it
            self._loop, self._lock, self._proc = loop, asyncio.Lock(), None
        async with self._lock:
            if self._proc is None:
                proc = await asyncio.create_subprocess_exec(
                    *self._child_argv(), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, limit=_PIPE_LIMIT
                )
                self._proc = proc
                loop.create_task(self._read_replies(proc))
            return self._proc

    async def _read_replies(self, proc: asyncio.subprocess.Process) -> None:
        try:
            while line := await proc.stdout.readline():
                reply = json.loads(line)
                _, future = self._waves.pop(reply["id"], (None, None))
                if future is not None and not future.done():
                    future.set_result((reply["ok"], reply["durations"]))
        except Exception as exc:
            logger.warning(_m(f"port probe process answered garbage: {str(exc)[:100]}", extra=get_extra_info({})))
        finally:
            # the waves it still owed fail clean (every port in them unanswered); the next wave starts a new process
            if self._proc is proc:
                self._proc = None
            for wave_id, (owner, future) in list(self._waves.items()):
                if owner is proc:
                    del self._waves[wave_id]
                    if not future.done():
                        future.set_exception(ProbeChildGone())
            if proc.returncode is None:
                proc.kill()
            await proc.wait()

    async def _wave(self, host: str, ports: list[PortPair], token: str) -> tuple[list[bool], list[float]]:
        proc = await self._child()
        self._next_id += 1
        wave_id = self._next_id
        future = asyncio.get_running_loop().create_future()
        self._waves[wave_id] = (proc, future)
        request = {
            "id": wave_id,
            "host": host,
            "ports": [[p.internal, p.external] for p in ports],
            "token": token,
            "owner": current_node_owner(),
        }
        try:
            try:
                proc.stdin.write(json.dumps(request).encode() + b"\n")
            except ConnectionError as exc:
                raise ProbeChildGone() from exc
            return await future
        finally:
            # still listed: the caller was cancelled (its deadline), so the process stops this wave's probes too
            if self._waves.pop(wave_id, None) is not None and not proc.stdin.is_closing():
                proc.stdin.write(json.dumps({"cancel": wave_id}).encode() + b"\n")

    async def test_one(self, host: str, port: PortPair, token: str) -> bool:
        """Test single port connectivity via HTTP."""
        try:
            results, _ = await self._wave(host, [port], token)
        except ProbeChildGone:
            logger.warning(_m("port probe process exited mid-wave", extra=get_extra_info({})))
            return False
        return results[0]

    async def test_many(
        self,
        host: str,
        ports: list[PortPair],
        token: str,
        log_ctx: dict | None = None,
    ) -> tuple[list[PortPair], list[PortPair]]:
        """Test multiple ports concurrently."""
        wall_started = time.monotonic()
        try:
            results, durations = await self._wave(host, ports, token)
        except ProbeChildGone:
            logger.warning(_m("port probe process exited mid-wave", extra=get_extra_info(log_ctx or {})))
            results, durations = [False] * len(ports), [0.0]
        wall = time.monotonic() - wall_started

        successful = [p for p, ok in zip(ports, results) if ok]
        failed = [p for p, ok in zip(ports, results) if not ok]

        sorted_durations = sorted(durations)
        p95 = sorted_durations[min(int(len(sorted_durations) * 0.95), len(sorted_durations) - 1)]
        logger.info(
            _m(
                f"probed {len(ports)} ports in {wall:.2f}s: {len(successful)} ok, "
                f"per-probe med={statistics.median(sorted_durations):.2f}s p95={p95:.2f}s max={sorted_durations[-1]:.2f}s",
                extra=get_extra_info(log_ctx or {}),
            )
        )
        return successful, failed
