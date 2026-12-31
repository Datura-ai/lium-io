from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import secrets
import shlex
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from ctypes import CDLL, POINTER, byref, c_double, c_float, c_int, c_ulonglong
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import asyncssh

from core.config import settings
from core.utils import _m, get_extra_info
from services import executor_payload
from services.redis_service import create_started_at_key

from ..messages import GpuProofMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .idle_disk_write import _has_filler, _node_fraction_of_day
from .task_time import task_seconds_left

logger = logging.getLogger(__name__)
_rng = secrets.SystemRandom()

NODE_SOURCE = (Path(__file__).resolve().parents[3] / "miner_jobs" / "gpu_proof.py").read_text()
LIBRARY = "/usr/lib/libdmcompverify.so"
INTERVAL_SECONDS = 24 * 3600
_REDIS_PREFIX = "gpu_proof"

# C is N x N fp32 (256 MiB), so the matrix half also fits beside a filler
N = 8192
K = 2048
MAX_ROUNDS = 2048  # the library's cap
FIRST_ROUNDS = 17
# the judged run lasts about this long on the validator's clock, well above an SSH round trip
TARGET_SECONDS = 3.0
ROWS = 16
CELLS_PER_ROW = 2
BLOCK_BYTES = 1 << 20
BLOCKS = 8
# one read of a fast card's memory takes less than many round trips
READ_PASSES = 16
PASSES_CHECKED = 2
# more than any card's memory; the node reports the count
MAX_BLOCKS = 1 << 19

STEP_SECONDS = 60
CARD_SECONDS = 90
# how long a card's process may take to end once its stdin is closed
END_SECONDS = 5
# how long the test runs on without knowing whether a rental has started
RENT_ANSWER_SECONDS = 2
# one SSH channel per card; OpenSSH allows 10 per connection
MAX_CONCURRENT_CARDS = 8
# what the rental probe, scoring and the rest of the run still need after this check
_RESERVE_SECONDS = 360
# one core at most for checking, however many nodes finish together
_CHECK_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu-proof")


class GpuProofCheck:
    """Each claimed card does fp16 matrix work and full reads of its memory, timed by the validator. Log only.

    A card commits to the whole result (a root) before the validator picks the rows, cells, reads and memory blocks it
    checks, and must open them within GPU_PROOF_OPEN_SECONDS. The figures count the whole time from request to root,
    so a node can only lower them. Once a day per node at its own phase, a new node on its first scored run; never
    on a rented node, and it stops when a rental starts. Beside a filler only the matrix half runs. Always passes:
    GPU_PROOF_SHADOW is the only output.
    """

    check_id = "gpu.validate.proof"
    fatal = False

    async def run(self, ctx: Context) -> CheckResult:
        what: dict = {}
        try:
            what["reason"] = await self._measure(ctx)
        except Exception as exc:  # noqa: BLE001 - log only: nothing it hits may change the result
            logger.warning(_m("GPU proof failed to run", extra=get_extra_info({**ctx.default_extra, "error": repr(exc)[:200]})))
            what["reason"] = "failed to run"
        return CheckResult(passed=True, event=render_message(Msg.LOGGED, ctx=ctx, check_id=self.check_id, what=what))

    async def _measure(self, ctx: Context) -> str:
        if not settings.GPU_PROOF_SHADOW_ENABLED or not settings.GPU_PROOF_OPEN_SECONDS:
            return "off"
        if load_library() is None:
            return "library without the proof"
        redis, uuid = ctx.services.redis, ctx.executor.uuid
        key = f"{_REDIS_PREFIX}:{ctx.miner_hotkey}:{uuid}"
        raw, now = await redis.get(key), time.time()
        if raw is None:
            # a new node is due on its next run; the others spread over a day, so a deploy does not start them together
            due_since = 0 if ctx.config.first_pass else now - _node_fraction_of_day(ctx) * INTERVAL_SECONDS
            await redis.set(key, str(due_since), ex=2 * INTERVAL_SECONDS)
            return "first sight"
        if now < float(raw) + INTERVAL_SECONDS:
            return "not due"
        cards = [d["uuid"] for d in ctx.state.gpu_details if isinstance(d, dict) and isinstance(d.get("uuid"), str)]
        if not cards:
            return "no card uuids"
        waves = math.ceil(len(cards) / MAX_CONCURRENT_CARDS)
        if task_seconds_left(ctx) < _RESERVE_SECONDS + waves * CARD_SECONDS:
            return "no time left"
        # before the snapshot too: a create that ends while it is read is in neither the snapshot nor the pending marks
        if await _rent_in_progress(ctx):
            return "rent in progress"
        fresh = await ctx.services.backend.get_rented_executors_now()
        if fresh is None:
            return "rented state unknown"
        rented = fresh.executors.get(uuid)
        if rented is not None and rented.pods:
            return "rented"
        if await _rent_in_progress(ctx):
            return "rent in progress"
        filler = _has_filler(ctx.state.rented_data, ctx) or _has_filler(fresh, ctx)

        await redis.set(key, str(now), ex=2 * INTERVAL_SECONDS)
        gate = asyncio.Semaphore(MAX_CONCURRENT_CARDS)

        async def one(card: str) -> CardProof:
            async with gate:
                return await prove_card(ctx.ssh, card, scan=not filler)

        tasks = [asyncio.ensure_future(one(card)) for card in cards]
        work = asyncio.gather(*tasks)
        try:
            while not work.done():
                asked = asyncio.ensure_future(_rent_in_progress(ctx))
                await asyncio.wait({asked}, timeout=RENT_ANSWER_SECONDS)
                if not asked.done():
                    asked.cancel()  # not awaited: the Redis client can lose a cancel, and the check would hang
                    return "stopped: rental state unknown"
                if asked.result():
                    return "stopped: a rental started"
                await asyncio.wait({work}, timeout=1)
            proofs = work.result()
        finally:
            # each card by itself: cancelling a gather that has failed leaves its other tasks running
            for task in tasks:
                task.cancel()
            await asyncio.gather(work, *tasks, return_exceptions=True)

        loop = asyncio.get_running_loop()
        results = [await loop.run_in_executor(_CHECK_POOL, judge, load_library(), proof) for proof in proofs]
        logger.info(
            _m(
                "GPU_PROOF_SHADOW",
                extra=get_extra_info(
                    {
                        **ctx.default_extra,
                        "gpu_model": ctx.state.gpu_model,
                        "gpu_count": len(cards),
                        "filler": filler,
                        "cards_ok": sum(r["outcome"] == "ok" for r in results),
                        "cards": results,
                    }
                ),
            )
        )
        return "measured"


async def _rent_in_progress(ctx: Context) -> bool:
    """A create that runs, or a renter's create of the last minutes: its stamp outlives the pending mark, which is gone
    once the create is acknowledged, maybe before the rental data has the pod."""
    redis, uuid = ctx.services.redis, ctx.executor.uuid
    return (
        await redis.renting_in_progress(ctx.miner_hotkey, uuid)
        or await redis.get(create_started_at_key(ctx.miner_hotkey, uuid)) is not None
    )


@dataclass
class CardProof:
    """What one card sent and when; `error` is set when it did not get to the end."""

    error: str | None = None
    round_trip_seconds: float | None = None
    seed: int = 0
    rounds: int = 0
    work_seconds: float | None = None
    work_card_ms: float | None = None
    work_root: str = ""
    rows: list[int] = field(default_factory=list)
    cols: list[int] = field(default_factory=list)
    work_list: bytes = b""
    row_bytes: bytes = b""
    fill_seed: int = 0
    nonce: int = 0
    fill_seconds: float | None = None
    blocks: int = 0
    read_seconds: float | None = None
    read_card_ms: float | None = None
    read_root: str = ""
    passes: list[int] = field(default_factory=list)
    read_list: bytes = b""
    sums: bytes = b""


class _NodeError(Exception):
    pass


class _Session:
    """Requests to one card's process, each timed from the request to its answer line."""

    def __init__(self, process: asyncssh.SSHClientProcess):
        self.process = process

    async def ask(self, op: str, *, size: int = 0, timeout: float = STEP_SECONDS, **request) -> tuple[dict, bytes, float]:
        async def exchange() -> tuple[dict, bytes, float]:
            started = time.perf_counter()
            self.process.stdin.write(json.dumps({"op": op, **request}).encode() + b"\n")
            line = await self.process.stdout.readline()
            seconds = time.perf_counter() - started
            try:
                answer = json.loads(line)
            except ValueError:
                raise _NodeError(f"{op}: no answer") from None
            if not isinstance(answer, dict) or answer.get("ok") is not True:
                error = answer.get("error") if isinstance(answer, dict) else None
                raise _NodeError(f"{op}: {str(error)[:100]}")
            if answer.get("size") != size:
                raise _NodeError(f"{op}: wrong size")
            return answer, await self.process.stdout.readexactly(size), seconds

        try:
            async with asyncio.timeout(timeout):
                return await exchange()
        except TimeoutError:
            raise _NodeError(f"{op}: late") from None
        except (asyncio.IncompleteReadError, asyncssh.Error, OSError) as exc:
            raise _NodeError(f"{op}: {type(exc).__name__}") from None


async def prove_card(ssh: asyncssh.SSHClientConnection, card: str, *, scan: bool) -> CardProof:
    proof = CardProof()
    command = (
        f"CUDA_VISIBLE_DEVICES={shlex.quote(card)} "
        f"{shlex.quote(executor_payload.EXECUTOR_PYTHON)} -I -c {shlex.quote(NODE_SOURCE)}"
    )
    process = None
    try:
        async with asyncio.timeout(CARD_SECONDS):
            process = await ssh.create_process(command, encoding=None, request_pty=False, stderr=asyncssh.DEVNULL)
            await _exchange(_Session(process), proof, scan)
    except _NodeError as exc:
        proof.error = str(exc)
    except Exception as exc:  # noqa: BLE001 - whatever a node answers is the outcome of this card only
        proof.error = type(exc).__name__
    finally:
        if process is not None:
            await _end(process)
    return proof


async def _end(process: asyncssh.SSHClientProcess) -> None:
    """Closing stdin ends the process on the node, and with it the memory it holds; wait until it has ended."""
    try:
        process.stdin.write_eof()
        async with asyncio.timeout(END_SECONDS):
            await process.wait_closed()
    except TimeoutError:
        process.kill()
    except (asyncssh.Error, OSError):
        pass  # the connection is gone; the process has its own time limit
    finally:
        process.close()


async def _exchange(node: _Session, proof: CardProof, scan: bool) -> None:
    await node.ask("hello")
    proof.round_trip_seconds = (await node.ask("hello"))[2]

    async def work(rounds: int) -> float:
        proof.seed, proof.rounds = secrets.randbits(64), rounds
        answer, _, seconds = await node.ask("work", seed=proof.seed, n=N, k=K, rounds=rounds)
        proof.work_root, proof.work_card_ms = str(answer.get("root")), _number(answer.get("card_ms"))
        return seconds

    # The first run warms the card up, the second sizes the judged one by the card's own time. A node that reports a
    # false time gets less work or more, and its figure, work over the whole time of the judged run, falls either way.
    await work(1)
    await work(FIRST_ROUNDS)
    per_round = max((proof.work_card_ms or 0) / 1000 / FIRST_ROUNDS, TARGET_SECONDS / MAX_ROUNDS)
    proof.work_seconds = await work(max(FIRST_ROUNDS, int(TARGET_SECONDS / per_round)))
    rows = _rng.sample(range(N), ROWS)
    _, payload, _ = await node.ask("rows", rows=rows, size=32 * N + ROWS * 4 * N, timeout=settings.GPU_PROOF_OPEN_SECONDS)
    proof.work_list, proof.row_bytes = payload[: 32 * N], payload[32 * N :]
    proof.rows = [row for row in rows for _ in range(CELLS_PER_ROW)]
    proof.cols = [_rng.randrange(N) for _ in proof.rows]
    if not scan:
        return

    proof.fill_seed, proof.nonce = secrets.randbits(64), secrets.randbits(64)
    answer, _, proof.fill_seconds = await node.ask("fill", seed=proof.fill_seed)
    blocks = answer.get("blocks")
    if type(blocks) is not int or not 0 < blocks <= MAX_BLOCKS:
        raise _NodeError("fill: wrong block count")
    answer, _, proof.read_seconds = await node.ask("read", nonce=proof.nonce, passes=READ_PASSES)
    proof.read_root, proof.read_card_ms = str(answer.get("root")), _number(answer.get("card_ms"))
    # read 0 always: it is the one that starts from the validator's nonce
    picks, listed = [0, *_rng.sample(range(1, READ_PASSES), PASSES_CHECKED)], 32 * READ_PASSES
    _, payload, _ = await node.ask("sums", picks=picks, size=listed + len(picks) * 8 * blocks, timeout=settings.GPU_PROOF_OPEN_SECONDS)
    proof.passes, proof.read_list, proof.sums, proof.blocks = picks, payload[:listed], payload[listed:], blocks


def judge(library: CDLL, proof: CardProof) -> dict:
    """The log fields of one card. `outcome` is ok, wrong_* or the error that ended the session."""
    result = {
        "outcome": proof.error or "ok",
        "round_trip_seconds": _rounded(proof.round_trip_seconds),
        "rounds": proof.rounds,
        "work_seconds": _rounded(proof.work_seconds),
        "work_card_ms": _rounded(proof.work_card_ms),
    }
    if proof.row_bytes:
        result["fp16_tflops"] = _rounded(2.0 * N * N * K * proof.rounds / proof.work_seconds / 1e12)
        if not _rows_open(proof):
            return {**result, "outcome": "wrong_rows"}
        row_values = [struct.unpack_from("<f", proof.row_bytes, 4 * (i // CELLS_PER_ROW * N + col))[0] for i, col in enumerate(proof.cols)]
        count, ratio = len(proof.rows), c_double()
        cells = c_int * count
        exact = library.fp16ProofCheckCells(
            proof.seed, N, K, proof.rounds, count, cells(*proof.rows), cells(*proof.cols), (c_float * count)(*row_values), byref(ratio)
        )  # fmt: skip
        result["error_ratio"] = _rounded(ratio.value)
        if exact != 1:
            return {**result, "outcome": "wrong_cells"}
    if proof.sums:
        result.update(
            vram_gb=_rounded(proof.blocks * BLOCK_BYTES / 1e9),
            fill_seconds=_rounded(proof.fill_seconds),
            read_seconds=_rounded(proof.read_seconds),
            read_card_ms=_rounded(proof.read_card_ms),
            read_gb_per_s=_rounded(READ_PASSES * proof.blocks * BLOCK_BYTES / proof.read_seconds / 1e9),
        )
        if hashlib.sha256(proof.read_list).hexdigest() != proof.read_root:
            return {**result, "outcome": "wrong_sums"}
        digests = [proof.read_list[i : i + 32] for i in range(0, len(proof.read_list), 32)]
        for i, picked in enumerate(proof.passes):
            sums = proof.sums[8 * proof.blocks * i : 8 * proof.blocks * (i + 1)]
            if hashlib.sha256(sums).digest() != digests[picked]:
                return {**result, "outcome": "wrong_sums"}
            nonce = int.from_bytes(digests[picked - 1][:8], "little") if picked else proof.nonce
            for block in _rng.sample(range(proof.blocks), min(BLOCKS, proof.blocks)):
                if struct.unpack_from("<Q", sums, 8 * block)[0] != library.vramScanBlockExpected(proof.fill_seed, nonce, block):
                    return {**result, "outcome": "wrong_blocks"}
    return result


def _rows_open(proof: CardProof) -> bool:
    """The opened rows are the ones behind the root the node sent before the pick."""
    if hashlib.sha256(proof.work_list).hexdigest() != proof.work_root:
        return False
    return all(
        hashlib.sha256(proof.row_bytes[4 * N * i : 4 * N * (i + 1)]).digest() == proof.work_list[32 * row : 32 * (row + 1)]
        for i, row in enumerate(proof.rows[::CELLS_PER_ROW])
    )


@cache
def load_library() -> CDLL | None:
    """The validator's copy, or None when it is older than the proof."""
    try:
        library = CDLL(LIBRARY)
        library.fp16ProofCheckCells.argtypes = [
            c_ulonglong, c_int, c_int, c_int, c_int, POINTER(c_int), POINTER(c_int), POINTER(c_float), POINTER(c_double),
        ]  # fmt: skip
        library.vramScanBlockExpected.argtypes = [c_ulonglong, c_ulonglong, c_ulonglong]
        library.vramScanBlockExpected.restype = c_ulonglong
    except (OSError, AttributeError):
        return None
    return library


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 4)
