"""GpuProofCheck: the commitment, the pick after it, the deadline, and that it only logs."""

from __future__ import annotations

import asyncio
import hashlib
import json
import struct
import subprocess
import sys
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse, RentedPod
from services.redis_service import create_started_at_key
from services.task.checks import gpu_proof as module
from services.task.checks.gpu_proof import GpuProofCheck

from tests.helpers import build_services, build_state, default_executor, make_context

pytestmark = pytest.mark.asyncio
EXECUTOR = default_executor()
NONE_RENTED = RentedExecutorsResponse(executors={})
FILLER = RentedExecutorsResponse(executors={}, all_filler_containers_by_executor={EXECUTOR.uuid: ["filler_1"]})
RENTED = RentedExecutorsResponse(
    executors={
        EXECUTOR.uuid: RentedExecutor(
            miner_hotkey="miner-hotkey",
            executor_ip_address=EXECUTOR.address,
            executor_ip_port=str(EXECUTOR.port),
            pods=[RentedPod(pod_id="p1", container_name="pod_p1")],
        )
    }
)
N, BLOCK_COUNT = 32, 40


def cell(seed: int, row: int, col: int) -> float:
    return float((seed % 97) * row + col)


def block_sum(seed: int, nonce: int, block: int) -> int:
    return (seed ^ nonce) * (block + 1) % 2**64


class FakeLibrary:
    """The validator's two checks, over the formulas the fake node computes."""

    @staticmethod
    def fp16ProofCheckCells(seed, n, k, rounds, count, rows, cols, got, ratio):
        return int(all(got[i] == cell(seed, rows[i], cols[i]) for i in range(count)))

    vramScanBlockExpected = staticmethod(block_sum)


class FakeNode:
    """One card's process. `cheat` names what it does wrong."""

    def __init__(self, cheat: str | None = None):
        self.cheat, self.ops, self.closed, self.out = cheat, [], False, asyncio.StreamReader()
        self.ended, self.killed = asyncio.Event(), False
        self.stdin, self.stdout = SimpleNamespace(write=self.write, write_eof=self.write_eof), self.out

    def write_eof(self):
        if self.cheat != "does not end":
            self.ended.set()

    async def wait_closed(self):
        await self.ended.wait()

    def kill(self):
        self.killed = True

    def close(self):
        # a process still at work is not left behind
        assert self.ended.is_set() or self.killed
        self.closed = True

    def answer(self, payload=b"", **fields):
        self.out.feed_data(json.dumps({"ok": True, **fields, "size": len(payload)}).encode() + b"\n" + payload)

    def commit(self, data: bytes, card_ms: float = 1.0):
        self.list = data
        self.answer(root=hashlib.sha256(data).hexdigest(), card_ms=card_ms)

    def write(self, line: bytes):
        request = json.loads(line)
        op = request.pop("op")
        self.ops.append(op)
        if self.cheat == "old library":
            self.answer(ok=False, error="library")
        elif self.cheat == "huge time" and op == "work":
            self.answer(root="", card_ms=10**400)
        elif self.cheat == "nested answer":
            self.out.feed_data(b"[" * 50_000 + b"\n")
        elif self.cheat != f"silent {op}":
            getattr(self, op)(**request)

    def hello(self):
        self.answer()

    def work(self, seed, n, k, rounds):
        assert rounds <= module.MAX_ROUNDS
        self.c = [[cell(seed, r, c) + (self.cheat == "wrong cells") for c in range(n)] for r in range(n)]
        self.commit(b"".join(hashlib.sha256(self.row(r)).digest() for r in range(n)), card_ms=10.0 * rounds)

    def row(self, r: int) -> bytes:
        return struct.pack(f"<{N}f", *self.c[r])

    def rows(self, rows):
        if self.cheat == "changes a row after the root":
            self.c[rows[0]][0] += 1
        if self.cheat == "changes a digest after the root":
            self.c[rows[0]][0] += 1
            digest = hashlib.sha256(self.row(rows[0])).digest()
            self.list = self.list[: 32 * rows[0]] + digest + self.list[32 * rows[0] + 32 :]
        self.answer(self.list + b"".join(self.row(r) for r in rows))

    def fill(self, seed):
        self.seed = seed
        self.answer(blocks=2**40 if self.cheat == "absurd blocks" else BLOCK_COUNT)

    def read(self, nonce, passes):
        self.passes, digests = [], []
        nonce ^= self.cheat == "reads from a nonce of its own"
        for _ in range(passes):
            sums = [block_sum(self.seed, nonce, b) + (self.cheat == "wrong memory") for b in range(BLOCK_COUNT)]
            self.passes.append(struct.pack(f"<{BLOCK_COUNT}Q", *(s % 2**64 for s in sums)))
            digests.append(hashlib.sha256(self.passes[-1]).digest())
            if self.cheat != "same read for every pass":
                nonce = int.from_bytes(digests[-1][:8], "little")
        self.commit(b"".join(digests))

    def sums(self, picks):
        if self.cheat == "changes a digest of a read after the root":
            self.list = self.list[:-1] + bytes([self.list[-1] ^ 1])
        if self.cheat == "changes a sum after the root":
            self.passes = [sums[:-1] + bytes([sums[-1] ^ 1]) for sums in self.passes]
        self.answer(self.list + b"".join(self.passes[i] for i in picks))


async def run(cheat=None, *, enabled=True, stamp="0", fresh=NONE_RENTED, renting=(False,), first_pass=False, cards=2, open_seconds=0.2, poll=None, created=(None,)):
    """The check's result, its GPU_PROOF_SHADOW fields (None: nothing logged) and the fake cards."""
    nodes: list[FakeNode] = []

    async def create_process(command, **kwargs):
        assert command.startswith(f"CUDA_VISIBLE_DEVICES=GPU-{len(nodes)} ") and kwargs["encoding"] is None
        nodes.append(FakeNode(cheat))
        return nodes[-1]

    renting, created = list(renting), list(created)
    created_key = create_started_at_key("miner-hotkey", EXECUTOR.uuid)

    async def get(key):
        if key != created_key:
            return stamp
        return created.pop(0) if len(created) > 1 else created[0]

    services = build_services()
    services.redis.get = get
    services.redis.set = AsyncMock()
    services.redis.renting_in_progress = AsyncMock(side_effect=poll or (lambda *_: renting.pop(0) if len(renting) > 1 else renting[0]))
    services.backend.get_rented_executors_now = AsyncMock(return_value=fresh)
    state = build_state(gpu_details=[{"uuid": f"GPU-{i}"} for i in range(cards)], rented_data=NONE_RENTED)
    ctx = make_context(services=services, state=state)
    ctx = ctx.model_copy(update={"ssh": SimpleNamespace(create_process=create_process), "config": replace(ctx.config, first_pass=first_pass)})
    with (
        patch.multiple(module, N=N, BLOCK_BYTES=64, ROWS=4, load_library=lambda: FakeLibrary),
        patch.object(module, "task_seconds_left", return_value=700),
        patch.object(module.settings, "GPU_PROOF_SHADOW_ENABLED", enabled),
        patch.object(module.settings, "GPU_PROOF_OPEN_SECONDS", open_seconds),
        patch.object(module.logger, "info") as info,
    ):
        result = await GpuProofCheck().run(ctx)
    # log only, whatever the card did
    assert result.passed and not result.updates and GpuProofCheck.fatal is False
    logged = info.call_args.args[0].extra if info.called else None
    return result, logged, nodes, services.redis.set


async def test_an_honest_node_opens_everything():
    _, logged, nodes, stamped = await run()
    assert logged["cards_ok"] == logged["gpu_count"] == 2
    card = logged["cards"][0]
    assert card["outcome"] == "ok" and card["fp16_tflops"] > 0 and card["read_gb_per_s"] > 0
    # 10 ms a round on the card: the judged run is sized to three seconds
    assert card["rounds"] == 300
    # the pick goes out only after the root of the work it is about
    assert nodes[0].ops == ["hello", "hello", "work", "work", "work", "rows", "fill", "read", "sums"]
    assert all(node.closed for node in nodes) and stamped.await_count == 1


@pytest.mark.parametrize(
    ("cheat", "outcome"),
    [
        ("changes a row after the root", "wrong_rows"),
        ("changes a digest after the root", "wrong_rows"),
        ("wrong cells", "wrong_cells"),
        ("changes a sum after the root", "wrong_sums"),
        ("changes a digest of a read after the root", "wrong_sums"),
        ("wrong memory", "wrong_blocks"),
        ("same read for every pass", "wrong_blocks"),
        ("reads from a nonce of its own", "wrong_blocks"),
        ("silent rows", "rows: late"),
        ("silent sums", "sums: late"),
        ("absurd blocks", "fill: wrong block count"),
        ("old library", "hello: library"),
        ("huge time", "OverflowError"),
        ("nested answer", "RecursionError"),
    ],
)
async def test_a_card_that_does_not_do_the_work_is_logged(cheat, outcome):
    _, logged, nodes, _ = await run(cheat)
    assert [card["outcome"] for card in logged["cards"]] == [outcome] * 2 and logged["cards_ok"] == 0
    assert all(node.closed for node in nodes)


async def test_beside_a_filler_the_memory_is_not_filled():
    _, logged, nodes, _ = await run(fresh=FILLER)
    assert logged["filler"] and logged["cards_ok"] == 2 and "fill" not in nodes[0].ops


@pytest.mark.parametrize(
    "why_not",
    [
        {"enabled": False},
        {"open_seconds": None},
        {"fresh": RENTED},
        {"fresh": None},
        {"renting": [True]},
        {"renting": [False, True]},
        # acknowledged already: the pending mark is gone and the snapshot does not have the pod yet
        {"created": ["1"]},
        {"created": [None, "1"]},
        {"stamp": str(9e12)},
        {"stamp": None},
        {"cards": 0},
    ],
)
async def test_nothing_runs_on_the_node(why_not):
    _, logged, nodes, _ = await run(**why_not)
    assert logged is None and not nodes


@pytest.mark.parametrize("started", [{"renting": [False, False, False, True]}, {"created": [None, None, None, "1"]}])
async def test_it_stops_when_a_rental_starts(started):
    result, logged, nodes, _ = await run("silent work", **started)
    assert logged is None and nodes and all(node.closed for node in nodes)
    assert result.event.what_we_saw["reason"] == "stopped: a rental started"


async def test_it_stops_when_the_rental_state_does_not_answer():
    asked = 0

    async def poll(*_):
        nonlocal asked
        asked += 1
        if asked > 3:
            await asyncio.sleep(60)
        return False

    with patch.object(module, "RENT_ANSWER_SECONDS", 0.05):
        async with asyncio.timeout(5):
            result, logged, nodes, _ = await run("silent work", poll=poll)
    assert logged is None and nodes and all(node.closed for node in nodes)
    assert result.event.what_we_saw["reason"] == "stopped: rental state unknown"


async def test_it_ends_when_redis_loses_a_cancel():
    async def poll(*_):
        try:
            await asyncio.sleep(0.3)
        except asyncio.CancelledError:
            pass
        return False

    async with asyncio.timeout(10):
        _, logged, _, _ = await run(poll=poll)
    assert logged["cards_ok"] == 2


async def test_a_new_node_is_due_on_its_next_run():
    _, _, _, stamped = await run(stamp=None, first_pass=True)
    assert float(stamped.await_args.args[1]) == 0


async def test_a_process_that_does_not_end_is_killed():
    with patch.object(module, "END_SECONDS", 0.05):
        _, _, nodes, _ = await run("does not end")
    assert all(node.killed and node.closed for node in nodes)


async def test_a_failed_card_does_not_leave_the_others_running():
    ended = []

    async def prove_card(ssh, card, *, scan):
        if card == "GPU-0":
            raise ValueError
        try:
            await asyncio.sleep(60)
        finally:
            ended.append(card)

    with patch.object(module, "prove_card", prove_card):
        result, logged, _, _ = await run(cards=3)
    assert logged is None and result.event.what_we_saw["reason"] == "failed to run"
    assert sorted(ended) == ["GPU-1", "GPU-2"]


@pytest.mark.parametrize("ends", ["stdin closed", "time limit"])
async def test_the_node_process_ends_inside_a_library_call(ends):
    # a C call that lasts a minute stands for the CUDA call
    busy = "class Card:\n    def hello(self):\n        reply(ok=True)\n        CDLL(None).sleep(60)\n\n\nmain()"
    source = module.NODE_SOURCE.removesuffix("main()\n") + busy
    if ends == "time limit":
        source = source.replace("MAX_SECONDS = 100", "MAX_SECONDS = 1")
    with subprocess.Popen([sys.executable, "-I", "-c", source], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        process.stdin.write(b'{"op": "hello"}\n')
        process.stdin.flush()
        assert json.loads(process.stdout.readline())["ok"]
        started = time.monotonic()
        if ends == "stdin closed":
            process.stdin.close()
        process.wait(timeout=10)
    assert time.monotonic() - started < 5
