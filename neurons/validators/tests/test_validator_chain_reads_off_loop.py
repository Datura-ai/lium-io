"""The validator's chain calls run off the event loop, one at a time: a slow chain read must not stall the loop's
other tasks (Redis pool waits among them), and the websocket the calls share is never used by two at once."""

import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from clients.subtensor_client import SubtensorClient
from incentive.price_provider import PriceProvider

CALL_SECONDS = 0.3


class _SlowChain:
    """Every chain call blocks for CALL_SECONDS and records how many calls ran at once."""

    def __init__(self, neurons):
        self._guard = threading.Lock()
        self._running = 0
        self.most_at_once = 0
        self.metagraph = self._slow(lambda **_: SimpleNamespace(neurons=neurons, hotkeys=[n.hotkey for n in neurons]))
        self.set_weights = self._slow(lambda **_: (True, "ok"))
        self.tempo = self._slow(lambda _netuid: 360)
        self.subnet = self._slow(lambda **_: SimpleNamespace(price=SimpleNamespace(tao=0.05)))
        self.substrate = SimpleNamespace(
            query=self._slow(lambda *_args, **_kwargs: SimpleNamespace(value=123456)),
            get_block_hash=self._slow(lambda _block: "0xhash"),
        )

    def _slow(self, result):
        def call(*args, **kwargs):
            with self._guard:
                self._running += 1
                self.most_at_once = max(self.most_at_once, self._running)
            try:
                time.sleep(CALL_SECONDS)
                return result(*args, **kwargs)
            finally:
                with self._guard:
                    self._running -= 1

        return call


def _validator_client(monkeypatch, chain: _SlowChain, neurons) -> SubtensorClient:
    client = SubtensorClient.__new__(SubtensorClient)
    client.netuid = 51
    client.version_key = 10000
    client.default_extra = {}
    client.wallet = MagicMock()
    client.redis_service = AsyncMock()
    client.send_weights_to_lium = AsyncMock()
    client.get_miners = AsyncMock(return_value=neurons)
    client._chain_reads_in_thread = True
    client._chain_read_lock = asyncio.Lock()
    monkeypatch.setattr(SubtensorClient, "_subtensor", chain)
    monkeypatch.setattr(
        "clients.subtensor_client.process_weights_for_netuid",
        chain._slow(lambda *, uids, weights, **_: (uids, weights)),
    )
    return client


async def _longest_loop_stall(work):
    """The work's result, and the longest the event loop went without running another task meanwhile."""
    longest, done = 0.0, False

    async def tick():
        nonlocal longest
        last = time.perf_counter()
        while not done:
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            longest, last = max(longest, now - last), now

    ticker = asyncio.create_task(tick())
    await asyncio.sleep(0)  # the ticker is waiting before the work starts, so a work that never yields still counts
    try:
        result = await work
    finally:
        done = True
        await ticker
    return result, longest


@pytest.fixture
def neurons():
    return [SimpleNamespace(uid=2, hotkey="hk", axon_info=SimpleNamespace(ip="192.0.2.2", port=8091, is_serving=True))]


@pytest.mark.asyncio
async def test_setting_weights_does_not_stall_the_event_loop_while_the_chain_answers(monkeypatch, neurons):
    chain = _SlowChain(neurons)
    client = _validator_client(monkeypatch, chain, neurons)

    (accepted, _), stall = await _longest_loop_stall(
        client.set_weights(miner_scores={"hk": 1.0}, wait_for_inclusion=True)
    )

    assert accepted is True
    assert stall < CALL_SECONDS / 2


@pytest.mark.asyncio
async def test_a_chain_read_queued_during_the_submission_does_not_date_its_inclusion_late(monkeypatch, neurons):
    """Review 6305462817: the inclusion block was read in a chain call of its own after the submission, so a read
    another task queued meanwhile ran first, and a block a tempo late put the epoch on the previous submission."""
    from tests.test_settlement_submission import WINDOW, _validator

    chain = _SlowChain(neurons)
    chain.block = 115920
    chain.substrate.query = chain._slow(lambda *_args, **_kwargs: SimpleNamespace(value=chain.block))
    validator = _validator(window=WINDOW, accepted=True)
    client = _validator_client(monkeypatch, chain, neurons)
    validator.subtensor_client = client
    loop = asyncio.get_running_loop()
    other_reads: list[asyncio.Future] = []

    def a_tempo_passes():
        chain.block += 361
        return chain.block

    def submit(**_):
        # another task's chain read, queued while the submission holds the websocket
        loop.call_soon_threadsafe(lambda: other_reads.append(asyncio.ensure_future(client.run_chain_read(a_tempo_passes))))
        return True, "ok"

    chain.set_weights = chain._slow(submit)
    landed_at = chain.block

    await validator.submit_settled_window()
    await asyncio.gather(*other_reads)

    assert other_reads
    _, reported_block = validator.backend_client.report_settled_weights_result.await_args.args
    assert reported_block == landed_at


@pytest.mark.asyncio
async def test_the_validators_chain_calls_never_share_the_websocket(monkeypatch, neurons):
    chain = _SlowChain(neurons)
    client = _validator_client(monkeypatch, chain, neurons)
    prices = PriceProvider.__new__(PriceProvider)
    prices.subtensor_client = client

    _, stall = await _longest_loop_stall(
        asyncio.gather(
            prices._get_alpha_rate(),
            client.set_weights(miner_scores={"hk": 1.0}, wait_for_inclusion=True),
            client.should_set_weights(),
            client.get_time_from_block(100),
        )
    )

    assert chain.most_at_once == 1
    assert stall < CALL_SECONDS / 2
