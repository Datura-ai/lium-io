"""The validator's chain calls run off the event loop, one at a time: a slow chain read must not stall the loop's
other tasks (Redis pool waits among them), and the websocket the calls share is never used by two at once."""

import asyncio
import contextlib
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from clients.subtensor_client import SubtensorClient
from incentive.price_provider import PriceProvider

CALL_SECONDS = 0.3


class _SlowChain:
    """Simulate chain latency and record how many calls ran at once."""

    def __init__(self, neurons, *, call_seconds: float = CALL_SECONDS):
        self._call_seconds = call_seconds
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
                if self._call_seconds:
                    time.sleep(self._call_seconds)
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
async def test_a_chain_that_moves_on_after_the_submission_does_not_date_its_inclusion_late(monkeypatch, neurons):
    """Reviews 6305462817 and 6306442047: the inclusion block was the chain head read after the submission, so a chain
    that had moved on by then (a queued read ran first, or blocks passed) put the epoch on the previous submission."""
    from tests.test_settlement_submission import WINDOW, _validator

    chain = _SlowChain(neurons, call_seconds=0)
    chain.block, chain.last_update = 115920, 115000
    storage = {"Uids": lambda: 2, "LastUpdate": lambda: [0, 0, chain.last_update]}
    chain.substrate.query = chain._slow(
        lambda _module, name, _params: SimpleNamespace(value=storage.get(name, lambda: chain.block)())
    )
    validator = _validator(window=WINDOW, accepted=True)
    validator.settlement.subtensor_client = _validator_client(monkeypatch, chain, neurons)
    landed_at = chain.block

    def submit(**_):
        chain.last_update = chain.block  # included here
        chain.block += 361  # and the chain moves on before any later read
        return True, "ok"

    chain.set_weights = chain._slow(submit)

    await validator.settlement.submit_settled_window(validator.active_hotkeys)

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


@pytest.mark.asyncio
async def test_weights_prepared_during_a_redial_go_through_the_replacement_client(monkeypatch, neurons):
    """Review on lio#2868: a redial in a thread leaves no client until it connects, so weight preparation must
    read the client inside its own chain read (behind the redial), not before it."""
    chain = _SlowChain(neurons)
    client = _validator_client(monkeypatch, chain, neurons)
    seen = []
    monkeypatch.setattr(
        "clients.subtensor_client.process_weights_for_netuid",
        lambda *, uids, weights, subtensor, **_: (seen.append(subtensor), (uids, weights))[1],
    )

    def redial():
        SubtensorClient._subtensor = None
        time.sleep(CALL_SECONDS)
        SubtensorClient._subtensor = chain

    redials = []

    async def publish_while_the_client_is_replaced(*_):
        redials.append(asyncio.create_task(client.run_chain_read(redial)))
        await asyncio.sleep(CALL_SECONDS / 3)

    client.redis_service.publish = publish_while_the_client_is_replaced

    accepted, _ = await client.set_weights(miner_scores={"hk": 1.0})
    await redials[0]

    assert accepted is True
    assert seen == [chain]


@pytest.mark.asyncio
async def test_the_connectors_redial_to_a_hanging_endpoint_does_not_stall_the_event_loop(monkeypatch, neurons):
    """21 Dec P0: the warm-up dialled a stalled archive proxy on the loop for 64 s, so the backend's pings and the
    connector lead renewal could not run; the connector lost its lead and exited."""
    chain = _SlowChain(neurons)
    client = _validator_client(monkeypatch, chain, neurons)
    monkeypatch.setattr(SubtensorClient, "_subtensor", None)
    client._endpoint_cursor = MagicMock(**{"move_to_first_ready_endpoint.return_value": False})
    client.sync_evm_address_maps = AsyncMock()

    def hanging_dial():
        time.sleep(CALL_SECONDS)
        SubtensorClient._subtensor = chain

    client.initialize_subtensor = hanging_dial

    async def warm_up_until_dialled():
        warm_up = asyncio.create_task(client._warm_up_subtensor())
        try:
            async with asyncio.timeout(5):
                while not client.get_miners.await_count:
                    await asyncio.sleep(0.01)
        finally:
            warm_up.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await warm_up

    _, stall = await _longest_loop_stall(warm_up_until_dialled())

    assert stall < CALL_SECONDS / 2


@pytest.mark.asyncio
@pytest.mark.parametrize("last_update, due", [(640, True), (641, False), (ConnectionError("chain read failed"), False)])
async def test_weights_are_due_a_tempo_after_the_last_ones_and_never_on_a_failed_read(monkeypatch, last_update, due):
    client = _validator_client(monkeypatch, _SlowChain([], call_seconds=0), [])
    client.get_current_block = MagicMock(return_value=1000)
    client.get_weights_rate_limit = MagicMock(return_value=100)
    node = MagicMock()
    read = last_update if isinstance(last_update, Exception) else SimpleNamespace(value=[last_update])
    node.query.side_effect = [SimpleNamespace(value=0), read]  # our uid, then LastUpdate
    client.get_node = MagicMock(return_value=node)

    assert await client.should_set_weights() is due
