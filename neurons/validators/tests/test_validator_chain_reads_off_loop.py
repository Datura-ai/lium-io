"""The validator's chain calls run off the event loop, one at a time: a slow chain read must not stall the loop's
other tasks (Redis pool waits among them), and the websocket the calls share is never used by two at once."""

import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from clients.subtensor_client import SubtensorClient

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


@pytest.fixture
def neurons():
    return [SimpleNamespace(uid=2, hotkey="hk", axon_info=SimpleNamespace(ip="192.0.2.2", port=8091, is_serving=True))]


@pytest.mark.asyncio
@pytest.mark.parametrize("last_update, due", [(640, True), (641, False), (ConnectionError("chain read failed"), False)])
async def test_weights_are_due_a_tempo_after_the_last_ones_and_never_on_a_failed_read(monkeypatch, last_update, due):
    client = _validator_client(monkeypatch, _SlowChain([], call_seconds=0), [])
    client.get_current_block = MagicMock(return_value=1000)
    client.get_weights_rate_limit = MagicMock(return_value=100)
    client.get_my_uid = MagicMock(return_value=0)
    node = MagicMock()
    node.query.side_effect = [last_update if isinstance(last_update, Exception) else SimpleNamespace(value=[last_update])]
    client.get_node = MagicMock(return_value=node)

    assert await client.should_set_weights() is due
