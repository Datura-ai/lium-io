"""USD pay converts to weight through the miner pool the chain really pays, never a constant."""

import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from async_substrate_interface.errors import SubstrateRequestException
from incentive.config import IncentiveConfig
from incentive.policy import ScoringPolicy
from incentive.price_provider import PriceProvider
from incentive.rental_price import RentalPriceIncentive

from clients.subtensor_client import SubtensorClient
from services.const import SECONDS_PER_BLOCK, TEMPO
from tests.helpers import scoring_rates

TAO_PRICE = 400.0
ALPHA_RATE = 0.01
WEIGHTS_9726536 = [0, 0, 1660206966633859584, 5718490662849960960, 11068046444225731071]
# what the chain keeps for a subnet that never set its weights: miner 0.41
DEFAULT_WEIGHTS = [0, 0, 3320329489486196244, 7563207292111677685, 7563207292111677686]


def _storage_read(weights, issuance_rao):
    return [
        (SimpleNamespace(storage_function="SubnetEmissionWeights"), weights),
        (SimpleNamespace(storage_function="SubnetAlphaOutEmission"), issuance_rao),
    ]


@pytest.fixture
def provider():
    client = SubtensorClient.__new__(SubtensorClient)
    client.netuid = 51
    client.get_node = MagicMock()
    client.get_metagraph = MagicMock()
    client.run_chain_read = AsyncMock(side_effect=lambda read, *args, **_: read(*args))
    with patch("incentive.price_provider.SubtensorClient") as client_cls:
        client_cls.get_instance.return_value = client
        provider = PriceProvider()
    provider.get_tao_price = AsyncMock(return_value=TAO_PRICE)
    provider.get_alpha_rate = AsyncMock(return_value=ALPHA_RATE)
    client.get_node.return_value.query_multi.return_value = _storage_read(WEIGHTS_9726536, 1_000_000_000)
    return provider


def _restarted(provider):
    with patch("incentive.price_provider.SubtensorClient") as client_cls:
        client_cls.get_instance.return_value = provider.subtensor_client
        return PriceProvider()


async def _incentive(provider):
    rates = scoring_rates(
        tao_price=await provider.get_tao_price(),
        alpha_rate=await provider.get_alpha_rate(),
        miner_pool_ratio=await provider.get_miner_pool_ratio(),
    )
    return RentalPriceIncentive(IncentiveConfig(), rates, {}, {}, policy=ScoringPolicy.current())


@pytest.mark.asyncio
async def test_the_rental_share_uses_the_chain_miner_pool_not_one_half(provider):
    incentive = await _incentive(provider)

    share = incentive._calculate_rental_share(10.0)

    epoch_emission = TEMPO * TAO_PRICE * ALPHA_RATE
    assert share == pytest.approx(10.0 * TEMPO * SECONDS_PER_BLOCK / 3600 / 0.60 / epoch_emission)
    assert incentive.miner_pool_ratio == pytest.approx(0.60)
    assert not incentive.price_missing


@pytest.mark.asyncio
async def test_a_failed_read_keeps_the_last_good_pool_two_hours_then_scores_nothing(
    provider, monkeypatch
):
    now = [1_000_000.0]
    monkeypatch.setattr("time.time", lambda: now[0])
    assert await provider.get_miner_pool_ratio() == pytest.approx(0.60)

    node = provider.subtensor_client.get_node.return_value
    node.query_multi.side_effect = RuntimeError("chain down")
    now[0] += 899
    assert await provider.get_miner_pool_ratio() == pytest.approx(0.60)
    assert node.query_multi.call_count == 1
    now[0] += 1
    assert await provider.get_miner_pool_ratio() == pytest.approx(0.60)
    assert node.query_multi.call_count == 2
    now[0] += 6299
    assert await provider.get_miner_pool_ratio() == pytest.approx(0.60)

    now[0] += 1
    assert await provider.get_miner_pool_ratio() is None
    incentive = await _incentive(provider)
    assert incentive._calculate_rental_share(10.0) == 0.0
    # price_missing: the validator loop adds nothing this cycle and keeps the weights it has
    assert incentive.price_missing


@pytest.mark.asyncio
@pytest.mark.parametrize("age, expected", [(7199, 0.60), (7200, None)])
async def test_a_restarted_validator_uses_the_saved_pool_for_two_hours(provider, monkeypatch, age, expected):
    now = [1_000_000.0]
    monkeypatch.setattr("time.time", lambda: now[0])
    saved = {}
    redis = SimpleNamespace(get=AsyncMock(side_effect=saved.get), set=AsyncMock(side_effect=saved.__setitem__))
    await provider.get_miner_pool_ratio(redis)
    restarted = _restarted(provider)
    provider.subtensor_client.get_node.return_value.query_multi.side_effect = TimeoutError("handshake")
    now[0] += age

    assert await restarted.get_miner_pool_ratio(redis) == (expected and pytest.approx(expected))


@pytest.mark.asyncio
@pytest.mark.parametrize("get", [{"side_effect": ConnectionError("redis down")}, {"return_value": "not json"}])
async def test_with_no_usable_saved_pool_a_failed_read_scores_nothing(provider, get):
    redis = SimpleNamespace(get=AsyncMock(**get), set=AsyncMock(side_effect=ConnectionError("redis down")))
    restarted = _restarted(provider)
    assert await provider.get_miner_pool_ratio(redis) == pytest.approx(0.60)
    provider.subtensor_client.get_node.return_value.query_multi.side_effect = TimeoutError("handshake")

    assert await restarted.get_miner_pool_ratio(redis) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "weights, issuance",
    [
        (None, 1),
        ([1] * 4, 1),
        ([1] * 6, 1),
        ([0, 0, 0, 0, 0], 1),
        ([-1, 0, 0, 0, 1], 1),
        ([0, 0, 0, 0, 2**64], 1),
        ([0, 0, 0, 0, 1.0], 1),
        ([0, 0, 0, 0, True], 1),
        (WEIGHTS_9726536, True),
        (WEIGHTS_9726536, 0),
        (WEIGHTS_9726536, -1),
        (WEIGHTS_9726536, None),
    ],
)
async def test_a_refused_read_with_no_earlier_value_scores_nothing(provider, weights, issuance):
    provider.subtensor_client.get_node.return_value.query_multi.return_value = _storage_read(weights, issuance)
    incentive = await _incentive(provider)

    assert incentive._calculate_rental_share(10.0) == 0.0
    assert incentive.price_missing
    assert incentive.miner_pool_ratio is None


class _SyncWebsocket:
    """The one sync substrate websocket: a second reader while a read is in recv breaks both reads, as websockets'
    ConcurrencyError ("cannot call recv while another thread is already running recv") does."""

    def __init__(self):
        self._state = threading.Lock()
        self._busy = False
        self._broken = False

    def read(self, value, seconds=0.0):
        with self._state:
            if self._busy:
                self._broken = True
                raise RuntimeError("cannot call recv while another thread is already running recv")
            self._busy, self._broken = True, False
        try:
            time.sleep(seconds)
            if self._broken:
                raise RuntimeError("recv interrupted by a concurrent reader")
            return value
        finally:
            with self._state:
                self._busy = False


def _validator_side_provider(socket, chain_reads_in_thread: bool):
    client = SubtensorClient.__new__(SubtensorClient)
    client._chain_reads_in_thread = chain_reads_in_thread
    client._chain_read_lock = asyncio.Lock()
    client.get_miner_alpha_per_block = lambda: socket.read(0.60, seconds=0.2)
    with patch("incentive.price_provider.SubtensorClient") as client_cls:
        client_cls.get_instance.return_value = client
        provider = PriceProvider()
    provider.get_tao_price = AsyncMock(return_value=TAO_PRICE)
    provider.get_alpha_rate = AsyncMock(return_value=ALPHA_RATE)
    return provider


async def _scored_cycle(chain_reads_in_thread: bool, overlap: bool):
    socket = _SyncWebsocket()
    provider = _validator_side_provider(socket, chain_reads_in_thread)

    async def background_refresh():
        await asyncio.sleep(0.05)
        return await provider.subtensor_client.run_chain_read(socket.read, "miners")

    if overlap:
        incentive, _ = await asyncio.gather(_incentive(provider), background_refresh())
    else:
        incentive = await _incentive(provider)
        await background_refresh()
    return incentive._calculate_rental_share(10.0), incentive


@pytest.mark.asyncio
@pytest.mark.parametrize("chain_reads_in_thread", [False, True])
async def test_a_pool_read_overlapping_the_background_refresh_still_scores_the_cycle(
    chain_reads_in_thread,
):
    sequential_share, sequential = await _scored_cycle(chain_reads_in_thread, overlap=False)
    overlap_share, overlapped = await _scored_cycle(chain_reads_in_thread, overlap=True)

    assert not sequential.price_missing
    # the overlap scores the same cycle with the same weights: no ConcurrencyError, no price_missing
    assert not overlapped.price_missing
    assert overlap_share == pytest.approx(sequential_share)
    assert overlapped.miner_pool_ratio == pytest.approx(0.60)


@pytest.mark.asyncio
async def test_miner_pool_at_block_9726536(provider):
    assert await provider.get_miner_pool_ratio() == pytest.approx(0.60)
    provider.subtensor_client.get_metagraph.assert_not_called()


@pytest.mark.parametrize(
    "weights, issuance, expected",
    [
        (
            [0, 0, 1660206966633859584, 7378739851374582165, 9223329814964014346],
            1_000_000_000,
            0.499997711,
        ),
        (WEIGHTS_9726536, 1_000_000_000, 0.60),
        (WEIGHTS_9726536, 500_000_000, 0.30),
        (WEIGHTS_9726536, 250_000_000, 0.15),
        ([0, 0, 0, 0, 15679732462653118873], 1_000_000_000, 0.85),
    ],
)
def test_miner_allocation_and_issuance_share_one_block(provider, weights, issuance, expected):
    client = provider.subtensor_client
    client.netuid = 7
    node = client.get_node.return_value
    node.query_multi.return_value = _storage_read(weights, issuance)

    assert client.get_miner_alpha_per_block() == pytest.approx(expected)
    node.get_chain_head.assert_called_once_with()
    head = node.get_chain_head.return_value
    assert node.create_storage_key.call_args_list == [
        call("SubtensorModule", "SubnetEmissionWeights", [7], block_hash=head),
        call("SubtensorModule", "SubnetAlphaOutEmission", [7], block_hash=head),
    ]
    node.query_multi.assert_called_once_with([node.create_storage_key.return_value] * 2, block_hash=head)


@pytest.mark.asyncio
async def test_a_node_error_is_a_failed_read_not_the_default_miner_share(provider):
    node = provider.subtensor_client.get_node.return_value
    # on a JSON-RPC error `query` decodes the storage default and `query_multi` raises
    node.query.side_effect = [SimpleNamespace(value=DEFAULT_WEIGHTS), SimpleNamespace(value=1_000_000_000)]
    node.query_multi.side_effect = SubstrateRequestException("Client error: UnknownBlock")

    assert await provider.get_miner_pool_ratio() is None


@pytest.mark.asyncio
async def test_the_values_are_matched_by_storage_name_not_by_answer_order(provider):
    node = provider.subtensor_client.get_node.return_value
    node.query_multi.return_value = _storage_read(WEIGHTS_9726536, 1_000_000_000)[::-1]

    assert await provider.get_miner_pool_ratio() == pytest.approx(0.60)
