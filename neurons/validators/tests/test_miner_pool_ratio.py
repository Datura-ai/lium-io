"""USD pay converts to weight through the miner pool the chain really pays, read from the metagraph, never a constant."""

import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import incentive.price_provider as price_provider_module
from clients.subtensor_client import SubtensorClient
from incentive.config import IncentiveConfig
from incentive.policy import ScoringPolicy
from incentive.price_provider import PriceProvider
from incentive.rental_price import RentalPriceIncentive
from services.const import SECONDS_PER_BLOCK, TEMPO
from tests.helpers import scoring_rates

TAO_PRICE = 400.0
ALPHA_RATE = 0.01
# SN51 since 9 Dec: every miner's emission over its incentive is 163.8 alpha per epoch, 0.455 per block
POOL_PER_EPOCH = 163.8


def miner_pool_ratio(metagraph):
    return price_provider_module.miner_pool_ratio(metagraph.E, metagraph.I, metagraph.D)


def _metagraph(pool_per_epoch=POOL_PER_EPOCH, second_miner_pool=None):
    incentive = [0.6, 0.3, 0.1, 0.0, 0.001, 0.05]
    dividends = [0.0, 0.0, 0.0, 0.7, 0.0, 0.0]
    pools = [pool_per_epoch, second_miner_pool or pool_per_epoch, pool_per_epoch]
    # uid 3 is a validator (dividends only), uid 4 has too little incentive for its u16 rounding to be trusted,
    # uid 5 has incentive but drew no emission this epoch (its E/I of 0 must not trip the spread check)
    emission = [i * p for i, p in zip(incentive, pools)] + [163.8, 0.5, 0.0]
    return SimpleNamespace(E=emission, I=incentive, D=dividends)


@pytest.fixture
def provider():
    client = MagicMock()
    client.run_chain_read = AsyncMock(side_effect=lambda read, *args, **_: read(*args))
    with patch("incentive.price_provider.SubtensorClient") as client_cls:
        client_cls.get_instance.return_value = client
        provider = PriceProvider()
    provider.get_tao_price = AsyncMock(return_value=TAO_PRICE)
    provider.get_alpha_rate = AsyncMock(return_value=ALPHA_RATE)
    provider.subtensor_client.get_metagraph.return_value = _metagraph()
    return provider


async def _incentive(provider):
    rates = scoring_rates(
        tao_price=await provider.get_tao_price(),
        alpha_rate=await provider.get_alpha_rate(),
        miner_pool_ratio=await provider.get_miner_pool_ratio(),
    )
    return RentalPriceIncentive(IncentiveConfig(), rates, {}, {}, policy=ScoringPolicy.current())


def test_the_miner_pool_is_the_emission_per_incentive_of_pure_miners_over_tempo():
    assert miner_pool_ratio(_metagraph()) ==pytest.approx(POOL_PER_EPOCH / TEMPO)
    assert POOL_PER_EPOCH / TEMPO == pytest.approx(0.455)


@pytest.mark.asyncio
async def test_the_rental_share_uses_the_chain_miner_pool_not_one_half(provider):
    incentive = await _incentive(provider)

    share = incentive._calculate_rental_share(10.0)

    epoch_emission = TEMPO * TAO_PRICE * ALPHA_RATE
    assert share == pytest.approx(10.0 * TEMPO * SECONDS_PER_BLOCK / 3600 / 0.455 / epoch_emission)
    assert incentive.miner_pool_ratio == pytest.approx(0.455)
    assert not incentive.price_missing


def test_miners_that_disagree_by_more_than_two_percent_are_refused():
    with pytest.raises(ValueError, match="disagrees"):
        miner_pool_ratio(_metagraph(second_miner_pool=POOL_PER_EPOCH * 1.03))


@pytest.mark.parametrize("pool_per_epoch", [60.0, 300.0])
def test_a_pool_outside_0p2_to_0p8_per_block_is_refused(pool_per_epoch):
    with pytest.raises(ValueError, match="outside"):
        miner_pool_ratio(_metagraph(pool_per_epoch))


@pytest.mark.asyncio
async def test_a_failed_read_keeps_the_last_good_pool_two_hours_then_scores_nothing(provider, monkeypatch):
    now = [1_000_000.0]
    monkeypatch.setattr("time.time", lambda: now[0])
    assert await provider.get_miner_pool_ratio() == pytest.approx(0.455)

    provider.subtensor_client.get_metagraph.side_effect = RuntimeError("chain down")
    now[0] += 3600
    assert await provider.get_miner_pool_ratio() == pytest.approx(0.455)

    now[0] += 3601
    assert await provider.get_miner_pool_ratio() is None
    incentive = await _incentive(provider)
    assert incentive._calculate_rental_share(10.0) == 0.0
    # price_missing: the validator loop adds nothing this cycle and keeps the weights it has
    assert incentive.price_missing


@pytest.mark.asyncio
async def test_a_refused_read_with_no_earlier_value_scores_nothing(provider):
    provider.subtensor_client.get_metagraph.return_value = _metagraph(second_miner_pool=POOL_PER_EPOCH * 1.1)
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
    client.get_metagraph = lambda: socket.read(_metagraph(), seconds=0.2)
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
async def test_a_pool_read_overlapping_the_background_refresh_still_scores_the_cycle(chain_reads_in_thread):
    sequential_share, sequential = await _scored_cycle(chain_reads_in_thread, overlap=False)
    overlap_share, overlapped = await _scored_cycle(chain_reads_in_thread, overlap=True)

    assert not sequential.price_missing
    # the overlap scores the same cycle with the same weights: no ConcurrencyError, no price_missing
    assert not overlapped.price_missing
    assert overlap_share == pytest.approx(sequential_share)
    assert overlapped.miner_pool_ratio == pytest.approx(0.455)
