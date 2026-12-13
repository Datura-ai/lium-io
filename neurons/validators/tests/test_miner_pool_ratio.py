"""USD pay converts to weight through the miner pool the chain really pays, read from the metagraph, never a constant."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import incentive.price_provider as price_provider_module
from incentive.config import IncentiveConfig
from incentive.price_provider import PriceProvider
from incentive.rental_price import RentalPriceIncentive
from services.const import SECONDS_PER_BLOCK, TEMPO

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
    with patch("incentive.price_provider.SubtensorClient") as client_cls:
        client_cls.get_instance.return_value = MagicMock()
        provider = PriceProvider()
    provider.get_tao_price = AsyncMock(return_value=TAO_PRICE)
    provider.get_alpha_rate = AsyncMock(return_value=ALPHA_RATE)
    provider.subtensor_client.get_metagraph.return_value = _metagraph()
    return provider


def _incentive(provider):
    incentive = RentalPriceIncentive(IncentiveConfig(), AsyncMock(), {}, {})
    incentive.price_provider = provider
    return incentive


def test_the_miner_pool_is_the_emission_per_incentive_of_pure_miners_over_tempo():
    assert miner_pool_ratio(_metagraph()) ==pytest.approx(POOL_PER_EPOCH / TEMPO)
    assert POOL_PER_EPOCH / TEMPO == pytest.approx(0.455)


@pytest.mark.asyncio
async def test_the_rental_share_uses_the_chain_miner_pool_not_one_half(provider):
    incentive = _incentive(provider)

    share = await incentive._calculate_rental_share(10.0)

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
    incentive = _incentive(provider)
    assert await incentive._calculate_rental_share(10.0) == 0.0
    # price_missing: the validator loop adds nothing this cycle and keeps the weights it has
    assert incentive.price_missing


@pytest.mark.asyncio
async def test_a_refused_read_with_no_earlier_value_scores_nothing(provider):
    provider.subtensor_client.get_metagraph.return_value = _metagraph(second_miner_pool=POOL_PER_EPOCH * 1.1)
    incentive = _incentive(provider)

    assert await incentive._calculate_rental_share(10.0) == 0.0
    assert incentive.price_missing
    assert incentive.miner_pool_ratio is None
