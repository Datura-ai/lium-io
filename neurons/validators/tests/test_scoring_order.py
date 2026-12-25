from unittest.mock import AsyncMock

import pytest

from clients.referral_feed_client import ReferralFeedClient
from core.config import settings
from incentive.burn_service import BurnService
from incentive.config import IncentiveConfig
from incentive.rental_price import RentalPriceIncentive
from tests.test_incentive_flow import _run_sync_with_jobs

pytest_plugins = ["fixtures.incentive_fixtures"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("share", "pool"), [(0.1, 0.45), (0.0, 0.45), (0.1, None)])
async def test_referral_epoch_follows_estimates_and_feed_follows_burn(
    validator_with_mocks, create_neuron_info, monkeypatch, share, pool
):
    validator = validator_with_mocks
    validator.incentive = IncentiveConfig(algorithm="rental_price")
    validator.redis_service.hgetall.return_value = {}
    validator.express_lane.tick = AsyncMock()
    monkeypatch.setattr(settings, "REFERRAL_EMISSION_SHARE", share)
    monkeypatch.setattr(settings, "NEW_BURNERS", [100])
    monkeypatch.setattr(settings, "BURNER_COLDKEYS", {100: "owner"})
    miners = [create_neuron_info(100, "burner", "owner"), create_neuron_info(2, "referrer")]
    order = []
    epoch = 10
    prices = AsyncMock()
    prices.get_tao_price.return_value = 500.0
    prices.get_alpha_rate.return_value = 0.5

    async def read_pool(redis_service):
        order.append("pool")
        return pool

    prices.get_miner_pool_ratio.side_effect = read_pool
    monkeypatch.setattr("core.validator.cycle_prices", prices)
    calculate_burn_scores = BurnService.calculate_burn_scores

    async def publish(snapshot):
        nonlocal epoch
        order.append("estimates")
        epoch += 1

    async def read_epoch():
        order.append("epoch")
        return epoch

    def burn(self, **kwargs):
        order.append("burn")
        return calculate_burn_scores(self, **kwargs)

    async def read_feed(self, current_epoch):
        order.append(("feed", current_epoch))
        return {"referrer": 1.0}

    monkeypatch.setattr(validator, "publish_gpu_estimates", publish)
    monkeypatch.setattr(validator, "current_epoch_or_none", read_epoch)
    monkeypatch.setattr(BurnService, "calculate_burn_scores", burn)
    monkeypatch.setattr(ReferralFeedClient, "get_weights", read_feed)

    await _run_sync_with_jobs(validator, miners, {})

    expected = ["pool", "estimates"] if pool else ["pool"]
    expected.extend(["epoch", "burn"])
    if share:
        expected.append(("feed", 11 if pool else 10))
    assert order == expected
    assert validator.completed_cycles_since_start == 1
    if pool:
        assert validator.miner_scores["referrer"] == pytest.approx(share * sum(validator.miner_scores.values()))
    else:
        assert validator.miner_scores == {}


@pytest.mark.asyncio
async def test_price_cache_can_expire_while_preparing_rental_cost(
    validator_with_mocks, create_neuron_info, monkeypatch
):
    validator = validator_with_mocks
    validator.incentive = IncentiveConfig(algorithm="rental_price")
    validator.redis_service.hgetall.return_value = {}
    validator.express_lane.tick = AsyncMock()
    validator.publish_gpu_estimates = AsyncMock()
    original_top_up = RentalPriceIncentive._secure_floor_top_up
    order = []

    def finish_cost(self):
        top_up = original_top_up(self)
        order.append("cost")
        return top_up

    async def read_tao(redis_service):
        order.append("tao")
        return 500.0

    async def read_alpha(redis_service):
        order.append("alpha")
        return 0.5

    async def read_cached_pool(redis_service):
        order.append("pool")
        return None if "cost" in order else 0.45

    monkeypatch.setattr(RentalPriceIncentive, "_secure_floor_top_up", finish_cost)
    monkeypatch.setattr("core.validator.cycle_prices.get_tao_price", read_tao)
    monkeypatch.setattr("core.validator.cycle_prices.get_alpha_rate", read_alpha)
    monkeypatch.setattr("core.validator.cycle_prices.get_miner_pool_ratio", read_cached_pool)

    await _run_sync_with_jobs(validator, [create_neuron_info(2, "miner")], {})

    assert order == ["cost", "tao", "alpha", "pool"]
    validator.publish_gpu_estimates.assert_not_awaited()
    assert validator.completed_cycles_since_start == 1
    assert validator.last_completed_job_block is None
    assert validator.miner_scores == {}
