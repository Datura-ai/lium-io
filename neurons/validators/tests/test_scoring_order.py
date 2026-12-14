from unittest.mock import AsyncMock

import pytest

from clients.referral_feed_client import ReferralFeedClient
from core.config import settings
from incentive.burn_service import BurnService
from incentive.config import IncentiveConfig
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

    async def read_pool():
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
