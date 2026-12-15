from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from incentive.config import IncentiveConfig
from incentive.policy import ScoringPolicy
from incentive.price_provider import PriceProvider
from incentive.rental_price import RentalPriceIncentive
from services.const import SECONDS_PER_BLOCK, TEMPO
from tests.helpers import scoring_rates


@pytest.mark.asyncio
async def test_rental_weight_pays_the_usd_target_at_the_sn51_miner_allocation():
    with patch("incentive.price_provider.SubtensorClient"):
        provider = PriceProvider()
    provider.subtensor_client.run_chain_read = AsyncMock(
        return_value=SimpleNamespace(E=[0.455 * TEMPO], I=[1.0], D=[0.0])
    )
    rates = scoring_rates(tao_price=400.0, alpha_rate=0.01, miner_pool_ratio=await provider.get_miner_pool_ratio())
    incentive = RentalPriceIncentive(IncentiveConfig(), rates, {}, {}, policy=ScoringPolicy.current())

    share = incentive._calculate_rental_share(10.0)

    miner_pool_usd = 0.60 * TEMPO * 400.0 * 0.01
    assert share * miner_pool_usd == pytest.approx(10.0 * TEMPO * SECONDS_PER_BLOCK / 3600)
    provider.subtensor_client.run_chain_read.assert_not_awaited()
