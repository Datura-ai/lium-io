"""DAH-8353. Follow an actual failed CPU-only scrape into scoring."""

from incentive.config import IncentiveConfig
from incentive.policy import ScoringPolicy
from incentive.rates import ScoringRates
from incentive.rental_price import RentalPriceIncentive

from tests import lib


def check_failed_validation_reason(job):
    assert not job.is_successful and job.gpu_count == 0

    # The publisher's input must stay intact. Score a copy with fixed accounting
    # rates so this path never needs a chain or a live price provider.
    observation = job.copy_for_scoring()
    rates = ScoringRates(
        gpu_portions={},
        uptime_minutes={},
        tao_price=500,
        alpha_rate=0.5,
        miner_pool_ratio=0.5,
        referral_weights={},
    )
    scorer = RentalPriceIncentive(
        IncentiveConfig(),
        rates,
        {lib.MINER_HOTKEY: [observation]},
        total_gpu_model_count_map={},
        policy=ScoringPolicy.current(),
    )
    scorer.calculate_mining_scores()
    assert any(reason.reason == "validation_failed" for reason in observation.zero_incentive_reasons)
