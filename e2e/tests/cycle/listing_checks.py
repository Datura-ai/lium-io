"""DAH-8353. Follow an actual failed CPU-only scrape into scheduling and scoring."""

from incentive.config import IncentiveConfig
from incentive.policy import ScoringPolicy
from incentive.rates import ScoringRates
from incentive.rental_price import RentalPriceIncentive
from services import efa_link_probe, roce_link_probe

from tests import lib


def check_no_idle_slots_or_fabric(job):
    assert not job.is_successful and job.gpu_count == 0
    assert not efa_link_probe.has_live_efa_port(job)
    assert roce_link_probe.roce_fabric_host_of(job) is None
    assert efa_link_probe.pairs_to_measure([job]) == []
    assert not roce_link_probe.rounds_to_measure([job])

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
    assert not observation.spot_pay_candidate
    assert not any(scorer.unrented_count_by_bucket.values())
    assert not any(scorer.spot_count_by_bucket.values())
