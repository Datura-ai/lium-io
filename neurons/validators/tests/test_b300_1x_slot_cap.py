"""The B300 1× bucket pays for 2 idle cards (DAH-3601 set 4; 2 since 11 Dec 2026).

Six idle single-card B300 nodes run against the production `IncentiveConfig` defaults: they share
2 cards of pay (2/6 each).
"""


import pytest
from incentive.config import IncentiveConfig
from incentive.policy import ScoringPolicy
from incentive.rental_price import RentalPriceIncentive
from tests.helpers import scoring_rates
from services.task_service import JobResult

B300 = "NVIDIA B300 SXM6 AC"


def _run_with_production_config(job_results: dict[str, list[JobResult]]) -> RentalPriceIncentive:
    incentive = RentalPriceIncentive(
        IncentiveConfig(),
        scoring_rates({row.gpu_model: 0.3 for rows in job_results.values() for row in rows}),
        job_results,
        policy=ScoringPolicy.current(),
        total_gpu_model_count_map={B300: sum(j.gpu_count for jobs in job_results.values() for j in jobs)},
    )
    incentive.calculate_mining_scores()
    return incentive


def test_six_idle_1x_b300_are_paid_two_sixths(make_pcc_job) -> None:
    """Six idle cards are over the cap of 2 (Rustam, 11 Dec 2026): the multiplier is 2/6."""
    jobs = {f"miner_{i}": [make_pcc_job(f"exec-1x-{i:02d}", B300, 1)] for i in range(6)}

    incentive = _run_with_production_config(jobs)

    assert incentive.cap_multiplier_by_bucket[("B300", 1)] == pytest.approx(2 / 6)
    for jobs_of_miner in jobs.values():
        assert jobs_of_miner[0].cap_dilution_applied is True
        assert jobs_of_miner[0].max_cap == 2
