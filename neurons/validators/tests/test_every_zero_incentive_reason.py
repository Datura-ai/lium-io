"""Every reason a node earns 0 is recorded, not only the first one found.

A node blocked by one rule used to hide every later rule: an 8x node with no Discord
learned about the full 8x gate only after connecting Discord. And a node whose validation
failed earned 0 with an empty reason list. Both cases now reach the backend as data.
"""

import pytest
from datura.requests.miner_requests import ExecutorSSHInfo
from incentive.config import IncentiveConfig
from incentive.policy import ScoringPolicy
from incentive.rental_price import RentalPriceIncentive
from services.task_service import JobResult

from tests.helpers import scoring_rates

H200 = "NVIDIA H200"
# a scrape without the NCU observation: the full 8x gate reads it as "not unrestricted"
FULL_8X_SPEC: dict = {"hard_disk": {"total": 2000 * 1024**2}, "gpu": {"details": [{"capacity": 141 * 1024}] * 8}}


def _incentive() -> RentalPriceIncentive:
    return RentalPriceIncentive(IncentiveConfig(), scoring_rates(), {}, {}, policy=ScoringPolicy.current())


def _idle_full_8x(**overrides) -> JobResult:
    fields: dict = dict(
        executor_info=ExecutorSSHInfo(
            uuid="exec-1",
            address="10.0.0.1",
            port=8080,
            ssh_username="root",
            ssh_port=22,
            python_path="/usr/bin/python3",
            root_dir="/tmp",
            price_per_gpu=1.0,
        ),
        spec=dict(FULL_8X_SPEC),
        score=1.0,
        job_score=1.0,
        job_batch_id="2026-09-24 00:00:00",
        log_status="success",
        log_text="ok",
        gpu_model=H200,
        gpu_count=8,
        collateral_deposited=True,
        sysbox_runtime=True,
    )
    fields.update(overrides)
    return JobResult(**fields)


def _codes(result: JobResult) -> list[str]:
    return [reason.reason for reason in result.zero_incentive_reasons]


@pytest.mark.parametrize(
    "tier", [{}, {"is_spot": True, "is_on_spot_pay_list": True}], ids=["secure", "spot"]
)
def test_an_unrented_node_with_a_reported_filler_problem_gets_no_unrented_incentive(tier):
    result = _incentive().calculate_executor_score(
        _idle_full_8x(gpu_count=4, is_filler_low_output=True, **tier)
    )

    assert _codes(result) == ["filler_low_output"]
    assert result.zero_incentive_reasons[0].message_for_miner.startswith("Pearl output far below normal")
    assert result.mining_score == 0
    assert result.eligible_for_rental_share is False
