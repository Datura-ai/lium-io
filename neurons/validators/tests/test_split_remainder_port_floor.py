"""DAH-3698 — the free remainder of a partially rented split node earns idle pay only for the
minimum-size splits that have a usable, unique free port (owner rule, 26 Oct 2026), and nothing
below the marketplace floor of MIN_PORT_COUNT free ports.

`PortCountCheck` exempts a rented executor from `MIN_PORT_COUNT` (the tenant already holds the
ports), so a part-rented split node with 2 free ports still reaches scoring, and DAH-2467 then
pays its free GPUs from the unrented pool. The platform lists a node only with
`available_port_count >= MIN_PORT_COUNT` and the rent path refuses a pod below it, so nobody
can rent that remainder. Above the floor each simultaneous renter of a minimum-size split needs its
own port, so a remainder with fewer ports than splits is paid for as many splits as it has ports.
"""
from unittest.mock import Mock

from datura.requests.miner_requests import ExecutorSSHInfo
from incentive.config import IncentiveConfig
from incentive.miner_incentive_log import ZeroIncentiveReason
from incentive.policy import ScoringPolicy
from incentive.rental_price import RentalPriceIncentive
from services.task_service import JobResult

from tests.helpers import scoring_rates

H200 = "NVIDIA H200"  # base model H200 is rental-eligible by default
MINER_HOTKEY = "miner-hotkey-1"


def _make_job(
    *,
    available_port_count: int | None = 2,
    gpu_count: int = 8,
    rented_gpu_count: int | None = 4,
    is_rented: bool = True,
    spec: dict | None = None,
    min_count: int = 1,
) -> JobResult:
    if spec is None:
        spec = {}
        if available_port_count is not None:
            spec["available_port_count"] = available_port_count
    return JobResult(
        spec=spec,
        executor_info=ExecutorSSHInfo(
            uuid="exec-split-ports",
            address="10.0.0.1",
            port=8080,
            ssh_username="root",
            ssh_port=22,
            python_path="/usr/bin/python3",
            root_dir="/tmp",
        ),
        score=1.0,
        job_score=1.0,
        job_batch_id="batch",
        log_status="success",
        log_text="ok",
        gpu_model=H200,
        gpu_count=gpu_count,
        is_rented=is_rented,
        rented_gpu_count=rented_gpu_count,
        supports_gpu_splitting=True,
        gpu_splitting_min_count=min_count,
        collateral_deposited=True,
        sysbox_runtime=True,
    )


def _build_incentive(job: JobResult) -> RentalPriceIncentive:
    return RentalPriceIncentive(
        IncentiveConfig(),
        scoring_rates({H200: 0.3}),
        {MINER_HOTKEY: [job]},
        {H200: job.gpu_count},
        policy=ScoringPolicy.current(),
    )


def _reason_codes(job: JobResult) -> list[str]:
    return [reason.reason for reason in job.zero_incentive_reasons]


def _score(job: JobResult, rental_share: float = 0.1) -> RentalPriceIncentive:
    incentive = _build_incentive(job)
    incentive._calculate_rental_share = Mock(return_value=rental_share)
    incentive.calculate_mining_scores()
    return incentive


def _score_split(ports, *, gpu_count, rented, min_count=1, spec_extra=None):
    job = _make_job(available_port_count=ports, gpu_count=gpu_count, rented_gpu_count=rented, min_count=min_count)
    job.spec.update(spec_extra or {})
    incentive = _score(job)
    return job, incentive


def test_a_deferred_cycle_names_the_deferral_not_too_few_ports():
    # the prod case: 3 free one-GPU splits listed on 300 ports, a port check deferred for disk pressure,
    # idle pay counted from the filler's 2 ports (DAH-5851). The node's ports are not short.
    job, _ = _score_split(300, gpu_count=8, rented=5, spec_extra={"deferred_idle_pay_port_count": 2})
    assert _reason_codes(job) == [ZeroIncentiveReason.PORT_CHECK_DEFERRED_REMAINDER.value]
    assert "still being flushed to the Docker filesystem" in job.zero_incentive_reasons[0].message_for_miner
