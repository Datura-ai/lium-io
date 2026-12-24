"""DAH-4961: the free remainder of a partially rented split node earns idle pay only for the free splits
SplitDiskCheck lists (`specs.split_disk`: none while the host is under the free-disk floor); same pattern as the
per-split port rule (DAH-3698)."""

from unittest.mock import Mock

import pytest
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

DISK = ZeroIncentiveReason.DISK_LIMITED_REMAINDER.value


def _sizing(listable: int, free_splits: int = 8) -> dict:
    # 1-GPU splits: the listable GPUs are the listable splits
    sizing = {"free_split_count": free_splits, "listable_split_count": listable, "listable_gpu_count": listable}
    return {"split_disk": sizing}


@pytest.mark.parametrize(("listable", "paid_gpus"), [(8, 8), (5, 5), (0, 0)])
def test_remainder_is_paid_one_split_per_split_with_disk_room(listable, paid_gpus):
    # 9 GPUs in 1-GPU splits, 1 rented, a free port for every split: only the disk limits the pay
    job, incentive = _score_split(8, gpu_count=9, rented=1, spec_extra=_sizing(listable))

    assert incentive.unrented_count_by_bucket.get(("H200", 1)) == (paid_gpus or None)
    assert job.gpu_count == 9  # the merged row still reports the whole node
    assert (job.incentive_idle > 0) is (paid_gpus > 0)
    if paid_gpus == 8:
        assert DISK not in _reason_codes(job)
    else:
        assert _reason_codes(job) == [DISK]
        assert job.zero_incentive_reasons[0].context["paid_split_count"] == listable
        assert job.zero_incentive_reasons[0].context["gpu_count"] == 8 - paid_gpus
