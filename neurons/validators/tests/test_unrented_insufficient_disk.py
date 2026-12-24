"""DAH-2520 — unrented incentive disk/VRAM gate.

An unrented executor whose total disk is below its total GPU VRAM times
MIN_DISK_TO_VRAM_RATE forfeits the unrented rental incentive while staying active.
Always enforced (the flag was removed).
"""

import pytest
from datura.requests.miner_requests import ExecutorSSHInfo
from incentive import rental_limits
from incentive.config import IncentiveConfig
from incentive.policy import ScoringPolicy
from incentive.rental_price import RentalPriceIncentive
from services.task_service import JobResult

from tests.helpers import scoring_rates

H200 = "NVIDIA H200"  # base model H200 is rental-eligible by default

MB_PER_GB = 1024
KB_PER_GB = 1024 ** 2


@pytest.fixture(autouse=True)
def _no_full_8x_gate(monkeypatch):
    # the 8x H200 jobs here are full 8x machines; the always-on full 8x gate has its own tests
    monkeypatch.setattr(rental_limits, "missing_full_8x_capability", lambda *_args: None)


def _build_incentive() -> RentalPriceIncentive:
    return RentalPriceIncentive(IncentiveConfig(), scoring_rates(), {}, {}, policy=ScoringPolicy.current())


def _make_job(
    *,
    vram_gb_per_gpu: float | None = 141.0,
    gpu_count: int = 8,
    disk_gb: float | None = 500.0,
    is_rented: bool = False,
    spec: dict | None = None,
) -> JobResult:
    if spec is None:
        spec = {}
        if vram_gb_per_gpu is not None:
            spec["gpu"] = {
                "details": [{"capacity": vram_gb_per_gpu * MB_PER_GB} for _ in range(gpu_count)]
            }
        if disk_gb is not None:
            spec["hard_disk"] = {"total": disk_gb * KB_PER_GB}

    return JobResult(
        spec=spec,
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
        score=1.0,
        job_score=1.0,
        job_batch_id="batch",
        log_status="success",
        log_text="ok",
        gpu_model=H200,
        gpu_count=gpu_count,
        is_rented=is_rented,
        collateral_deposited=True,
        sysbox_runtime=True,
    )


MALFORMED_SPECS: list[dict] = [
    {"gpu": {"details": [{"capacity": "141 GB"}]}, "hard_disk": {"total": 1}},  # unparsable number
    {"gpu": {"details": [{"capacity": {"total": 1}}]}, "hard_disk": {"total": 1}},  # nested object
    {"gpu": ["details"], "hard_disk": {"total": 1}},                            # gpu is a list
    {"gpu": {"details": 8}, "hard_disk": {"total": 1}},                         # details not iterable
    {"gpu": {"details": ["141"]}, "hard_disk": {"total": 1}},                   # entry is not a dict
    {"gpu": {"details": [{"capacity": 1}]}, "hard_disk": "500"},                # hard_disk is a string
]


@pytest.mark.parametrize("spec", MALFORMED_SPECS)
def test_malformed_scrape_never_breaks_scoring(monkeypatch, spec):
    # Raising out of calculate_executor_score would cost EVERY miner this cycle's weights.
    incentive = _build_incentive()

    result = incentive.calculate_executor_score(_make_job(spec=spec))

    assert result.eligible_for_rental_share is True


def test_enforced_drops_rental_eligibility(monkeypatch):
    # Arrange — VRAM over disk and flag on
    incentive = _build_incentive()

    # Act
    result = incentive.calculate_executor_score(_make_job())

    # Assert — excluded from the rental pool, no mining either (active but no incentive)
    assert result.eligible_for_rental_share is False
    assert result.mining_score == 0
