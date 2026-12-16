"""Tests for RentalPriceIncentive.get_snapshot() and standalone estimate_executor()."""

from unittest.mock import AsyncMock

import pytest

from datura.requests.miner_requests import ExecutorSSHInfo
from incentive.config import DEFAULT_PRICE, IncentiveConfig
from incentive.estimates import score_added_result
from incentive.policy import ScoringPolicy
from incentive.rental_models import ExecutorEstimateParams, RentalPriceEstimate
from incentive.rental_price import RentalPriceIncentive
from services.const import SECONDS_PER_BLOCK, TEMPO
from services.task_service import JobResult
from tests.helpers import scoring_rates

pytest_plugins = ["fixtures.incentive_fixtures"]

ALGORITHM = "rental_price"

BASE_GPU_MAP = {
    "H100": "H100",
    "H100 NVL": "H100",
    "H200": "H200",
    "A100": "A100",
    "L4": "L4",
}


def _bucket_caps(cap: int) -> dict[int, int]:
    return {i: cap for i in range(1, 33)}


MAX_UNRENTED_GPUS_BY_TYPE: dict[str, dict[int, int]] = {
    "H100": _bucket_caps(16),
    "H200": _bucket_caps(8),
    "A100": {},   # ineligible
    "L4": {},     # ineligible
}

RENTAL_PRICES_PER_HOUR = {
    "H100": 3.50,
    "H200": 4.00,
    "A100": 2.00,
    "L4": 0.80,
}

TAO_PRICE = 500.0
ALPHA_RATE = 0.5
MINER_POOL_RATIO = 0.5


@pytest.fixture
def rental_config():
    return IncentiveConfig(
        algorithm=ALGORITHM,
        rental_incentive_gpu_types=[
            k for k, v in MAX_UNRENTED_GPUS_BY_TYPE.items() if any(c > 0 for c in v.values())
        ],
        max_unrented_gpus=MAX_UNRENTED_GPUS_BY_TYPE,
        rental_prices_per_hour=RENTAL_PRICES_PER_HOUR,
        gpu_count_custom_prices={"*": {"*": DEFAULT_PRICE}},
    )


@pytest.fixture
def rates(monkeypatch):
    monkeypatch.setattr("incentive.config.BASE_GPU_MAP", BASE_GPU_MAP)
    return scoring_rates({model: 0.3 for model in BASE_GPU_MAP}, tao_price=TAO_PRICE, alpha_rate=ALPHA_RATE, miner_pool_ratio=MINER_POOL_RATIO)


def _make_incentive(rental_config, rates, job_results):
    return RentalPriceIncentive(
        rental_config,
        rates,
        job_results,
        total_gpu_model_count_map={k: 10 for k in BASE_GPU_MAP},
        policy=ScoringPolicy.current(),
    )


def _make_job(executor_id: str, gpu_model: str, gpu_count: int, is_rented: bool, sysbox_runtime: bool = True) -> JobResult:
    return JobResult(
        executor_info=ExecutorSSHInfo(
            uuid=executor_id, address="10.0.0.1", port=8080,
            ssh_username="root", ssh_port=22, python_path="/usr/bin/python3", root_dir="/tmp",
        ),
        score=1.0, job_score=1.0, job_batch_id="test-batch",
        log_status="success", log_text="ok",
        gpu_model=gpu_model, gpu_count=gpu_count, is_rented=is_rented,
        collateral_deposited=True,
        sysbox_runtime=sysbox_runtime,
    )


# ── get_snapshot() ────────────────────────────────────────────────────────────


# ── estimate_executor() — unrented path ──────────────────────────────────────


def test_idle_target_and_snapshot_use_the_same_miner_pool(rental_config, rates):
    rates = rates.model_copy(update={"tao_price": 600 / (TEMPO * 0.6), "alpha_rate": 1.0, "miner_pool_ratio": 0.6})
    policy = ScoringPolicy.current().model_copy(update={"total_burn_emission": 0.925})
    rental_config.rental_prices_per_hour["H100"] = 100 * 3600 / (TEMPO * SECONDS_PER_BLOCK * 8)
    job = _make_job("idle", "H100", 8, is_rented=False)
    incentive = RentalPriceIncentive(rental_config, rates, {"miner": [job]}, {}, policy=policy)

    incentive.calculate_mining_scores()
    snapshot = incentive.get_snapshot()
    estimator = RentalPriceIncentive(rental_config, rates, {}, {}, policy=policy, snapshot=snapshot)
    estimate = estimator.estimate_executor(ExecutorEstimateParams(gpu_model="H100", gpu_count=8, is_rented=False))

    assert job.incentive == pytest.approx(1 / 6)
    assert incentive.mining_share == pytest.approx(0.075)
    assert incentive.burn_share == pytest.approx(0.925 - 1 / 6)
    assert estimate.usd_per_epoch == pytest.approx(100)


def test_estimate_executor_unrented_ineligible_gpu_returns_zero(rental_config, rates):
    """GPU with empty cap dict (e.g. A100, L4) is ineligible and returns usd_per_epoch=0."""
    # Arrange
    job_results = {"miner_a": [_make_job("exec-a", "H100", 8, is_rented=False)]}
    incentive = _make_incentive(rental_config, rates, job_results)
    incentive.calculate_mining_scores()
    snapshot = incentive.get_snapshot()

    # Act — A100 has empty cap dict, ineligible
    estimator = RentalPriceIncentive(
        rental_config,
        rates,
        jobs_results={},
        policy=ScoringPolicy.current(),
        total_gpu_model_count_map={},
        snapshot=snapshot,
    )
    result = estimator.estimate_executor(ExecutorEstimateParams(gpu_model="A100", gpu_count=8, is_rented=False))

    # Assert — ineligible flag set, no reward
    assert result.eligible_for_rental_share is False
    assert result.usd_per_epoch == 0.0


# ── estimate_executor() — rented path ────────────────────────────────────────

def test_estimate_executor_rented_returns_tao(rental_config, rates):
    """Rented path returns usd_per_epoch based on mining share."""
    # Arrange — some existing rented executors set mining_score baseline
    job_results = {
        "miner_a": [_make_job("exec-a", "H100", 8, is_rented=True)],
    }
    incentive = _make_incentive(rental_config, rates, job_results)
    incentive.calculate_mining_scores()
    snapshot = incentive.get_snapshot()

    # Act
    estimator = RentalPriceIncentive(
        rental_config,
        rates,
        jobs_results={},
        policy=ScoringPolicy.current(),
        total_gpu_model_count_map={},
        snapshot=snapshot,
    )
    result = estimator.estimate_executor(ExecutorEstimateParams(gpu_model="H100", gpu_count=8, is_rented=True))

    # Assert
    assert isinstance(result, RentalPriceEstimate)
    assert result.is_rented is True
    assert result.usd_per_epoch >= 0
    assert result.mining_score is not None


# ── snapshot seeding ──────────────────────────────────────────────────────────


# ── DAH-7118: a would-credit row is scored as the enabled run scores it ──────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "is_rented,split",
    [(False, {}), (True, {}), (True, {"rented_gpu_count": 2, "supports_gpu_splitting": True, "gpu_splitting_min_count": 1})],
    ids=["idle", "rented", "partly_rented_split"],
)
async def test_a_row_added_to_the_snapshot_earns_what_it_earns_inside_the_cycle(
    rental_config, rates, is_rented, split
):
    # exact when no other result of the row's GPU model scored (see the shortcut in score_added_result)
    others = {"miner_a": [_make_job("exec-a", "H200", 8, is_rented=True), _make_job("exec-b", "H200", 8, is_rented=False)]}
    added = _make_job("exec-c", "H100", 8, is_rented=is_rented).model_copy(update=split)
    added.spec = {"gpu": {"details": [{"name": "H100"}]}}
    added.incentive_logs = ["validation"]
    before = added.model_copy(deep=True)
    mock_redis = AsyncMock()
    mock_redis.get_portion_per_gpu_type.return_value = 0.3
    mock_redis.get_executor_uptime.return_value = 9999

    without = _make_incentive(rental_config, rates, others)
    without.total_gpu_model_count_map = {"H200": 16}
    without.calculate_mining_scores()
    scored = await score_added_result(rental_config, mock_redis, without.get_snapshot(), "miner_b", added)

    inside = {**{k: [r.model_copy(deep=True) for r in v] for k, v in others.items()}, "miner_b": [added.model_copy(deep=True)]}
    with_row = _make_incentive(rental_config, rates, inside)
    with_row.total_gpu_model_count_map = {"H200": 16, "H100": 8}
    with_row.calculate_mining_scores()

    assert scored.incentive and scored.incentive > 0
    assert scored.incentive == pytest.approx(inside["miner_b"][0].incentive)
    assert added == before
    assert scored.spec is added.spec
    assert scored.incentive_logs is not added.incentive_logs
    assert scored.zero_incentive_reasons is not added.zero_incentive_reasons


# ── DAH-2528: estimate follows the occupancy-aware bucket fallback ───────────

