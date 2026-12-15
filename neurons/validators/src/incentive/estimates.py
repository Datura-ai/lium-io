from __future__ import annotations

from typing import TYPE_CHECKING

from incentive import config as incentive_config
from incentive.config import IncentiveConfig
from incentive.policy import ScoringPolicy
from incentive.rates import ScoringRates
from incentive.rental_models import ExecutorEstimateParams, RentalPriceEstimate, RentalPriceSnapshot
from incentive.rental_price import RentalPriceIncentive
from services.task.models import JobResult

if TYPE_CHECKING:
    from services.redis_service import RedisService


async def _estimate_rates(
    redis_service: RedisService,
    policy: ScoringPolicy,
    node: ExecutorEstimateParams | JobResult,
) -> ScoringRates:
    # The snapshot supplies emission. Only rented GPUs enter the mining pool.
    portions = {}
    uptime = {}
    if node.is_rented and node.gpu_model is not None:
        portions[node.gpu_model] = await redis_service.get_portion_per_gpu_type(node.gpu_model)
        if not policy.skip_collateral_penalty and not node.collateral_deposited:
            executor = node.executor_info
            uptime[ScoringRates.uptime_key(executor)] = await redis_service.get_executor_uptime(executor)
    return ScoringRates(
        gpu_portions=portions, uptime_minutes=uptime, tao_price=None, alpha_rate=None, miner_pool_ratio=None, referral_weights={}
    )


async def estimate_executor(
    config: IncentiveConfig,
    redis_service: RedisService,
    snapshot: RentalPriceSnapshot,
    params: ExecutorEstimateParams,
) -> RentalPriceEstimate:
    """Estimate USD/epoch reward for a single hypothetical executor against a snapshot."""
    policy = ScoringPolicy.current()
    estimator = RentalPriceIncentive(
        config,
        await _estimate_rates(redis_service, policy, params),
        policy=policy,
        jobs_results={},
        total_gpu_model_count_map=snapshot.mining.total_gpu_model_count_map or {},
        snapshot=snapshot,
    )
    return estimator.estimate_executor(params=params)


async def score_added_result(
    config: IncentiveConfig,
    redis_service: RedisService,
    snapshot: RentalPriceSnapshot,
    hotkey: str,
    result: JobResult,
) -> JobResult:
    """A scored copy of `result` as one more result of the snapshot's cycle (DAH-7118 would-credit reward). Exact when
    no other result of its GPU model scored in the cycle.
    shortcut: same-model results keep the mining score they had at the model's old GPU total, so the reward is off by
    about the row's share of that model's GPUs (under 1% at fleet size). Upgrade to a full re-score of the cycle if the credit is ever sized from this log alone."""
    policy = ScoringPolicy.current()
    added = result.copy_for_scoring()
    added.is_hotkey_excluded_from_scoring = hotkey in policy.excluded_hotkeys or (
        hotkey in policy.idle_excluded_hotkeys and not added.is_rented
    )
    estimator = RentalPriceIncentive(
        config,
        await _estimate_rates(redis_service, policy, added),
        policy=policy,
        jobs_results={},
        total_gpu_model_count_map=snapshot.mining.total_gpu_model_count_map or {},
        snapshot=snapshot,
    )
    return estimator.score_added_result(hotkey, added)


async def precompute_all_estimates(
    config: IncentiveConfig,
    snapshot: RentalPriceSnapshot,
    redis_service: RedisService,
) -> dict[str, dict]:
    """Precompute rented and unrented estimates for every GPU model in BASE_GPU_MAP.

    Returns a dict keyed by full GPU model name with "rented", "unrented" (gpu_count=1)
    and "unrented_8x" (gpu_count=8) estimates. The 8x variant exposes per-bucket capacity
    (max_cap, total_unrented_by_gpu_type, hourly_rate) for the 8-GPU rig bucket so that
    downstream consumers can render network-wide bucket fill state without an extra
    on-demand request to the validator.
    """
    gpu_models = list(incentive_config.BASE_GPU_MAP.keys())
    estimates: dict[str, dict] = {}
    for gpu_model in gpu_models:
        estimates[gpu_model] = {
            "unrented": await estimate_executor(
                config,
                redis_service,
                snapshot,
                ExecutorEstimateParams(gpu_model=gpu_model, is_rented=False),
            ),
            "rented": await estimate_executor(
                config,
                redis_service,
                snapshot,
                ExecutorEstimateParams(gpu_model=gpu_model, is_rented=True),
            ),
            "unrented_8x": await estimate_executor(
                config,
                redis_service,
                snapshot,
                ExecutorEstimateParams(gpu_model=gpu_model, gpu_count=8, is_rented=False),
            ),
        }

    return estimates
