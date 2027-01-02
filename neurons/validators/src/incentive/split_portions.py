import logging
from dataclasses import dataclass

from core.log_message import _m
from services.task.models import JobResult, MixedFormulaInputs

logger = logging.getLogger("incentive.rental_price")


@dataclass
class _PartiallyRentedSplitPortions:
    """The two virtual JobResults a partially rented split node is scored as (DAH-2467).

    `sibling_results` is the miner's own list that both portions live in during scoring, so the
    free portion can be folded back out of it once both are scored.
    """

    sibling_results: list[JobResult]
    rented_portion: JobResult
    free_portion: JobResult


def expand_split_portions(job_results: dict[str, list[JobResult]]) -> list[_PartiallyRentedSplitPortions]:
    # Only private scoring rows may be split. Appending free rows preserves accumulation order.
    split_portions: list[_PartiallyRentedSplitPortions] = []
    for sibling_results in job_results.values():
        for result in list(sibling_results):
            free_gpu_count: int | None = _free_gpu_count_of_partially_rented_split(result)
            if free_gpu_count is None:
                continue
            rented_gpu_count: int = result.rented_gpu_count
            free_portion = result.model_copy(update={"incentive_logs": [], "zero_incentive_reasons": []})
            free_portion.gpu_count = free_gpu_count
            free_portion.is_rented = False
            free_portion.is_split_remainder = True
            # the guaranteed floor is for a wholly idle node
            free_portion.idle_pay_floor_per_gpu_hour = None
            # the average is per GPU-hour of the fillers on nodes of this GPU configuration, the free
            # GPUs of partly rented ones included, so a Spot remainder is paid against it and a secure
            # remainder takes the floor from it (DAH-8593)
            free_portion.rental_created_at = None
            free_portion.rented_gpu_count = None
            result.gpu_count = rented_gpu_count
            sibling_results.append(free_portion)
            split_portions.append(_PartiallyRentedSplitPortions(sibling_results, result, free_portion))
            logger.info(
                _m(
                    "Partially rented split node scored in both pools",
                    extra={
                        "executor_id": str(result.executor_info.uuid),
                        "gpu_model": result.gpu_model,
                        "rented_gpu_count": rented_gpu_count,
                        "free_gpu_count": free_gpu_count,
                    },
                )
            )
    return split_portions


def _free_gpu_count_of_partially_rented_split(result: JobResult) -> int | None:
    """Free-GPU count when the result is a partially rented split node, else None."""
    # score 0 = a gate zeroed the node (job_score stays 1 on rentals for health reporting): no idle pay for its rest
    if not (
        result.is_rented
        and result.score > 0
        and result.supports_gpu_splitting
        and result.gpu_splitting_min_count
        and result.rented_gpu_count
    ):
        return None
    free_gpu_count: int = result.gpu_count - result.rented_gpu_count
    return free_gpu_count if free_gpu_count > 0 else None


def merge_split_portions(split_portions: list[_PartiallyRentedSplitPortions]) -> None:
    # miner_incentives already accumulated both portions during post-processing, so summing
    # here only restores the per-executor view the downstream consumers read.
    for portions in split_portions:
        merged: JobResult = portions.rented_portion
        free: JobResult = portions.free_portion
        # Both formula snapshots must be taken while each portion still carries the GPU
        # count its own formula was computed on.
        merged.record_mixed_formula_inputs(
            MixedFormulaInputs(
                rented_gpu_count=merged.gpu_count,
                free_gpu_count=free.gpu_count,
                mining=merged.incentive_formula_inputs,
                unrented=free.incentive_formula_inputs,
            )
        )
        merged.gpu_count += free.gpu_count + free.port_unpaid_gpu_count
        merged.set_incentive_split(merged.incentive or 0.0, free.incentive or 0.0)
        merged.incentive_logs.extend(free.incentive_logs)
        # DAH-2340 reasons ride a separate list — the unrented portion's zero reasons would
        # otherwise never reach the backend. A both-pools exclusion is node-wide and each
        # portion records it, so the node carries each code once.
        merged_reason_codes: set[str] = {reason.reason for reason in merged.zero_incentive_reasons}
        merged.zero_incentive_reasons.extend(
            reason for reason in free.zero_incentive_reasons if reason.reason not in merged_reason_codes
        )
        # Drop by identity: two portions of one executor can compare equal as pydantic models.
        portions.sibling_results[:] = [
            result for result in portions.sibling_results if result is not free
        ]
        logger.info(
            _m(
                "Partially rented split node paid from both pools",
                extra={
                    "executor_id": str(merged.executor_info.uuid),
                    "gpu_model": merged.gpu_model,
                    "rented_gpu_count": merged.rented_gpu_count,
                    "free_gpu_count": free.gpu_count,
                    "incentive_rented": merged.incentive_rented,
                    "incentive_idle": merged.incentive_idle,
                    "incentive": merged.incentive,
                },
            )
        )
