from datura.requests.miner_requests import ExecutorSSHInfo
from pydantic import BaseModel, Field


# ── Snapshot models ──────────────────────────────────────────────────────────

class GpuBucketRentalState(BaseModel):
    """Per-`(base_model, gpu_count_bucket)` rental state."""

    unrented_count: int
    max_cap: int
    cap_multiplier: float
    weighted_rate_sum: float  # sum(gpu_count * hourly_rate * sysbox_multiplier) in this bucket


class RentalMiningState(BaseModel):
    total_gpu_count: int
    total_mining_score: float
    # Per full GPU model totals used by DefaultIncentive.calculate_executor_score.
    # This must be per `JobResult.gpu_model` (not base model), so the default mining
    # score formula can normalize consistently for both real and estimated jobs.
    total_gpu_model_count_map: dict[str, int] = Field(default_factory=dict)


class RentalShareState(BaseModel):
    total_rental_cost: float
    # Bucket-keyed state. Key format: f"{base_model}·{bucket}".
    by_bucket: dict[str, GpuBucketRentalState] = Field(default_factory=dict)
    # USD/hour outside the buckets (spot-node pay and secure-floor top-ups), paid on top of the
    # burn-capped rental share and not part of total_rental_cost.
    unbucketed_rental_cost: float = 0.0


class RentalPriceSnapshot(BaseModel):
    epoch_subnet_emission: float
    # None for older snapshots without a measured miner pool.
    miner_pool_ratio: float | None = None
    rental_share: float
    burn_share: float
    mining: RentalMiningState
    rental: RentalShareState


class ExecutorEstimateParams(BaseModel):
    gpu_model: str
    gpu_count: int = 1
    is_rented: bool = False
    gpu_splitting: bool = False
    gpu_splitting_min_count: int | None = None
    sysbox_runtime: bool = True
    collateral_deposited: bool = True

    @property
    def executor_info(self) -> ExecutorSSHInfo:
        return ExecutorSSHInfo(
            uuid="estimate", address="0.0.0.0", port=0, ssh_username="", ssh_port=0, python_path="", root_dir=""
        )


# ── Estimate model ────────────────────────────────────────────────────────────

class RentalPriceEstimate(BaseModel):
    gpu_model: str
    base_model: str
    gpu_count: int
    is_rented: bool
    usd_per_epoch: float | None                         # None = no estimate for this model (unavailable)
    count_bucket: int | None = None                     # gpu_count_bucket the executor was placed into
    mining_score: float | None = None                   # Score for mining pool for scoring logic
    sysbox_multiplier: float | None = None              # Multiplier for sysbox runtime for scoring logic
    provider_discord_connected: bool = True             # Whether provider Discord is connected for scoring logic
    uptime_multiplier: float | None = None              # Multiplier for uptime
    gpu_portion: float | None = None                    # Portion of the GPU model for scoring logic
    total_gpu_count: int | None = None                  # Total number of GPUs of the same model
    incentive: float | None = None                      # Incentive score for the executor in this cycle

    # V2 incentive relevant fields
    effective_rate: float | None = None                 # Effective rate for the executor in this cycle for scoring logic
    hourly_rate: float | None = None                    # Hourly rate for the executor in this cycle for scoring logic
    max_cap: int | None = None                          # Max cap for GPU counts in this cycle for scoring logic
    total_unrented_by_gpu_type: float | None = None     # Weighted GPU count for the executor in this cycle for scoring logic
    cap_dilution_applied: bool | None = None            # Whether the cap dilution is applied for the executor in this cycle for scoring logic
    eligible_for_rental_share: bool = False
    unrented_cap_multiplier: float | None = None        # Cap dilution multiplier: min(count, cap) / count
    rental_share: float | None = None                   # Rental share for the executor in this cycle for scoring logic
    burn_share: float | None = None                     # Burn share for the executor in this cycle for scoring logic
    total_rental_cost: float | None = None              # Total rental cost for the executor in this cycle for scoring logic
