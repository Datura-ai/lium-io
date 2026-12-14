"""Rental price incentive algorithm implementation.

This module implements the three-phase rental price incentive algorithm that
rewards unrented high-end GPUs based on their rental market value.

The system uses per-`(base_model, gpu_count_bucket)` caps to dilute incentives
when supply exceeds demand for specific GPU configurations. Each base model's
cap is a `dict[gpu_count_bucket, cap]`; an empty dict opts the family out of
rental subsidy. See `incentive/config.py:MAX_UNRENTED_GPUS_BY_TYPE`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from datura.requests.miner_requests import ExecutorSSHInfo
from pydantic import BaseModel, Field

from core.log_message import _m
from core.nvidia_driver import compliant_driver_version
from incentive import config as incentive_config
from incentive.base import PortionObserver
from incentive.default import DefaultIncentive, get_min_driver_multiplier
from incentive.eligibility import earns_spot_rental_incentive, is_missing_discord_after_cutoff
from incentive.miner_incentive_log import MinerLogLine, ZeroIncentiveReason
from incentive.policy import ScoringPolicy
from incentive.rates import ScoringRates
from incentive.utils import get_hourly_rate
from services.const import (
    DEFAULT_JOB_OWNER_MINER,
    MIN_PORT_COUNT,
    SECONDS_PER_BLOCK,
    TEMPO,
)
from services.task.models import JobResult, MixedFormulaInputs

if TYPE_CHECKING:
    from incentive.config import IncentiveConfig
    from services.redis_service import RedisService

logger = logging.getLogger(__name__)

# DAH-2520 — unrented incentive disk/VRAM gate. An unrented executor whose total disk
# is below its summed GPU VRAM times this multiplier forfeits the unrented rental
# incentive but stays active.
MIN_DISK_TO_VRAM_RATE = 1.5

# DAH-2621 — unrented incentive RAM/VRAM gate. An unrented executor whose system RAM is below this share of its
# summed GPU VRAM cannot stage a model into its GPUs, so it forfeits the unrented incentive but stays active.
# Half, not all of it: stock 8x B200/B300 boards carry 0.9x and real offenders sit far below (DAH-2621 fleet data).
MIN_RAM_TO_VRAM_RATE = 0.5
# MemTotal reports a few percent less than the installed RAM (24 GB installed reads 23.5 GB)
RAM_MEMTOTAL_TOLERANCE = 1.05

# DAH-2546 — full 8x capability gate. An unrented 8x machine of these base models must
# have NCU profiling counters open on the host, real GPU splitting enabled, or a verified TDX
# quote (DAH-2594) to earn the unrented incentive; with none of the three it forfeits
# the incentive but stays active.
FULL_8X_CAPABILITY_BASE_MODELS = frozenset({"H200", "B200", "B300", "GB200", "GB300"})  # GB200/GB300 gated as B200/B300
FULL_8X_CAPABILITY_GPU_COUNT = 8
# Value the machine scrape reports when RmProfilingAdminOnly is 0 on the host (DAH-2182).
NCU_PROFILING_UNRESTRICTED = "unrestricted"

# DAH-2715 — GPU power cap capability gate. An unrented executor whose container provably
# cannot apply a GPU power cap forfeits the unrented incentive but stays active. The scrape
# (DAH-2705) reports the two readings `nvidia-smi -pl` needs: the container's effective
# capability mask and the owner of /dev/nvidiactl, which sysbox maps away from root.
CAP_SYS_ADMIN_BIT = 21
NVIDIACTL_ROOT_UID = 0

# The share of a GPU configuration's average filler revenue per GPU-hour that a node is paid:
# spot-node pay and the secure floor.
# Two constants on purpose: the owner sets each on its own, so changing one must not move the other.
# Spot is paid 0.9x what Default Jobs earn (DAH-6328), per node and for a GPU model's spot nodes together.
FILLER_REVENUE_PAY_FACTOR = 0.9
SECURE_FILLER_REVENUE_FLOOR_FACTOR = 1.0
# The share of an idle secure node's rate that an idle spot node of the same configuration earns at most
# (Fish, 6 Nov 2026, DAH-5930): spot idle pay stays below secure idle pay, to keep secure supply worth offering.
SPOT_IDLE_SECURE_RATE_SHARE = 0.8
# The share of the secure rental incentive that a rented spot node earns (ENABLE_SPOT_RENTAL_INCENTIVE).
SPOT_RENTAL_INCENTIVE_FACTOR = 0.5
# An idle FLEX node is paid the midpoint of what the same node is paid idle as secure and as spot:
# the weight of each of the two in its rate.
FLEX_MIDPOINT_WEIGHT = 0.5
# The share of the secure rental incentive that a rented FLEX node earns. Its own constant: it does not
# follow SPOT_RENTAL_INCENTIVE_FACTOR or ENABLE_SPOT_RENTAL_INCENTIVE.
FLEX_RENTAL_INCENTIVE_FACTOR = 0.75


# ── Spec measurements ────────────────────────────────────────────────────────

# liumd prefixes every "cannot find the containerd store's root" scrape error with this
CONTAINERD_ROOT_UNKNOWN = "containerd root unknown"
# the one liumd reason whose fix is installing containerd's ctr CLI
CONTAINERD_NO_CTR = "no ctr on the host"


class InsufficientDisk(BaseModel):
    """Measured totals of a machine whose disk is below the required margin over its GPU VRAM."""

    vram_gb: float
    disk_gb: float
    rate: float  # required disk-to-VRAM margin the machine failed to clear
    disk_unknown: bool = False  # the containerd store's root could not be found: disk_gb is not a reading
    unknown_cause: str = ""  # the scrape's own reason for that, from the marker on
    needs_ctr: bool = False  # that reason is a missing ctr CLI, the only cause installing ctr fixes


class InsufficientRam(BaseModel):
    """Measured totals of a machine whose system RAM is below the required share of its GPU VRAM."""

    vram_gb: float
    ram_gb: float
    rate: float  # required RAM-to-VRAM share the machine failed to clear
    required_ram_gb: float  # the RAM reading that clears it


class MissingFull8xCapability(BaseModel):
    """What the scrape reported about NCU profiling on a full 8x machine that offers no open
    profiling counters, real GPU splitting or attested CVM. Sole owner of these scrape keys."""

    ncu_profiling_access: str | None  # None = the scrape carries no observation at all
    ncu_profiling_scrape_error: str | None  # set when the probe could not read the driver params


class PowerCapIncapable(BaseModel):
    """The two scrape readings that prove a container cannot apply a GPU power cap.

    Both are carried verbatim so the miner is shown the numbers that were judged, and a
    sysbox host (full caps, device owned by 65534) reads differently from a host that
    simply dropped CAP_SYS_ADMIN. Sole owner of these scrape keys."""

    container_cap_eff: str  # effective capability mask of the executor container, hex
    nvidiactl_owner_uid: int  # owner uid of /dev/nvidiactl inside the container


class PortLimitedRemainder(BaseModel):
    """The free remainder of a partially rented split node with fewer usable free ports than it
    has minimum-size splits (DAH-3698, owner rule 26 Oct 2026: one usable, unique renter port per
    minimum-size split). `available_port_count` is the distinct free verified ports PortCountCheck
    wrote into the spec (the tenant's ports are already left out); `required_port_count` is one per
    free split, and never below MIN_PORT_COUNT, the free ports the rent path needs for any rental."""

    available_port_count: int
    required_port_count: int
    free_split_count: int
    paid_split_count: int  # splits that have a port: their GPUs keep the idle pay
    unpaid_gpu_count: int
    # the count is this deferred cycle's filler ports (DAH-5851), not a measure of the node's free ports
    port_check_deferred: bool = False
    # why it was deferred (ContextState.port_check_deferred_cause): the provider is told this cause
    port_check_deferred_cause: str = "disk_pressure"


class DiskLimitedRemainder(BaseModel):
    """The free remainder of a partially rented split node that SplitDiskCheck (`specs.split_disk`) lists fewer
    free GPUs of than it has (DAH-4961): only the listed ones earn idle pay."""

    free_split_count: int
    paid_split_count: int  # splits with disk room: their GPUs keep the idle pay
    unpaid_gpu_count: int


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
    # None in a snapshot saved before the miner pool was read: its estimates price no USD pay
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


@dataclass
class _PartiallyRentedSplitPortions:
    """The two virtual JobResults a partially rented split node is scored as (DAH-2467).

    `sibling_results` is the miner's own list that both portions live in during scoring, so the
    free portion can be folded back out of it once both are scored.
    """

    sibling_results: list[JobResult]
    rented_portion: JobResult
    free_portion: JobResult


class RentalPriceIncentive(DefaultIncentive):
    """Rental price incentive algorithm.

    Implements a three-phase algorithm:
    - Phase 1: Exclude unrented eligible GPUs from mining scores
    - Phase 2: Calculate dynamic emission splits based on rental costs
    - Phase 3: Distribute weights across burn/mining/rental pools

    Cap dilution is applied per `(base_model, gpu_count_bucket)`. An executor is
    rated against its `gpu_count` bucket; a split-capable executor falls back to
    its `gpu_splitting_min_count` tier when the `gpu_count` bucket has no cap
    configured, or (DAH-2528) when that bucket is over cap and the whole node
    fits under the split tier's cap.
    """

    def __init__(self, *args, snapshot: "RentalPriceSnapshot | None" = None, **kwargs):
        """Initialize rental price incentive algorithm.

        Args:
            config: Incentive configuration with rental_incentive_gpu_types,
                   max_unrented_gpus (dict[base_model, dict[bucket, cap]]),
                   and rental_prices_per_hour
            rates: Prices and GPU rates for this calculation
            snapshot: Optional snapshot to seed accumulated state (for estimation)
        """
        super().__init__(*args, **kwargs)

        # Bucket-keyed state. Key = (base_model, bucket).
        self.unrented_count_by_bucket: dict[tuple[str, int], int] = {}
        self._weighted_rate_sum_by_bucket: dict[tuple[str, int], float] = {}
        self.cap_multiplier_by_bucket: dict[tuple[str, int], float] = {}
        # DAH-2528: split-capable idle executors pinned to their gpu_count bucket,
        # revisited once per-bucket fill is known. Items: (base_model, result).
        self._split_fallback_candidates: list[tuple[str, JobResult]] = []
        # Spot-node pay and secure-floor top-ups, in USD/hour. No cap on the share (owner rule): they
        # are paid on top of the burn-capped rental share, from `unbucketed_share`, and sit in no
        # secure bucket, so they never dilute a secure node. Spot nodes face their own per-bucket
        # cap at the secure numbers (DAH-5944, spot_count_by_bucket).
        self._unbucketed_rental_cost = 0.0
        self.unbucketed_share = 0.0
        self.unbucketed_share_raw = 0.0
        self.unbucketed_paid_fraction = 1.0
        # Idle spot nodes priced this cycle, scaled to their GPU model's filler earnings once all are known.
        self._spot_pay_candidates: list[tuple[str, JobResult]] = []
        # DAH-5944: idle spot GPUs per (base_model, bucket), a pool of their own under the secure caps.
        self.spot_count_by_bucket: dict[tuple[str, int], int] = {}
        # every Spot node counted there, diluted by _dilute_spot_pay_over_cap whichever pay list it is on
        self._spot_cap_members: list[tuple[str, JobResult]] = []
        # Idle secure nodes the secure floor may lift once the cap multipliers are known.
        self._secure_floor_candidates: list[tuple[str, JobResult]] = []
        self.total_rental_cost = 0.0
        self.rental_share = 0.0
        self.rental_share_raw = 0.0
        self.burn_share = 0.0
        self.total_burn_emission = self.policy.total_burn_emission
        self.epoch_subnet_emission: float = 0.0
        self.validator_tao_price_usd: float | None = None
        self.validator_alpha_rate_tao_per_block: float | None = None
        # alpha per block the chain pays miners, read from the metagraph; None means no pay can be converted
        self.miner_pool_ratio: float | None = None
        # Store the snapshot so estimation can derive per-model totals from it.
        self._seed_snapshot = snapshot

        # validate configs
        for base_model in self.config.rental_incentive_gpu_types:
            assert base_model in self.policy.base_gpu_map.values(), f"Base model {base_model} not found in BASE_GPU_MAP"

        for gpu_type in self.config.rental_prices_per_hour.keys():
            assert gpu_type in self.policy.base_gpu_map, f"GPU type {gpu_type} not found in BASE_GPU_MAP"

        if snapshot:
            self._seed_state_from_snapshot(snapshot)
            self.total_mining_score = snapshot.mining.total_mining_score
            self.epoch_subnet_emission = snapshot.epoch_subnet_emission
            self.miner_pool_ratio = snapshot.miner_pool_ratio

    def _seed_state_from_snapshot(self, snapshot: "RentalPriceSnapshot") -> None:
        """Restore bucket-keyed state from a snapshot."""
        for key_str, state in snapshot.rental.by_bucket.items():
            base_model, bucket_str = key_str.rsplit("·", 1)
            key = (base_model, int(bucket_str))
            self.unrented_count_by_bucket[key] = state.unrented_count
            self._weighted_rate_sum_by_bucket[key] = state.weighted_rate_sum
        # An approximation: the secure-floor top-ups in this sum were computed with the live cycle's
        # cap multipliers and are not recomputed when an estimate adds a node to a bucket. The
        # estimate's hypothetical node carries no filler average, so it shows no floor top-up.
        self._unbucketed_rental_cost = snapshot.rental.unbucketed_rental_cost

    def get_base_model_for_gpu(self, gpu_model: str) -> str:
        base_model = self.policy.base_gpu_map[gpu_model]
        return base_model

    def _is_over_soft_price_limit(self, result: JobResult) -> bool:
        # miner price_per_gpu above the market p90 ceiling (p90 * soft_limit_price_rate)
        price_per_gpu = result.executor_info.price_per_gpu
        if not price_per_gpu:
            return False
        # machine_prices_p90 is partial: GPUs without market data keep full incentive
        p90 = self.policy.machine_prices_p90.get(result.gpu_model)
        if not p90:
            return False
        return price_per_gpu > p90 * self.policy.soft_limit_price_rate

    def _log_soft_price_limit(self, result: JobResult) -> None:
        # structured log for every unrented executor over the p90 soft ceiling
        p90 = self.policy.machine_prices_p90.get(result.gpu_model)
        rate = self.policy.soft_limit_price_rate
        logger.info(
            _m(
                "Unrented executor over market p90 soft price limit",
                extra={
                    "executor_id": str(result.executor_info.uuid),
                    "gpu_model": result.gpu_model,
                    "gpu_count": result.gpu_count,
                    "price_per_gpu": result.executor_info.price_per_gpu,
                    "machine_price_p90": p90,
                    "soft_limit_rate": rate,
                    "soft_limit_threshold": p90 * rate if p90 else None,
                    "enforced": True,
                    "reason": ZeroIncentiveReason.PRICE_ABOVE_MARKET_P90_SOFT_LIMIT,
                    "pool": "rental_excluded",
                },
            )
        )

    def _insufficient_disk(self, result: JobResult, log_if_cannot_measure: bool = True) -> InsufficientDisk | None:
        # machine whose disk is below the required margin over its GPU VRAM; None when it
        # clears the margin or the scrape is unusable. log_if_cannot_measure is False for a node that
        # is already excluded: "unrented incentive kept" would be false for it
        spec = result.spec
        if not spec:
            # no scrape at all: a synthetic or estimated job result, nothing to measure
            return None
        try:
            gpu_details = (spec.get("gpu") or {}).get("details") or []
            vram_gb = sum(float(gpu.get("capacity") or 0) for gpu in gpu_details) / 1024  # capacity is MB
            # total size of the filesystem the scrape reports, not free space: free is
            # distorted by preallocated volumes
            disk_gb = float((spec.get("hard_disk") or {}).get("total") or 0) / 1024 ** 2  # total is kB
        except (AttributeError, TypeError, ValueError) as exc:
            # the scrape is produced on the miner's machine, and calculate_mining_scores has no
            # per-result guard: raising here would cost EVERY miner this cycle's weights
            if log_if_cannot_measure:
                self._log_insufficient_disk_unmeasured(result, f"unreadable scrape: {exc!r}")
            return None
        scrape_error = str(spec.get("hard_disk_scrape_error") or "")
        marker_at = scrape_error.find(CONTAINERD_ROOT_UNKNOWN)
        if vram_gb > 0 and marker_at >= 0:
            # the scrape could not find where Docker's containerd store keeps containers: fail closed,
            # or hiding the store's root would pass the gate (liumd's CONTAINERD_ROOT_UNKNOWN).
            # The marker wins over any total: VerifyX later fills totals from another filesystem
            return InsufficientDisk(
                vram_gb=round(vram_gb, 1),
                disk_gb=0.0,
                rate=MIN_DISK_TO_VRAM_RATE,
                disk_unknown=True,
                # miner-supplied text, shown back to that miner: bounded so it cannot flood the log line
                unknown_cause=scrape_error[marker_at:][:300].rstrip("\"')"),
                needs_ctr=CONTAINERD_NO_CTR in scrape_error[marker_at:],
            )
        if vram_gb <= 0 or disk_gb <= 0:
            # either number missing or zeroed: fail open, nobody loses incentive over telemetry
            if log_if_cannot_measure:
                self._log_insufficient_disk_unmeasured(result, "vram or disk missing from the scrape")
            return None
        # round before comparing, so the numbers the miner is shown are the ones that were compared
        vram_gb = round(vram_gb, 1)
        disk_gb = round(disk_gb, 1)
        if vram_gb * MIN_DISK_TO_VRAM_RATE <= disk_gb:
            return None
        return InsufficientDisk(vram_gb=vram_gb, disk_gb=disk_gb, rate=MIN_DISK_TO_VRAM_RATE)

    def _insufficient_ram(self, result: JobResult, log_if_cannot_measure: bool = True) -> InsufficientRam | None:
        # machine whose RAM is below the required share of its GPU VRAM; None when it clears it or the
        # scrape is unusable (fail open, as the disk gate: nobody loses incentive over telemetry)
        spec = result.spec
        if not spec:
            return None
        try:
            gpu_details = (spec.get("gpu") or {}).get("details") or []
            vram_gb = sum(float(gpu.get("capacity") or 0) for gpu in gpu_details) / 1024  # capacity is MB
            ram_gb = float((spec.get("ram") or {}).get("total") or 0) / 1024**2  # MemTotal, kB
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            if log_if_cannot_measure:
                self._log_insufficient_ram_unmeasured(result, f"unreadable scrape: {exc!r}")
            return None
        if not (vram_gb > 0 and ram_gb > 0):
            if log_if_cannot_measure:
                self._log_insufficient_ram_unmeasured(result, "vram or ram missing from the scrape")
            return None
        if ram_gb * RAM_MEMTOTAL_TOLERANCE >= vram_gb * MIN_RAM_TO_VRAM_RATE:
            return None
        required_ram_gb = round(vram_gb * MIN_RAM_TO_VRAM_RATE / RAM_MEMTOTAL_TOLERANCE, 1)
        if required_ram_gb * RAM_MEMTOTAL_TOLERANCE < vram_gb * MIN_RAM_TO_VRAM_RATE:
            # nearest rounding went below the floor: name the next reading the check above accepts
            required_ram_gb = round(required_ram_gb + 0.1, 1)
        # rounded only for the report: the check above must use the raw readings
        return InsufficientRam(
            vram_gb=round(vram_gb, 1),
            ram_gb=round(ram_gb, 1),
            rate=MIN_RAM_TO_VRAM_RATE,
            required_ram_gb=required_ram_gb,
        )

    def _log_insufficient_ram_unmeasured(self, result: JobResult, cause: str) -> None:
        # gate could not run: a shadow report must not read this executor as "RAM is fine"
        logger.warning(
            _m(
                "Cannot measure system RAM against GPU VRAM; unrented incentive kept",
                extra={
                    "executor_id": str(result.executor_info.uuid),
                    "gpu_model": result.gpu_model,
                    "gpu_count": result.gpu_count,
                    "cause": cause,
                    "reason": "insufficient_ram_unmeasured",
                },
            )
        )

    def _log_insufficient_ram(self, result: JobResult, measured: InsufficientRam) -> None:
        # structured log for every rental-eligible unrented executor short on RAM for its VRAM
        logger.info(
            _m(
                "Unrented executor has less system RAM than its GPU VRAM requires",
                extra={
                    "executor_id": str(result.executor_info.uuid),
                    "gpu_model": result.gpu_model,
                    "gpu_count": result.gpu_count,
                    "total_vram_gb": measured.vram_gb,
                    "total_ram_gb": measured.ram_gb,
                    "required_ram_gb": measured.required_ram_gb,
                    "min_ram_to_vram_rate": measured.rate,
                    "enforced": True,
                    "reason": ZeroIncentiveReason.INSUFFICIENT_RAM_FOR_VRAM,
                    "pool": "rental_excluded",
                },
            )
        )

    def _log_insufficient_disk_unmeasured(self, result: JobResult, cause: str) -> None:
        # gate could not run: a shadow report must not read this executor as "disk is fine"
        logger.warning(
            _m(
                "Cannot measure total disk against GPU VRAM; unrented incentive kept",
                extra={
                    "executor_id": str(result.executor_info.uuid),
                    "gpu_model": result.gpu_model,
                    "gpu_count": result.gpu_count,
                    "cause": cause,
                    "reason": "insufficient_disk_unmeasured",
                },
            )
        )

    def _log_insufficient_disk(self, result: JobResult, measured: InsufficientDisk) -> None:
        # structured log for every rental-eligible unrented executor short on disk for its VRAM
        logger.info(
            _m(
                "Unrented executor has less total disk than its GPU VRAM requires",
                extra={
                    "executor_id": str(result.executor_info.uuid),
                    "gpu_model": result.gpu_model,
                    "gpu_count": result.gpu_count,
                    "total_vram_gb": measured.vram_gb,
                    "total_disk_gb": None if measured.disk_unknown else measured.disk_gb,
                    # unknown is not measured-short: a dashboard on this line must not count it as disk-short
                    "disk_unknown": measured.disk_unknown,
                    "min_disk_to_vram_rate": measured.rate,
                    "enforced": True,
                    "reason": ZeroIncentiveReason.INSUFFICIENT_DISK_FOR_VRAM,
                    "pool": "rental_excluded",
                },
            )
        )

    def _missing_full_8x_capability(
        self, result: JobResult, base_model: str
    ) -> MissingFull8xCapability | None:
        # None also when the machine is out of the gate's scope: not a full 8x machine, or unscraped
        if result.gpu_count != FULL_8X_CAPABILITY_GPU_COUNT:
            return None
        if base_model not in FULL_8X_CAPABILITY_BASE_MODELS:
            return None
        if result.spec is None:
            # no scrape at all: a synthetic or estimated job result, nothing to measure
            return None
        ncu_profiling_access = result.spec.get("ncu_profiling_access")
        # min_gpu_count equal to the node size is whole-host-only in practice (rent_executor
        # rejects smaller requests), so it does not count as splitting
        has_real_splitting: bool = bool(
            result.supports_gpu_splitting
            and result.gpu_splitting_min_count
            and result.gpu_splitting_min_count < result.gpu_count
        )
        # DAH-2594 — a CVM provider has no access to the host GPU drivers, so NCU counters are
        # unreachable by construction; a verified TDX quote is that machine's capability path.
        # The quote alone, not JobResult.tdx_attestation_passed: that flag also drops on a failed
        # GPU-CC verdict, which is observe-only today, so a CVM submitting failing GPU evidence
        # would earn less than one submitting none. GPU attestation is observe-only (DAH-4904).
        attested_cvm: bool = result.attestation_digest is not None
        if (
            ncu_profiling_access == NCU_PROFILING_UNRESTRICTED
            or has_real_splitting
            or attested_cvm
        ):
            return None
        return MissingFull8xCapability(
            ncu_profiling_access=ncu_profiling_access,
            ncu_profiling_scrape_error=result.spec.get("ncu_profiling_scrape_error"),
        )

    def _log_full_8x_capability_limit(
        self, result: JobResult, missing: MissingFull8xCapability
    ) -> None:
        # structured log for every rental-eligible 8x executor lacking all capabilities
        logger.info(
            _m(
                "Unrented full 8x executor has no NCU profiling, GPU splitting "
                "or confidential computing",
                extra={
                    "executor_id": str(result.executor_info.uuid),
                    "gpu_model": result.gpu_model,
                    "gpu_count": result.gpu_count,
                    "ncu_profiling_access": missing.ncu_profiling_access,
                    # tells a shadow report apart: probe failed vs provider left counters closed
                    "ncu_profiling_scrape_error": missing.ncu_profiling_scrape_error,
                    "supports_gpu_splitting": result.supports_gpu_splitting,
                    "gpu_splitting_min_count": result.gpu_splitting_min_count,
                    # separates a self-declared CVM whose TDX quote did not verify from an
                    # ordinary host; attestation_digest is None on every line emitted here
                    "tdx_quote_present": bool(result.executor_info.tdx_quote),
                    "enforced": True,
                    "reason": ZeroIncentiveReason.FULL_8X_WITHOUT_NCU_OR_SPLIT,
                    "pool": "rental_excluded",
                },
            )
        )

    def _power_cap_incapable(self, result: JobResult, log_if_cannot_measure: bool = True) -> PowerCapIncapable | None:
        # None whenever the scrape does not PROVE the container cannot cap: a missing or
        # unreadable probe (validator older than DAH-2705, probe error) must never cost a
        # miner the incentive, so every unknown fails open. log_if_cannot_measure as in _insufficient_disk
        if result.spec is None:
            # no scrape at all: a synthetic or estimated job result, nothing to measure
            return None
        cap_eff: Any = result.spec.get("container_cap_eff")
        owner_uid: Any = result.spec.get("nvidiactl_owner_uid")
        # the scrape is written on the miner's machine: a wrong JSON type is a missing
        # reading, not a breach. bool is excluded explicitly - it passes isinstance(int)
        # and would otherwise read as uid 1, i.e. "not root", i.e. a penalty.
        if not isinstance(cap_eff, str) or not isinstance(owner_uid, int) or isinstance(owner_uid, bool):
            if log_if_cannot_measure:
                self._log_power_cap_unmeasured(result, "cap_eff or nvidiactl owner missing from the scrape")
            return None
        try:
            capability_mask: int = int(cap_eff, 16)
        except ValueError:
            if log_if_cannot_measure:
                self._log_power_cap_unmeasured(result, f"unreadable capability mask: {cap_eff!r}")
            return None
        has_sys_admin: bool = bool(capability_mask >> CAP_SYS_ADMIN_BIT & 1)
        if has_sys_admin and owner_uid == NVIDIACTL_ROOT_UID:
            return None
        return PowerCapIncapable(container_cap_eff=cap_eff, nvidiactl_owner_uid=owner_uid)

    def _log_power_cap_unmeasured(self, result: JobResult, cause: str) -> None:
        # gate could not run: a shadow report must not read this executor as "can be capped".
        # The probe's own error is carried so a broken probe is separable from a host that
        # simply never reported the readings.
        logger.warning(
            _m(
                "Cannot measure whether the executor container can apply a GPU power cap; "
                "unrented incentive kept",
                extra={
                    "executor_id": str(result.executor_info.uuid),
                    "gpu_model": result.gpu_model,
                    "gpu_count": result.gpu_count,
                    "cause": cause,
                    "power_cap_probe_error": (result.spec or {}).get("power_cap_probe_error"),
                    "reason": "power_cap_capability_unmeasured",
                },
            )
        )

    def _log_power_cap_limit(self, result: JobResult, incapable: PowerCapIncapable) -> None:
        logger.info(
            _m(
                "Unrented executor cannot apply a GPU power cap",
                extra={
                    "executor_id": str(result.executor_info.uuid),
                    "gpu_model": result.gpu_model,
                    "gpu_count": result.gpu_count,
                    "container_cap_eff": incapable.container_cap_eff,
                    "nvidiactl_owner_uid": incapable.nvidiactl_owner_uid,
                    "enforced": True,
                    "reason": ZeroIncentiveReason.CANNOT_APPLY_GPU_POWER_CAP,
                    "pool": "rental_excluded",
                },
            )
        )

    @staticmethod
    def _port_limited_remainder(result: JobResult) -> PortLimitedRemainder | None:
        # None whenever the spec does not carry a readable count: a synthetic result or an
        # older validator must never cost a miner the incentive.
        if not result.is_split_remainder or result.spec is None or not result.gpu_splitting_min_count:
            return None
        # a single failed port verification is not a verdict (PortConnectivityCheck's first miss)
        if result.spec.get("port_verify_first_miss") is True:
            return None
        # a Lium filler does not exempt it: not rentable on Lium means no idle pay
        available: Any = result.spec.get("available_port_count")
        # bool is excluded explicitly - it passes isinstance(int) and would read True as 1
        if not isinstance(available, int) or isinstance(available, bool):
            return None
        verified: Any = result.spec.get("verified_ports")
        if isinstance(verified, list):
            # a port two mappings both publish can still serve only one renter
            available = min(available, len(set(verified)))
        free_gpu_count: int = result.gpu_count + result.port_unpaid_gpu_count
        free_split_count: int = free_gpu_count // result.gpu_splitting_min_count
        # DAH-5851: a deferred port check lists the last completed check's ports but pays only from this cycle's
        deferred: Any = result.spec.get("deferred_idle_pay_port_count")
        # the listed ports would pay every free split: only the deferral limits the pay, not the node's ports
        port_check_deferred: bool = free_split_count > 0 and available >= max(free_split_count, MIN_PORT_COUNT)
        if isinstance(deferred, int) and not isinstance(deferred, bool):
            available = min(available, deferred)
        else:
            port_check_deferred = False
        # the rent path refuses any pod below MIN_PORT_COUNT free ports, so below it no split is rentable
        paid_split_count: int = min(free_split_count, available) if available >= MIN_PORT_COUNT else 0
        # free GPUs below one whole split can't be listed or rented, so they get no idle pay either
        if free_split_count > 0 and available >= MIN_PORT_COUNT and paid_split_count >= free_split_count:
            return None
        cause: Any = result.spec.get("port_check_deferred_cause")
        return PortLimitedRemainder(
            available_port_count=available,
            required_port_count=max(free_split_count, MIN_PORT_COUNT),
            free_split_count=free_split_count,
            paid_split_count=paid_split_count,
            # GPUs left over below one split ride with the last paid split, so only whole splits go unpaid
            unpaid_gpu_count=free_gpu_count
            if paid_split_count == 0
            else (free_split_count - paid_split_count) * result.gpu_splitting_min_count,
            port_check_deferred=port_check_deferred,
            # an older validator's spec carries no cause: its deferrals were all disk pressure
            port_check_deferred_cause=cause if isinstance(cause, str) else "disk_pressure",
        )

    @staticmethod
    def _disk_limited_remainder(result: JobResult) -> DiskLimitedRemainder | None:
        # None when the spec carries no readable sizing (unsplit node, older validator): no change to idle pay
        if not result.is_split_remainder or result.spec is None or not result.gpu_splitting_min_count:
            return None
        sizing: Any = result.spec.get("split_disk")
        if not isinstance(sizing, dict):
            return None
        listable: Any = sizing.get("listable_split_count")
        # the listing offers exactly listable_gpu_count free GPUs, so scoring pays the same count
        listable_gpus: Any = sizing.get("listable_gpu_count")
        if any(not isinstance(v, int) or isinstance(v, bool) for v in (listable, listable_gpus)):
            return None
        free_gpu_count: int = result.gpu_count + result.port_unpaid_gpu_count
        paid_gpu_count: int = min(free_gpu_count, max(listable_gpus, 0))
        if paid_gpu_count >= free_gpu_count:
            return None
        return DiskLimitedRemainder(
            free_split_count=free_gpu_count // result.gpu_splitting_min_count,
            paid_split_count=max(listable, 0) if paid_gpu_count else 0,
            unpaid_gpu_count=free_gpu_count - paid_gpu_count,
        )

    def _log_disk_limited_remainder(self, result: JobResult, disk_limited: DiskLimitedRemainder) -> None:
        logger.info(
            _m(
                "Free remainder of a partially rented split node has too little free disk to be listed",
                extra={
                    "executor_id": str(result.executor_info.uuid),
                    "gpu_model": result.gpu_model,
                    "gpu_count": result.gpu_count,
                    "free_split_count": disk_limited.free_split_count,
                    "paid_split_count": disk_limited.paid_split_count,
                    "unpaid_gpu_count": disk_limited.unpaid_gpu_count,
                    "enforced": True,
                    "reason": ZeroIncentiveReason.DISK_LIMITED_REMAINDER,
                    "pool": "rental_partial" if disk_limited.paid_split_count else "rental_excluded",
                },
            )
        )

    def _log_port_limited_remainder(
        self, result: JobResult, port_limited: PortLimitedRemainder
    ) -> None:
        # structured log for every split remainder under the marketplace port floor; the reason
        # code is what Loki and the provider dashboard (DAH-3699) key off
        logger.info(
            _m(
                "Free remainder of a partially rented split node is below the marketplace port floor",
                extra={
                    "executor_id": str(result.executor_info.uuid),
                    "gpu_model": result.gpu_model,
                    "gpu_count": result.gpu_count,
                    "available_port_count": port_limited.available_port_count,
                    "required_port_count": port_limited.required_port_count,
                    "free_split_count": port_limited.free_split_count,
                    "paid_split_count": port_limited.paid_split_count,
                    "unpaid_gpu_count": port_limited.unpaid_gpu_count,
                    "enforced": True,
                    "reason": ZeroIncentiveReason.PORT_CHECK_DEFERRED_REMAINDER
                    if port_limited.port_check_deferred
                    else ZeroIncentiveReason.PORT_LIMITED_REMAINDER,
                    "pool": "rental_partial" if port_limited.paid_split_count else "rental_excluded",
                },
            )
        )

    def _reasons_excluded_from_both_pools(self, job_result: JobResult) -> list[MinerLogLine]:
        """Every reason the executor is excluded from BOTH incentive pools, in catalog order.

        The first entry is the one the old first-match evaluation reported. Empty when no hard
        exclusion applies (the executor may still be gated later by a rental-pool-only gate).
        """
        exclusions: list[MinerLogLine] = []
        if job_result.is_provider_banned:
            exclusions.append(MinerLogLine.no_payout_because_banned_network_abuse(job_result))
        if job_result.is_spot and not (
            self._on_spot_pay_path(job_result) or earns_spot_rental_incentive(job_result, enabled=self.policy.enable_spot_rental_incentive)
        ):
            exclusions.append(MinerLogLine.no_payout_because_spot_tier(job_result))
        if job_result.is_provider_email_held:
            exclusions.append(MinerLogLine.no_payout_because_email_not_confirmed(job_result))
        # A held new node has no listing row, so its Discord state is unknown; one reason is enough.
        elif is_missing_discord_after_cutoff(job_result):
            exclusions.append(MinerLogLine.no_payout_because_discord_not_connected(job_result))
        if job_result.is_new_rentals_paused and not job_result.is_rented:
            exclusions.append(MinerLogLine.no_payout_because_paused_for_new_rentals(job_result))
        if job_result.is_filler_low_output and not job_result.is_rented:
            exclusions.append(MinerLogLine.no_payout_because_filler_low_output(job_result))
        if job_result.is_in_maintenance:
            exclusions.append(MinerLogLine.no_payout_because_provider_maintenance(job_result))
        if job_result.default_job_owner == DEFAULT_JOB_OWNER_MINER and not job_result.is_rented:
            exclusions.append(MinerLogLine.no_payout_because_running_own_default_job(job_result))
        if job_result.is_hotkey_excluded_from_scoring:
            exclusions.append(MinerLogLine.no_payout_because_hotkey_excluded_from_scoring(job_result))
        return exclusions

    @staticmethod
    def _resolve_bucket(result: JobResult, cap_spec: dict[int, int]) -> int:
        """Pick the gpu_count bucket the executor is rated against.

        Non-splitting executor always uses `gpu_count`. A splitting-capable
        executor prefers the `gpu_count` bucket when it is configured with a
        positive cap, otherwise falls back to the `min_count` tier.
        """
        if not (result.supports_gpu_splitting and result.gpu_splitting_min_count):
            return result.gpu_count
        # DAH-2467: a remainder never claims a bundle tier that whole-node providers compete for.
        # Its own size IS rentable as one bundle — this is a pricing decision, not a limitation.
        if result.is_split_remainder:
            return result.gpu_splitting_min_count
        if cap_spec.get(result.gpu_count, 0) > 0:
            return result.gpu_count
        return result.gpu_splitting_min_count

    @staticmethod
    def _bucket_key_str(base_model: str, bucket: int) -> str:
        return f"{base_model}·{bucket}"

    def prepare_mining_scores(self) -> None:
        # Partial rentals earn in both pools. Cost includes both portions before prices are read.
        self._split_portions = self._expand_partially_rented_split_results()
        super().prepare_mining_scores()
        self._calculate_rental_cost()

    def finish_mining_scores(self, rates: ScoringRates, observe_portions: PortionObserver | None = None) -> None:
        # Observe the portions before restoring whole nodes for publication.
        super().finish_mining_scores(rates, observe_portions)
        self._merge_partially_rented_split_results(self._split_portions)
        self._split_portions.clear()

    def _expand_partially_rented_split_results(self) -> list[_PartiallyRentedSplitPortions]:
        split_portions: list[_PartiallyRentedSplitPortions] = []
        for sibling_results in self.job_results.values():
            for result in list(sibling_results):
                free_gpu_count: int | None = self._free_gpu_count_of_partially_rented_split(result)
                if free_gpu_count is None:
                    continue
                rented_gpu_count: int = result.rented_gpu_count
                free_portion = result.model_copy(update={"incentive_logs": [], "zero_incentive_reasons": []})
                free_portion.gpu_count = free_gpu_count
                free_portion.is_rented = False
                free_portion.is_split_remainder = True
                # the average is per GPU-hour of the fillers on nodes of this GPU configuration, the free
                # GPUs of partly rented ones included, so a Spot remainder is paid against it; a secure
                # remainder takes no floor top-up, as before
                if not free_portion.is_spot:
                    free_portion.filler_revenue_per_gpu_hour = None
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

    @staticmethod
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

    @staticmethod
    def _merge_partially_rented_split_results(split_portions: list[_PartiallyRentedSplitPortions]) -> None:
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

    def _pre_process_job_result(self, hotkey: str, result: JobResult) -> None:
        """Aggregate per-`(base_model, bucket)` metrics for the rental-share
        algorithm. A split-capable executor lands in its `gpu_count` bucket when
        that bucket has a configured cap (falling back to its
        `gpu_splitting_min_count` tier only when it has none); its rate is the
        best of the bundle rate and the min-count rate. Occupancy-aware
        reassignment happens later in `_reassign_split_candidates`, once every
        bucket's fill is known.
        """
        self._record_outdated_image_reason(result)
        if not result.is_successful:
            self._record_validation_failed_reason(result)
            return

        super()._pre_process_job_result(hotkey, result)

        if result.spot_pay_candidate:
            self._price_spot_node(result)
            return

        # Check if GPU is eligible
        base_model = self.get_base_model_for_gpu(result.gpu_model)
        if base_model not in self.config.rental_incentive_gpu_types:
            return

        #  calculate unrented gpu count that's eligible for rental price incentive
        if result.eligible_for_rental_share:
            result.hourly_rate = self._listed_hourly_rate(result)

            # Sysbox penalty is applied later via effective_rate, not baked into hourly_rate
            result.sysbox_multiplier = 1.0 if result.sysbox_runtime else 0.0

            # Minimum NVIDIA driver penalty: applied later via effective_rate
            result.driver_multiplier = get_min_driver_multiplier(
                result.nvidia_driver_version, is_split_remainder=result.is_split_remainder, policy=self.policy.driver
            )

            cap_spec = self.config.max_unrented_gpus.get(base_model, {})
            bucket = self._resolve_bucket(result, cap_spec)
            max_cap = cap_spec.get(bucket, 0)
            result.count_bucket = bucket
            result.max_cap = max_cap
            if result.is_flex:
                result.flex_spot_half_rate = self._flex_spot_half_rate(result) if max_cap > 0 else 0.0
                self._unbucketed_rental_cost += result.gpu_count * result.flex_spot_half_rate

            # accumulate raw unrented GPU count and weighted rate sum per bucket
            if result.hourly_rate > 0 and max_cap > 0:
                key = (base_model, bucket)
                self.unrented_count_by_bucket[key] = (
                    self.unrented_count_by_bucket.get(key, 0) + result.gpu_count
                )
                self._weighted_rate_sum_by_bucket[key] = (
                    self._weighted_rate_sum_by_bucket.get(key, 0.0)
                    + result.gpu_count
                    * self._bucket_rate(result)
                    * result.sysbox_multiplier
                    * result.driver_multiplier
                )
                if result.filler_revenue_per_gpu_hour is not None:
                    self._secure_floor_candidates.append((base_model, result))

                # DAH-2528: a split-capable node pinned to its gpu_count bucket may
                # still be moved to its split tier if the bucket turns out over cap.
                if (
                    result.supports_gpu_splitting
                    and result.gpu_splitting_min_count
                    and bucket == result.gpu_count
                    and bucket != result.gpu_splitting_min_count
                ):
                    self._split_fallback_candidates.append((base_model, result))

    def _reassign_split_candidates(self) -> None:
        """DAH-2528: occupancy-aware bucket fallback for split-capable idle executors.

        `_resolve_bucket` pins a split-capable executor to its `gpu_count` bucket
        whenever that bucket has a configured cap, no matter how crowded it is. This
        second pass runs once every bucket's fill is known: it moves a node out of an
        over-cap `gpu_count` bucket into its `gpu_splitting_min_count` tier, but only
        when the whole node fits under the target cap — a move never pushes the target
        over cap, so nodes already rated there are never diluted by a newcomer. Greedy
        in ascending executor-uuid order, so an unchanged fleet reproduces identical
        assignments every cycle.
        """
        candidates = sorted(
            self._split_fallback_candidates,
            key=lambda item: str(item[1].executor_info.uuid),
        )
        for base_model, result in candidates:
            src_bucket = result.count_bucket
            tgt_bucket = result.gpu_splitting_min_count
            cap_spec = self.config.max_unrented_gpus.get(base_model, {})
            src_cap = cap_spec.get(src_bucket, 0)
            tgt_cap = cap_spec.get(tgt_bucket, 0)
            if tgt_cap <= 0:
                continue
            src_key = (base_model, src_bucket)
            tgt_key = (base_model, tgt_bucket)
            src_count = self.unrented_count_by_bucket.get(src_key, 0)
            if src_count <= src_cap:
                # source bucket pays full weight already (or emptied by earlier moves)
                continue
            tgt_count = self.unrented_count_by_bucket.get(tgt_key, 0)
            if tgt_count + result.gpu_count > tgt_cap:
                # the whole node must fit: never over-fill the target
                continue
            # Admission implies the move pays strictly better: the target ends at or
            # under cap (multiplier exactly 1.0) while the source is strictly over
            # cap (multiplier < 1.0).
            src_multiplier = min(src_count, src_cap) / src_count

            weighted_rate = (
                result.gpu_count
                * self._bucket_rate(result)
                * result.sysbox_multiplier
                * result.driver_multiplier
            )
            self.unrented_count_by_bucket[src_key] = src_count - result.gpu_count
            self._weighted_rate_sum_by_bucket[src_key] -= weighted_rate
            self.unrented_count_by_bucket[tgt_key] = tgt_count + result.gpu_count
            self._weighted_rate_sum_by_bucket[tgt_key] = (
                self._weighted_rate_sum_by_bucket.get(tgt_key, 0.0) + weighted_rate
            )
            result.bucket_reassigned_from = src_bucket
            result.bucket_reassigned_from_multiplier = src_multiplier
            result.count_bucket = tgt_bucket
            result.max_cap = tgt_cap

    def _calculate_rental_cost(self) -> None:
        # DAH-2528: rebalance split-capable nodes before multipliers are computed.
        self._reassign_split_candidates()

        # Step 1: cap multiplier per (base_model, bucket).
        for (base_model, bucket), unrented_count in self.unrented_count_by_bucket.items():
            max_cap = self.config.max_unrented_gpus.get(base_model, {}).get(bucket, 0)
            if unrented_count > 0 and max_cap > 0:
                self.cap_multiplier_by_bucket[(base_model, bucket)] = (
                    min(unrented_count, max_cap) / unrented_count
                )

        # Step 2: total_rental_cost from per-bucket weighted rate sums.
        for key, weighted_sum in self._weighted_rate_sum_by_bucket.items():
            cap_mult = self.cap_multiplier_by_bucket.get(key, 0.0)
            self.total_rental_cost += cap_mult * weighted_sum
        self._dilute_spot_pay_over_cap()
        self._unbucketed_rental_cost += self._spot_pay_within_filler_earnings()
        self._unbucketed_rental_cost += self._secure_floor_top_up()

    def _on_finish_pre_process(self) -> None:
        # Convert the prepared cost using this cycle's prices.
        rental_share_raw = self._calculate_rental_share(self.total_rental_cost)
        self.rental_share_raw = rental_share_raw

        # Cap rental_share at the burn-emission share (sourced from shared config, DAH-2274)
        total_burn_emission = self.total_burn_emission
        rental_share_capped = rental_share_raw > total_burn_emission
        self.rental_share = min(rental_share_raw, total_burn_emission)

        if rental_share_capped:
            logger.warning(
                _m(
                    "Rental share capped at max burn emission",
                    extra={
                        "rental_share_raw": rental_share_raw,
                        "rental_share_capped": self.rental_share,
                        "max_cap": total_burn_emission,
                        "hint": f"Rental share would have been {rental_share_raw:.4f} but capped at {total_burn_emission}",
                    },
                )
            )

        self._settle_unbucketed_share()

        # Calculate emission splits
        self.burn_share = total_burn_emission - self.rental_share - self.unbucketed_share
        logger.info(
            _m(
                "Final emission splits calculated",
                extra={
                    "rental_share": self.rental_share,
                    "burn_share": self.burn_share,
                    "total_rental_cost": self.total_rental_cost,
                    "unbucketed_share": self.unbucketed_share,
                    "unbucketed_rental_cost": self._unbucketed_rental_cost,
                },
            )
        )

    def _settle_unbucketed_share(self) -> None:
        """Share for spot pay and floor top-ups, on top of the burn-capped rental share.

        The only limit is the pool itself: the mining share, the rental share and this share can
        add up to at most the whole miner emission (1.0), so this share is at most the burn left
        after the rental share. Beyond that it is clamped, so spot pay and floor top-ups shrink
        together and no mining or bucket payee does. At the burn cap there is no room: they are 0.
        The referral pool (default.py) is drawn from the burn remainder after this share, so it
        shrinks first."""
        self.unbucketed_share_raw = self._share_for_rental_cost(self._unbucketed_rental_cost)
        headroom: float = max(0.0, self.total_burn_emission - self.rental_share)
        self.unbucketed_share = min(self.unbucketed_share_raw, headroom)
        self.unbucketed_paid_fraction = (
            self.unbucketed_share / self.unbucketed_share_raw if self.unbucketed_share_raw > 0 else 1.0
        )
        # one line per scoring cycle; an estimate seeded from the snapshot repeats the same numbers
        if self.unbucketed_share_raw > headroom and self._seed_snapshot is None:
            logger.warning(
                _m(
                    "Spot pay and floor top-ups clamped to the incentive pool",
                    extra={
                        "unbucketed_share_raw": self.unbucketed_share_raw,
                        "unbucketed_share": self.unbucketed_share,
                        "unbucketed_rental_cost": self._unbucketed_rental_cost,
                        "mining_share": self.mining_share,
                        "rental_share": self.rental_share,
                    },
                )
            )

    def _share_for_rental_cost(self, rental_cost: float) -> float:
        """The emission share a USD/hour cost is worth this cycle: the rental-share formula."""
        if self.epoch_subnet_emission <= 0 or not self.miner_pool_ratio:
            return 0.0
        return rental_cost * (TEMPO * SECONDS_PER_BLOCK) / 3600 / self.miner_pool_ratio / self.epoch_subnet_emission

    def _pay_unbucketed(self, result: JobResult, top_up_rate: float) -> float:
        """Incentive for `top_up_rate` USD/hour per GPU paid from the unbucketed share."""
        result.unbucketed_share = self.unbucketed_share
        result.unbucketed_rental_cost = self._unbucketed_rental_cost
        result.floor_top_up_rate = top_up_rate
        if self._unbucketed_rental_cost <= 0:
            return 0.0
        return self.unbucketed_share * result.gpu_count * top_up_rate / self._unbucketed_rental_cost

    @property
    def _unbucketed_clamped_to_zero(self) -> bool:
        return self.unbucketed_share_raw > 0 and self.unbucketed_share <= 0

    def _post_process_job_result(self, hotkey: str, result: JobResult) -> JobResult | None:
        """Process a job result.

        Calculate incentive score for the executor.

        Args:
            result: Job execution result to process
        """
        if result.spot_pay_candidate:
            self._set_cycle_formula_context(result)
            result.incentive = self._pay_unbucketed(result, result.effective_rate)
            if result.effective_rate > 0 and self._unbucketed_clamped_to_zero:
                result.record_incentive_log(
                    MinerLogLine.no_payout_because_spot_no_headroom_at_burn_cap(
                        result, self.unbucketed_paid_fraction
                    )
                )
            else:
                result.record_incentive_log(
                    MinerLogLine.spot_pay_incentive_calculated(
                        hotkey,
                        result,
                        secure_rate=self._spot_secure_rate(result),
                        filler_rate=FILLER_REVENUE_PAY_FACTOR * result.filler_revenue_per_gpu_hour,
                        paid_fraction=self.unbucketed_paid_fraction,
                        pay_factor=FILLER_REVENUE_PAY_FACTOR,
                        secure_share=SPOT_IDLE_SECURE_RATE_SHARE,
                    )
                )
            self.miner_incentives[hotkey] = self.miner_incentives.get(hotkey, 0.0) + result.incentive
            return result

        if not result.eligible_for_rental_share:
            result = super()._post_process_job_result(hotkey, result) # use default incentive logic.
            self._set_cycle_formula_context(result)
            return result

        # state updates
        base_model = self.get_base_model_for_gpu(result.gpu_model)
        if result.count_bucket is not None:
            bucket = result.count_bucket
        else:
            cap_spec = self.config.max_unrented_gpus.get(base_model, {})
            bucket = self._resolve_bucket(result, cap_spec)
        key = (base_model, bucket)
        result.total_unrented_by_gpu_type = self.unrented_count_by_bucket.get(key, 0)
        result.cap_dilution_applied = result.total_unrented_by_gpu_type > result.max_cap
        result.rental_share = self.rental_share
        result.burn_share = self.burn_share
        result.total_rental_cost = self.total_rental_cost
        result.unrented_cap_multiplier = self.cap_multiplier_by_bucket.get(key, 0.0)
        diluted_rate: float = self._bucket_rate(result) * result.unrented_cap_multiplier
        floored_rate: float = self._floored_rate(result, diluted_rate)
        # effective_rate is the bucket part only; a floor top-up is its own term (floor_top_up_rate)
        result.effective_rate = diluted_rate * result.sysbox_multiplier * result.driver_multiplier
        if result.is_flex:
            result.flex_midpoint_weight = FLEX_MIDPOINT_WEIGHT
            result.flex_secure_half_rate = floored_rate * result.sysbox_multiplier * result.driver_multiplier
        self._set_cycle_formula_context(result)

        # calculate incentive score
        result.incentive = (
            result.rental_share * result.gpu_count * result.effective_rate / result.total_rental_cost
            if result.total_rental_cost > 0 else 0.0
        )

        # update incentive logs
        report: MinerLogLine = MinerLogLine.rental_incentive_calculated(hotkey, result, bucket)
        result.record_incentive_log(report)

        top_up_rate: float = (floored_rate - diluted_rate) * result.sysbox_multiplier * result.driver_multiplier
        # a FLEX node's spot half is paid where a floor top-up is, from the unbucketed share
        unbucketed_rate: float = top_up_rate + (result.flex_spot_half_rate or 0.0)
        if unbucketed_rate > 0:
            top_up_incentive: float = self._pay_unbucketed(result, unbucketed_rate)
            result.incentive += top_up_incentive
            if result.is_flex:
                result.floor_top_up_rate = top_up_rate
                result.record_incentive_log(
                    MinerLogLine.flex_pay_above_bucket_rate_calculated(
                        result, top_up_incentive, self.unbucketed_paid_fraction
                    )
                )
            elif top_up_incentive > 0:
                result.record_incentive_log(
                    MinerLogLine.secure_filler_revenue_floor_applied(
                        result,
                        diluted_rate,
                        floored_rate,
                        top_up_incentive,
                        self.unbucketed_paid_fraction,
                        floor_factor=SECURE_FILLER_REVENUE_FLOOR_FACTOR,
                    )
                )
            elif self._unbucketed_clamped_to_zero:
                result.record_incentive_log(
                    MinerLogLine.secure_filler_revenue_floor_not_paid(
                        result, diluted_rate, floored_rate, floor_factor=SECURE_FILLER_REVENUE_FLOOR_FACTOR
                    )
                )

        # DAH-2528: tell the miner why the node was rated against its split tier
        if result.bucket_reassigned_from is not None:
            reassigned: MinerLogLine = MinerLogLine.unrented_bucket_reassigned(result)
            result.incentive_logs.append(reassigned.to_log_line())

        self._explain_zero_effective_rate(result, bucket)

        # aggregate miner incentives
        self.miner_incentives[hotkey] = self.miner_incentives.get(hotkey, 0.0) + result.incentive

    def _set_cycle_formula_context(self, result: JobResult) -> None:
        result.rental_share = self.rental_share
        result.rental_share_raw = self.rental_share_raw
        result.burn_share = self.burn_share
        result.total_burn_emission = self.total_burn_emission
        result.total_rental_cost = self.total_rental_cost
        result.validator_tao_price_usd = self.validator_tao_price_usd
        result.validator_alpha_rate_tao_per_block = self.validator_alpha_rate_tao_per_block
        result.estimated_epoch_emission_usd = self.epoch_subnet_emission
        result.tempo_blocks = TEMPO
        result.seconds_per_block = SECONDS_PER_BLOCK
        result.fixed_ratio = self.miner_pool_ratio

    def _explain_zero_effective_rate(self, result: JobResult, bucket: int) -> None:
        """DAH-2327: an eligible unrented executor still finalizes at 0 when any factor of
        effective_rate collapses to 0 (no bucket capacity, driver below minimum, no sysbox).
        Tell the miner every one that did, otherwise the "calculated successfully" report shows
        incentive 0 with no reason."""
        if result.unrented_cap_multiplier == 0:
            reason: MinerLogLine = MinerLogLine.no_payout_because_no_unrented_capacity_for_gpu_count(result, bucket)
            result.record_incentive_log(reason)
        self._record_zero_driver_and_sysbox_reasons(result, result.driver_multiplier, result.sysbox_multiplier)

    @staticmethod
    def _record_zero_driver_and_sysbox_reasons(
        result: JobResult, driver_multiplier: float | None, sysbox_multiplier: float | None
    ) -> None:
        # the two effective_rate factors that are the node's own, not the cohort's
        if driver_multiplier == 0:
            result.record_incentive_log(
                MinerLogLine.no_payout_because_nvidia_driver_below_minimum(result)
            )
        if sysbox_multiplier == 0:
            result.record_incentive_log(MinerLogLine.no_payout_because_sysbox_not_enabled(result))

    @staticmethod
    def _on_spot_pay_path(result: JobResult) -> bool:
        # Only a node on the backend's spot pay list is paid: set to Spot by its provider, or force-spot
        # by a penalty demotion. A banned hotkey, a pin or a no-incentive rental makes a node spot as a
        # restriction, off the list, and it keeps spot_tier, as before. A rented spot node is not on
        # this path (earns_spot_rental_incentive decides its pay); the free remainder of a partially
        # rented one is, priced for its own free GPUs like an idle spot node
        return (
            result.is_spot
            and result.is_on_spot_pay_list
            and not result.is_rented
        )

    @staticmethod
    def _qualify_spot_node(job_result: JobResult, excluded_from_both_pools: bool) -> JobResult:
        """An idle spot node is never in the mining pool and never in a secure bucket. It is paid from
        unbucketed_share, on top of the burn-capped rental share, priced in _price_spot_node, only
        while it runs a Lium filler and its GPU configuration has a filler revenue average. The
        idle-pool gates do not apply: the node is paid for the filler work it does, not for being
        listed for rent."""
        job_result.eligible_for_rental_share = False
        job_result.mining_score = 0
        if excluded_from_both_pools or not (job_result.score > 0 or job_result.job_score > 0):
            return job_result
        # node-wide, which on a partly rented node means its free GPUs: a filler stops when its GPUs are rented
        if not job_result.has_lium_filler:
            job_result.record_incentive_log(MinerLogLine.no_payout_because_spot_without_lium_filler(job_result))
            return job_result
        if job_result.filler_revenue_per_gpu_hour is None:
            job_result.record_incentive_log(
                MinerLogLine.no_payout_because_spot_no_filler_revenue_for_gpu_config(job_result)
            )
            return job_result
        job_result.spot_pay_candidate = True
        return job_result

    def _price_spot_node(self, result: JobResult) -> None:
        """Spot rate per GPU = min(FILLER_REVENUE_PAY_FACTOR x filler average,
        SPOT_IDLE_SECURE_RATE_SHARE x the secure rate for this node).

        The secure rate is what an idle secure node with this node's GPUs, split setting, sysbox
        runtime and driver is listed at, before secure bucket-cap dilution. It is 0 where a secure
        node of this configuration earns no idle pay, so the min() pays 0 there. Spot GPUs are
        then capped per (GPU model, bucket) at the secure caps, in a pool of their own
        (_dilute_spot_pay_over_cap, DAH-5944).
        """
        base_model: str = self.get_base_model_for_gpu(result.gpu_model)
        cap_spec: dict[int, int] = self.config.max_unrented_gpus.get(base_model, {})
        # shortcut: no DAH-2528 split-tier reassignment for spot, extend it if spot split nodes crowd a bucket.
        bucket: int = self._resolve_bucket(result, cap_spec)
        result.count_bucket = bucket
        # own fields, not max_cap & co: those mark a Secure tier member for every reader (portal tier breakdown)
        result.spot_cap = cap_spec.get(bucket, 0)
        result.sysbox_multiplier = 1.0 if result.sysbox_runtime else 0.0
        result.driver_multiplier = get_min_driver_multiplier(
            result.nvidia_driver_version, is_split_remainder=result.is_split_remainder, policy=self.policy.driver
        )
        if base_model not in self.config.rental_incentive_gpu_types:
            result.hourly_rate = 0.0
            result.record_incentive_log(MinerLogLine.no_payout_because_gpu_model_not_in_unrented_program(result))
        elif cap_spec.get(bucket, 0) <= 0:
            result.hourly_rate = 0.0
            result.record_incentive_log(
                MinerLogLine.no_payout_because_no_unrented_capacity_for_gpu_count(result, bucket)
            )
        else:
            result.hourly_rate = self._listed_hourly_rate(result)
        self._record_zero_driver_and_sysbox_reasons(result, result.driver_multiplier, result.sysbox_multiplier)
        result.effective_rate = min(
            FILLER_REVENUE_PAY_FACTOR * result.filler_revenue_per_gpu_hour,
            self._spot_secure_rate(result),
        )
        # only paid GPUs take cap slots: a zero driver/sysbox multiplier or filler average pays 0 and dilutes nobody
        if result.effective_rate > 0 and result.spot_cap > 0:
            key: tuple[str, int] = (base_model, bucket)
            self.spot_count_by_bucket[key] = self.spot_count_by_bucket.get(key, 0) + result.gpu_count
            self._spot_cap_members.append((base_model, result))
        self._spot_pay_candidates.append((base_model, result))

    def _dilute_spot_pay_over_cap(self) -> None:
        """DAH-5944 (Fish): idle spot GPUs of a GPU model and bucket are capped at the secure cap, in a
        pool of their own (spot never counts against secure caps, nor secure against spot). Above the
        cap every spot rate there is scaled by min(count, cap) / count, before the DAH-5128 pool."""
        for base_model, result in self._spot_cap_members:
            count: int = self.spot_count_by_bucket[(base_model, result.count_bucket)]
            result.spot_gpus_in_bucket = count
            result.spot_cap_multiplier = min(count, result.spot_cap) / count
            result.effective_rate *= result.spot_cap_multiplier

    def _spot_pay_within_filler_earnings(self) -> float:
        """DAH-5128 (Fish): a GPU model's idle spot nodes share FILLER_REVENUE_PAY_FACTOR x what the model's
        fillers earn per hour; they are not each paid an expected rate. When their spot rates add up to more,
        every one is scaled by the same multiplier, so a new spot node dilutes the others and the total stays put.
        Returns the USD/hour they are paid in all."""
        rate_sum_by_model: dict[str, float] = {}
        pool_by_model: dict[str, float] = {}
        for base_model, result in self._spot_pay_candidates:
            rate_sum_by_model[base_model] = rate_sum_by_model.get(base_model, 0.0) + result.gpu_count * result.effective_rate
            pool_by_model[base_model] = result.filler_revenue_usd_per_hour or 0.0
        for base_model, rate_sum in rate_sum_by_model.items():
            logger.info(
                _m(
                    "Spot pay shares the GPU model's filler earnings",
                    extra={
                        "base_model": base_model,
                        "filler_revenue_usd_per_hour": pool_by_model[base_model],
                        "spot_rate_sum_usd_per_hour": rate_sum,
                        "spot_pool_multiplier": min(1.0, FILLER_REVENUE_PAY_FACTOR * pool_by_model[base_model] / rate_sum)
                        if rate_sum > 0
                        else 1.0,
                        "spot_gpu_count": sum(r.gpu_count for m, r in self._spot_pay_candidates if m == base_model),
                    },
                )
            )
        total: float = 0.0
        for base_model, result in self._spot_pay_candidates:
            rate_sum: float = rate_sum_by_model[base_model]
            multiplier: float = (
                min(1.0, FILLER_REVENUE_PAY_FACTOR * pool_by_model[base_model] / rate_sum) if rate_sum > 0 else 1.0
            )
            result.spot_pool_multiplier = multiplier
            result.effective_rate *= multiplier
            total += result.gpu_count * result.effective_rate
        return total

    @staticmethod
    def _spot_secure_rate(result: JobResult) -> float:
        """The ceiling of a spot node's rate: SPOT_IDLE_SECURE_RATE_SHARE of what an idle secure node like it is paid."""
        return SPOT_IDLE_SECURE_RATE_SHARE * result.hourly_rate * result.sysbox_multiplier * result.driver_multiplier

    def _flex_spot_half_rate(self, result: JobResult) -> float:
        """The spot half of an idle FLEX rate per GPU: FLEX_MIDPOINT_WEIGHT x the spot rate of _price_spot_node
        before the spot cap and pool, which a FLEX node is in neither of. 0 where a spot node is paid 0."""
        if not result.has_lium_filler or result.filler_revenue_per_gpu_hour_at_spot_sample is None:
            return 0.0
        return FLEX_MIDPOINT_WEIGHT * min(
            FILLER_REVENUE_PAY_FACTOR * result.filler_revenue_per_gpu_hour_at_spot_sample,
            self._spot_secure_rate(result),
        )

    @staticmethod
    def _bucket_rate(result: JobResult) -> float:
        """The rate per GPU a secure bucket budgets and pays before its cap: the listed rate, or the secure half
        of it for a FLEX node, which the cap still counts with all its GPUs."""
        return result.hourly_rate * (FLEX_MIDPOINT_WEIGHT if result.is_flex else 1.0)

    def _floored_rate(self, result: JobResult, diluted_rate: float) -> float:
        """Secure floor: a rate diluted by the bucket cap is raised to SECURE_FILLER_REVENUE_FLOOR_FACTOR x
        the filler average,
        even where that is above the node's own listed rate. A bucket with no capacity (max_cap 0)
        and a node with no listed rate stay at 0: they are not in `_secure_floor_candidates`, so
        the unbucketed cost carries no top-up for them."""
        if (
            result.filler_revenue_per_gpu_hour is None
            or not result.max_cap
            or not result.hourly_rate
        ):
            return diluted_rate
        # diluted_rate of a FLEX node is its secure half, so the floor is weighed the same
        floor_weight: float = FLEX_MIDPOINT_WEIGHT if result.is_flex else 1.0
        return max(diluted_rate, floor_weight * SECURE_FILLER_REVENUE_FLOOR_FACTOR * result.filler_revenue_per_gpu_hour)

    def _secure_floor_top_up(self) -> float:
        """USD/hour the secure floor adds on top of the bucket sums, paid from the unbucketed share."""
        top_up: float = 0.0
        for base_model, result in self._secure_floor_candidates:
            cap_multiplier: float = self.cap_multiplier_by_bucket.get((base_model, result.count_bucket), 0.0)
            diluted: float = self._bucket_rate(result) * cap_multiplier
            top_up += (
                result.gpu_count
                * (self._floored_rate(result, diluted) - diluted)
                * result.sysbox_multiplier
                * result.driver_multiplier
            )
        return top_up

    def _listed_hourly_rate(self, result: JobResult) -> float:
        # Priced one card at a time, matching the tier it was bucketed into.
        rated_gpu_count: int = (
            result.gpu_splitting_min_count if result.is_split_remainder else result.gpu_count
        )
        hourly_rate: float = get_hourly_rate(
            result.gpu_model, rated_gpu_count,
            self.config.gpu_count_custom_prices, self.config.rental_prices_per_hour,
        )
        # GPU splitting: always pick the best of the bundle rate vs min-count rate
        if result.supports_gpu_splitting and result.gpu_splitting_min_count:
            rate_for_min = get_hourly_rate(
                result.gpu_model, result.gpu_splitting_min_count,
                self.config.gpu_count_custom_prices, self.config.rental_prices_per_hour,
            )
            hourly_rate = max(hourly_rate, rate_for_min)
        return hourly_rate

    @staticmethod
    def _should_run_idle_pool_gate(idle_pool_candidate: bool, eligible: bool, enforced: bool) -> bool:
        """An idle-pool gate runs while the node is still eligible, and on an already blocked
        candidate only when the gate is enforced, so its reason is recorded as well."""
        return eligible or (idle_pool_candidate and enforced)

    def _limit_split_remainder(
        self, job_result: JobResult, idle_pool_candidate: bool, eligible_for_rental_share: bool
    ) -> bool:
        # DAH-3698: a split remainder earns idle pay only for the minimum-size splits that have a
        # free port; the rest is capacity nobody can rent. First in the chain so it never reaches
        # the shadow numbers.
        port_limited_remainder: PortLimitedRemainder | None = (
            self._port_limited_remainder(job_result)
            if idle_pool_candidate
            else None
        )
        if port_limited_remainder is not None:
            if eligible_for_rental_share:
                self._log_port_limited_remainder(job_result, port_limited_remainder)
            if port_limited_remainder.paid_split_count == 0:
                eligible_for_rental_share = False
            else:
                # the pools below count only the paid GPUs; the merge adds the rest back
                job_result.gpu_count -= port_limited_remainder.unpaid_gpu_count
                job_result.port_unpaid_gpu_count += port_limited_remainder.unpaid_gpu_count
            job_result.record_incentive_log(
                MinerLogLine.no_payout_because_port_limited_remainder(job_result, port_limited_remainder)
            )

        # DAH-4961: likewise only the free GPUs SplitDiskCheck lists (none under the host disk floor) earn
        # idle pay. Read after the port rule so a GPU either rule leaves unpaid is counted once.
        disk_limited_remainder: DiskLimitedRemainder | None = (
            self._disk_limited_remainder(job_result) if idle_pool_candidate else None
        )
        if disk_limited_remainder is not None:
            if eligible_for_rental_share:
                self._log_disk_limited_remainder(job_result, disk_limited_remainder)
            if disk_limited_remainder.paid_split_count == 0:
                eligible_for_rental_share = False
            else:
                # port_unpaid_gpu_count holds every free GPU left out of the pools; the merge adds it back
                newly_unpaid: int = max(0, disk_limited_remainder.unpaid_gpu_count - job_result.port_unpaid_gpu_count)
                job_result.gpu_count -= newly_unpaid
                job_result.port_unpaid_gpu_count += newly_unpaid
            job_result.record_incentive_log(
                MinerLogLine.no_payout_because_disk_limited_remainder(
                    job_result, disk_limited_remainder, self.policy.min_free_disk_gb
                )
            )
        return eligible_for_rental_share

    def calculate_executor_score(
        self,
        job_result: JobResult,
    ) -> JobResult:
        """Calculate score for a single executor/job result.

        Phase 1: Unrented eligible GPUs are excluded from mining emission
        by returning score = 0. All other GPUs use normal scoring logic.

        Eligibility is determined by whether the GPU type has any positive
        bucket cap in max_unrented_gpus.

        Args:
            total_gpu_model_count_map: Mapping of GPU models to total counts
            job_result: Job execution result to score

        Returns:
            Calculated score (0 for unrented eligible GPUs, normal score otherwise)
        """
        # Hard exclusions: reasons a validated executor earns 0 from BOTH pools. Every one is
        # recorded, and the idle-pool gates below still run on an excluded node, so the miner
        # learns every fix in one cycle instead of one per cycle. One evaluator per rule, so the
        # internal log, the customer-facing incentive log, and the scoring decision all read from
        # the same source and cannot drift (DAH-2327).
        excluded_for_outdated_image: bool = self._record_outdated_image_reason(job_result)
        exclusions: list[MinerLogLine] = self._reasons_excluded_from_both_pools(job_result)
        for exclusion in exclusions:
            logger.info(exclusion.to_internal_log())
            job_result.record_incentive_log(exclusion)
        excluded_from_both_pools: bool = excluded_for_outdated_image or bool(exclusions)
        if self._on_spot_pay_path(job_result):
            # a Spot split remainder is paid only for the free splits a renter could take, as a secure one
            payable: bool = self._limit_split_remainder(
                job_result, job_result.score > 0 or job_result.job_score > 0, not excluded_from_both_pools
            )
            return self._qualify_spot_node(job_result, not payable)
        if excluded_from_both_pools and job_result.gpu_model not in self.policy.base_gpu_map:
            # get_base_model_for_gpu raises on a model it does not know, and nothing above this
            # guards it: an excluded node keeps its reasons and scores 0 instead of stopping the cycle
            job_result.eligible_for_rental_share = False
            job_result.mining_score = 0
            return job_result

        # Check if GPU is unrented and eligible (has positive cap in max_unrented_gpus)
        base_model = self.get_base_model_for_gpu(job_result.gpu_model)
        idle_pool_candidate: bool = (
            not job_result.is_rented
            and (base_model in self.config.rental_incentive_gpu_types)
            and (job_result.score > 0 or job_result.job_score > 0)
        )
        eligible_for_rental_share: bool = idle_pool_candidate and not excluded_from_both_pools

        # Each gate below logs its structured line, and its "cannot measure" line, only while the
        # node is still eligible, so the shadow numbers read as before: against the flags that were
        # on that cycle. An enforced gate also runs on a node something else already blocks, to
        # record its reason too.

        eligible_for_rental_share = self._limit_split_remainder(
            job_result, idle_pool_candidate, eligible_for_rental_share
        )

        # DAH-2250 soft price limit: an otherwise-eligible unrented executor priced
        # above the market p90 ceiling forfeits the unrented incentive (node stays active).
        if self._should_run_idle_pool_gate(
            idle_pool_candidate, eligible_for_rental_share, enforced=True
        ) and self._is_over_soft_price_limit(job_result):
            if eligible_for_rental_share:
                self._log_soft_price_limit(job_result)
            eligible_for_rental_share = False
            p90: float | None = self.policy.machine_prices_p90.get(job_result.gpu_model)
            reason: MinerLogLine = MinerLogLine.no_payout_because_price_above_market_soft_limit(
                job_result, p90, self.policy.soft_limit_price_rate
            )
            job_result.record_incentive_log(reason)

        # DAH-2520 disk/VRAM gate: an idle machine without the required disk margin over its
        # GPU VRAM is not realistically rentable, so it forfeits the unrented incentive (node
        # stays active).
        insufficient_disk = (
            self._insufficient_disk(job_result, log_if_cannot_measure=eligible_for_rental_share)
            if self._should_run_idle_pool_gate(idle_pool_candidate, eligible_for_rental_share, enforced=True)
            else None
        )
        if insufficient_disk is not None:
            if eligible_for_rental_share:
                self._log_insufficient_disk(job_result, insufficient_disk)
            eligible_for_rental_share = False
            reason: MinerLogLine = MinerLogLine.no_payout_because_insufficient_disk_for_vram(
                job_result, insufficient_disk
            )
            job_result.record_incentive_log(reason)

        # DAH-2621 RAM/VRAM gate: an idle machine with too little RAM for its GPU VRAM forfeits the unrented
        # incentive (node stays active and rentable).
        insufficient_ram = (
            self._insufficient_ram(job_result, log_if_cannot_measure=eligible_for_rental_share)
            if self._should_run_idle_pool_gate(idle_pool_candidate, eligible_for_rental_share, enforced=True)
            else None
        )
        if insufficient_ram is not None:
            if eligible_for_rental_share:
                self._log_insufficient_ram(job_result, insufficient_ram)
            eligible_for_rental_share = False
            reason: MinerLogLine = MinerLogLine.no_payout_because_insufficient_ram_for_vram(
                job_result, insufficient_ram
            )
            job_result.record_incentive_log(reason)

        # DAH-2546 full 8x capability gate
        missing_capability = (
            self._missing_full_8x_capability(job_result, base_model)
            if self._should_run_idle_pool_gate(idle_pool_candidate, eligible_for_rental_share, enforced=True)
            else None
        )
        if missing_capability is not None:
            if eligible_for_rental_share:
                self._log_full_8x_capability_limit(job_result, missing_capability)
            eligible_for_rental_share = False
            reason: MinerLogLine = MinerLogLine.no_payout_because_full_8x_without_ncu_or_split(
                job_result, missing_capability
            )
            job_result.record_incentive_log(reason)

        # DAH-2715 power cap gate: an idle machine whose container cannot apply a GPU power
        # cap is not fully usable for Lium's own jobs, so it forfeits the unrented incentive
        # (node stays active). Last in the chain, so a node already excluded by a gate above
        # is not logged here, only its reason is recorded.
        power_cap_incapable: PowerCapIncapable | None = (
            self._power_cap_incapable(job_result, log_if_cannot_measure=eligible_for_rental_share)
            if self._should_run_idle_pool_gate(idle_pool_candidate, eligible_for_rental_share, enforced=True)
            else None
        )
        if power_cap_incapable is not None:
            if eligible_for_rental_share:
                self._log_power_cap_limit(job_result, power_cap_incapable)
            eligible_for_rental_share = False
            reason: MinerLogLine = MinerLogLine.no_payout_because_cannot_apply_gpu_power_cap(
                job_result, power_cap_incapable
            )
            job_result.record_incentive_log(reason)

        # an eligible node has these two factors checked after pricing (_explain_zero_effective_rate)
        if idle_pool_candidate and not eligible_for_rental_share:
            self._record_zero_driver_and_sysbox_reasons(
                job_result,
                get_min_driver_multiplier(
                    job_result.nvidia_driver_version,
                    is_split_remainder=job_result.is_split_remainder,
                    policy=self.policy.driver,
                ),
                1.0 if job_result.sysbox_runtime else 0.0,
            )

        job_result.eligible_for_rental_share = eligible_for_rental_share
        if job_result.eligible_for_rental_share:
            # NOT a penalty: an unrented executor of an eligible GPU model is intentionally
            # taken out of the mining pool and paid from the unrented rental-share pool
            # instead (its incentive is computed later in _post_process_job_result). A
            # mining_score of 0 here is expected and does not mean the executor earns 0.
            logger.info(
                _m(
                    "Unrented eligible GPU routed to the rental-share pool "
                    "(earns there; not scored in the mining pool, so mining_score=0 is expected)",
                    extra={
                        "executor_id": str(job_result.executor_info.uuid),
                        "gpu_model": job_result.gpu_model,
                        "gpu_count": job_result.gpu_count,
                        "reason": "unrented_and_eligible",
                        "mining_score": 0,
                        "earns_in_pool": "rental_share",
                        "score": 0,
                        "pool": "rental_only",
                    },
                )
            )
            job_result.mining_score = 0
            return job_result  # earns via rental-share pool, not mining

        if not job_result.is_rented:
            job_result.mining_score = 0
            # A validated idle executor whose GPU model is not in the unrented incentive
            # program earns nothing while unrented (only rented usage earns). Tell the miner.
            if base_model not in self.config.rental_incentive_gpu_types and (
                job_result.score > 0 or job_result.job_score > 0
            ):
                reason: MinerLogLine = MinerLogLine.no_payout_because_gpu_model_not_in_unrented_program(job_result)
                job_result.record_incentive_log(reason)
            return job_result

        if excluded_from_both_pools:
            job_result.mining_score = 0
            return job_result

        # For rented or non-eligible GPUs, use parent's default scoring logic
        return super().calculate_executor_score(job_result)

    def _rental_tier_factor(self, job_result: JobResult) -> float:
        # A rented FLEX or spot node is scored as a rented secure node, then paid a fixed share of it.
        if job_result.is_flex:
            return FLEX_RENTAL_INCENTIVE_FACTOR
        return SPOT_RENTAL_INCENTIVE_FACTOR if earns_spot_rental_incentive(job_result, enabled=self.policy.enable_spot_rental_incentive) else 1.0

    def estimate_executor(
        self,
        params: ExecutorEstimateParams,
    ) -> RentalPriceEstimate:
        """Estimate USD/epoch reward for a hypothetical executor from this instance's snapshot.

        This uses the same internal 3-stage pipeline as real scoring:
        `_pre_process_job_result` -> `_on_finish_pre_process` -> `_post_process_job_result`.
        """
        # Snapshot is required so we can:
        # 1) seed rental-phase state (unrented counts, weighted rate sums, etc.)
        # 2) get per-model GPU totals for DefaultIncentive's normalization.
        if self._seed_snapshot is None:
            raise ValueError("estimate_executor requires RentalPriceIncentive initialized with snapshot=")

        gpu_model = params.gpu_model
        gpu_count = params.gpu_count
        is_rented = params.is_rented

        base_model = self.policy.base_gpu_map.get(gpu_model)
        cap_spec = self.config.max_unrented_gpus.get(base_model, {}) if base_model else {}
        eligible_for_unrented_estimate = (
            base_model is not None and any(v > 0 for v in cap_spec.values())
        )
        if base_model is None or (not is_rented and not eligible_for_unrented_estimate):
            return RentalPriceEstimate(
                gpu_model=gpu_model,
                base_model=base_model or gpu_model,
                gpu_count=gpu_count,
                is_rented=is_rented,
                usd_per_epoch=0.0,
                eligible_for_rental_share=False,
            )

        # No filler_revenue_per_gpu_hour: the estimate pays the bucket rate and never a floor top-up,
        # while the seeded unbucketed cost still carries the live cycle's spot pay and top-ups.
        fake_result = JobResult(
            executor_info=params.executor_info,
            score=1.0,
            job_score=1.0,
            job_batch_id="estimate",
            log_status="",
            log_text="",
            gpu_model=gpu_model,
            gpu_count=gpu_count,
            is_rented=is_rented,
            supports_gpu_splitting=params.gpu_splitting,
            gpu_splitting_min_count=params.gpu_splitting_min_count,
            collateral_deposited=params.collateral_deposited,
            sysbox_runtime=params.sysbox_runtime,
            # Price estimates assume a compliant driver (no requirement penalty).
            nvidia_driver_version=compliant_driver_version(self.policy.driver),
        )

        self.score_added_result("estimate", fake_result)

        return RentalPriceEstimate(
            gpu_model=gpu_model,
            base_model=base_model,
            gpu_count=fake_result.gpu_count,
            is_rented=fake_result.is_rented,
            usd_per_epoch=(fake_result.incentive or 0.0) * self.epoch_subnet_emission * (self.miner_pool_ratio or 0.0),
            count_bucket=fake_result.count_bucket,
            mining_score=fake_result.mining_score,
            sysbox_multiplier=fake_result.sysbox_multiplier,
            provider_discord_connected=fake_result.provider_discord_connected,
            uptime_multiplier=fake_result.uptime_multiplier,
            gpu_portion=fake_result.gpu_portion,
            total_gpu_count=fake_result.total_gpu_count,
            incentive=fake_result.incentive,
            effective_rate=fake_result.effective_rate,
            hourly_rate=fake_result.hourly_rate,
            max_cap=fake_result.max_cap,
            total_unrented_by_gpu_type=fake_result.total_unrented_by_gpu_type,
            cap_dilution_applied=fake_result.cap_dilution_applied,
            eligible_for_rental_share=fake_result.eligible_for_rental_share or False,
            unrented_cap_multiplier=fake_result.unrented_cap_multiplier,
            rental_share=fake_result.rental_share,
            burn_share=fake_result.burn_share,
            total_rental_cost=fake_result.total_rental_cost,
        )

    def score_added_result(self, hotkey: str, result: JobResult) -> JobResult:
        """Score `result` in place as one more result of this instance's snapshot cycle, through the same 3 stages as
        real scoring, with per-model totals that include it (DefaultIncentive normalizes per `JobResult.gpu_model`)."""
        if self._seed_snapshot is None:
            raise ValueError("score_added_result requires RentalPriceIncentive initialized with snapshot=")
        total_map_with_added = dict(self._seed_snapshot.mining.total_gpu_model_count_map or {})
        total_map_with_added[result.gpu_model] = total_map_with_added.get(result.gpu_model, 0) + result.gpu_count
        self.total_gpu_model_count_map = total_map_with_added
        # a partly rented split node is scored as its rented and free portions, as calculate_mining_scores does
        self.job_results = {hotkey: [result]}
        split_portions = self._expand_partially_rented_split_results()
        portions = list(self.job_results[hotkey])
        for portion in portions:
            self._pre_process_job_result(hotkey, portion)
        self._calculate_rental_cost()
        self._on_finish_pre_process()
        for portion in portions:
            self._post_process_job_result(hotkey, portion)
        self._merge_partially_rented_split_results(split_portions)
        return result

    def _calculate_rental_share(self, total_rental_cost: float) -> float:
        """Calculate rental emission share (X).

        Formula:
        epoch_subnet_emission = TEMPO * tao_price * alpha_rate
        rental_share = (total_rental_cost * (TEMPO * SECONDS_PER_BLOCK) / 3600
                       / miner_pool_ratio / epoch_subnet_emission)
        miner_pool_ratio = alpha per block the chain pays miners, read from the metagraph

        Args:
            total_rental_cost: Total rental cost in USD per hour

        Returns:
            Rental emission share (0 to 0.87)
        """
        # If seeded from a snapshot, epoch_subnet_emission is already correct — skip price fetch.
        if self._seed_snapshot is not None:
            epoch_subnet_emission = self.epoch_subnet_emission
        else:
            tao_price = self.rates.tao_price
            alpha_rate = self.rates.alpha_rate
            miner_pool_ratio = self.rates.miner_pool_ratio

            if tao_price is None or alpha_rate is None or miner_pool_ratio is None:
                # the validator loop keeps the previous weights for this cycle (price_missing)
                self.price_missing = True
                logger.warning(
                    _m(
                        "Failed to fetch TAO price, alpha rate or miner pool - this cycle changes no weights",
                        extra={
                            "tao_price": tao_price,
                            "alpha_rate": alpha_rate,
                            "miner_pool_ratio": miner_pool_ratio,
                            "total_rental_cost": total_rental_cost,
                            "rental_share": 0.0,
                            "reason": "missing_price_data",
                            "hint": "Check price provider connection",
                        },
                    )
                )
                return 0.0

            self.validator_tao_price_usd = tao_price
            self.validator_alpha_rate_tao_per_block = alpha_rate
            self.miner_pool_ratio = miner_pool_ratio

            # Calculate epoch subnet emission and store for estimation use
            epoch_subnet_emission = TEMPO * tao_price * alpha_rate
            self.epoch_subnet_emission = epoch_subnet_emission

        # Calculate rental cost per epoch
        rental_cost_per_epoch = total_rental_cost * (TEMPO * SECONDS_PER_BLOCK) / 3600

        # Calculate rental share (before capping)
        rental_share_raw = (
            rental_cost_per_epoch / self.miner_pool_ratio / epoch_subnet_emission
            if epoch_subnet_emission > 0 and self.miner_pool_ratio
            else 0.0
        )

        logger.info(
            _m(
                "Phase 2: Calculated rental share formula breakdown",
                extra={
                    "total_rental_cost_per_hour": total_rental_cost,
                    "tempo": TEMPO,
                    "seconds_per_block": SECONDS_PER_BLOCK,
                    "fixed_ratio": self.miner_pool_ratio,
                    "epoch_subnet_emission": epoch_subnet_emission,
                    "rental_cost_per_epoch": rental_cost_per_epoch,
                    "rental_share_raw": rental_share_raw,
                    "formula": f"({total_rental_cost} * ({TEMPO} * {SECONDS_PER_BLOCK}) / 3600) / {self.miner_pool_ratio} / {epoch_subnet_emission}",
                },
            )
        )

        return rental_share_raw

    def get_snapshot(self) -> RentalPriceSnapshot:
        """Return a snapshot of the current epoch incentive state."""
        total_gpu_model_count_map: dict[str, int] = {}
        for results in self.job_results.values():
            for result in results:
                if not result.is_successful or not result.gpu_model:
                    continue
                # Keep snapshot totals aligned with live scoring denominators:
                # executors excluded from incentive pools should not inflate estimates.
                if result.is_spot and not earns_spot_rental_incentive(result, enabled=self.policy.enable_spot_rental_incentive):
                    continue
                if is_missing_discord_after_cutoff(result):
                    continue
                total_gpu_model_count_map[result.gpu_model] = (
                    total_gpu_model_count_map.get(result.gpu_model, 0) + result.gpu_count
                )

        total_gpu_count = sum(total_gpu_model_count_map.values())

        by_bucket: dict[str, GpuBucketRentalState] = {}
        for (base_model, bucket), unrented_count in self.unrented_count_by_bucket.items():
            max_cap = self.config.max_unrented_gpus.get(base_model, {}).get(bucket, 0)
            cap_multiplier = self.cap_multiplier_by_bucket.get((base_model, bucket), 0.0)
            weighted_rate_sum = self._weighted_rate_sum_by_bucket.get((base_model, bucket), 0.0)
            by_bucket[self._bucket_key_str(base_model, bucket)] = GpuBucketRentalState(
                unrented_count=unrented_count,
                max_cap=max_cap,
                cap_multiplier=cap_multiplier,
                weighted_rate_sum=weighted_rate_sum,
            )

        return RentalPriceSnapshot(
            epoch_subnet_emission=self.epoch_subnet_emission,
            miner_pool_ratio=self.miner_pool_ratio,
            rental_share=self.rental_share,
            burn_share=self.burn_share,
            mining=RentalMiningState(
                total_gpu_count=total_gpu_count,
                total_mining_score=self.total_mining_score,
                total_gpu_model_count_map=total_gpu_model_count_map,
            ),
            rental=RentalShareState(
                total_rental_cost=self.total_rental_cost,
                by_bucket=by_bucket,
                unbucketed_rental_cost=self._unbucketed_rental_cost,
            ),
        )


# ── Module-level standalone estimation functions ──────────────────────────────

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
