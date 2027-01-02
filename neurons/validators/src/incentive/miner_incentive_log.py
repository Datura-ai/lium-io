"""Everything a miner sees in their "Incentive Scores Calculation Logs" — one catalog.

WHERE A NODE EARNS (two "pools" of subnet emission; the rest is burned):
  - Mining pool   — for RENTED executors. Paid by a mining score (GPU model/count
                    times sysbox / driver / uptime multipliers).
  - Unrented pool — for IDLE executors of an eligible GPU model. Paid as if the GPU
                    were rented, based on its rental market value (rental-share).

HOW A NODE PICKS A POOL:
  rented?                                              -> mining pool (earns unless its
                                                          mining score is zeroed, e.g. Sysbox
                                                          not confirmed; reason below)
  idle AND model in program AND price ok AND disk >= 1.5x VRAM
       AND RAM >= half of VRAM (when that gate is enforced)
       AND (not full-8x OR NCU/split/attested-CVM offered) AND power cap appliable
                               AND capacity?            -> unrented pool (earns)
  otherwise                                            -> 0 incentive (reason below)

WHAT THIS CATALOG HOLDS — every `MinerLogLine` the miner-facing log block
(JobResult.incentive_logs, delivered via MACHINE_SPEC_CHANNEL) can contain:

1. ZERO-INCENTIVE REASONS — each records the fact "this executor gets NO payout
   because <reason>" (`MinerLogLine.no_payout_because_*` constructors):
   Group A — earns nothing in EITHER pool (built by `_reasons_excluded_from_both_pools`):
     spot tier, provider e-mail not confirmed, Discord not connected, paused for new
     rentals, running own default job, hotkey excluded from scoring by the validator's
     SCORING_EXCLUDED_HOTKEYS setting
   Group B — idle but does not qualify for the unrented pool:
     GPU model not in the unrented program (earns only when rented),
     price above the market soft limit (lower the price to earn),
     total disk below 1.5x total GPU VRAM (add disk to earn),
     system RAM below half of total GPU VRAM, when enforced (add RAM to earn),
     8x H200/B200/B300 with no NCU profiling, GPU splitting or passed TDX
       attestation (offer any of the three to earn),
     container that cannot apply a GPU power cap (give it CAP_SYS_ADMIN to earn),
     free remainder of a partially rented split node with fewer free ports than the
       marketplace floor (nobody can rent it; the rented GPUs keep earning),
     no unrented capacity for that GPU-count tier this cycle,
     NVIDIA driver below the minimum, sysbox runtime not enabled
   Spot-node pay — an idle spot node earns only while it runs
     Lium fillers and its GPU configuration has an average filler revenue:
     spot node without a Lium filler, no filler revenue average for the GPU configuration,
     no room left in the incentive pool because the rental share is at the burn cap
   Rented — in the mining pool but scored 0: Sysbox could not be confirmed on a rented
     node this cycle (the Sysbox portion zeroes its mining score); or a non-fatal check
     zeroed it while the rental runs on, such as a slow network or disk (the run's score warning)
   Group C — a check failed this cycle: the failing check's reason code
     (`validation_failed`, context.reason_code), so a zero from a failed check is never
     reported without a reason. A run that passed every check and still scored 0 (the
     score gate: CPU truth, an outdated image) is not a failed check and gets no Group C reason
   Every reason that applies is recorded, in the order above: a node blocked by Discord
   still learns that its 8x gate blocks it too. The first entry is the one the
   old first-match evaluation reported.

2. CALCULATION REPORTS — the per-cycle score/incentive lines every scored node gets:
     mining_score_calculated, mining_incentive_calculated,
     rental_incentive_calculated, spot_pay_incentive_calculated,
     secure_filler_revenue_floor_applied (the secure floor paid a top-up on the listed or
       diluted rate), secure_filler_revenue_floor_not_paid (no room at the burn cap),
     mining_score_missing (internal-error case),
     unrented_bucket_reassigned (DAH-2528: node rated against its split tier
     because its own GPU-count tier was over capacity)

The scoring code (rental_price.py / default.py) detects each condition where its
data naturally lives (some per-executor upfront, some only after cohort aggregation),
builds the matching line and records it via `result.record_incentive_log(line)` —
which appends the text to incentive_logs AND, for zero-incentive lines, ships the
structured reason to the backend (DAH-2340). Never append to incentive_logs directly.
Open THIS file to see everything a miner can be told and exactly how each message reads.
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from core.log_message import _m, _StructuredMessage, get_extra_info
from services.executor_image_policy import image_remediation
from services.const import MIN_IDLE_PAY_KERNEL, MIN_PORT_COUNT

if TYPE_CHECKING:
    from incentive.rental_limits import (
        DiskLimitedRemainder,
        InsufficientDisk,
        InsufficientRam,
        MissingFull8xCapability,
        PortLimitedRemainder,
        PowerCapIncapable,
    )
    from services.task.models import JobResult


class ZeroIncentiveReason(StrEnum):
    """Machine-readable codes for every reason a validated executor earns 0.

    APPEND-ONLY contract: Loki dashboards and the backend (DAH-2340 structured
    payload) key off these exact strings — renaming a value is a breaking change.
    """

    # Group A: excluded from BOTH pools
    BANNED_NETWORK_ABUSE = "banned_network_abuse"
    SPOT_TIER = "spot_tier"
    PROVIDER_DISCORD_NOT_CONNECTED = "provider_discord_not_connected"
    NEW_RENTALS_PAUSED = "new_rentals_paused"
    PROVIDER_MAINTENANCE = "provider_maintenance"
    MINER_DEFAULT_JOB = "miner_default_job"
    HOTKEY_EXCLUDED_FROM_SCORING = "hotkey_excluded_from_scoring"
    # Group B: idle but not qualified for the unrented pool
    GPU_MODEL_NOT_ELIGIBLE_FOR_UNRENTED_INCENTIVE = "gpu_model_not_eligible_for_unrented_incentive"
    PRICE_ABOVE_MARKET_P90_SOFT_LIMIT = "price_above_market_p90_soft_limit"
    NO_UNRENTED_CAPACITY_FOR_GPU_COUNT = "no_unrented_capacity_for_gpu_count"
    NVIDIA_DRIVER_BELOW_MINIMUM = "nvidia_driver_below_minimum"
    INSUFFICIENT_DISK_FOR_VRAM = "insufficient_disk_for_vram"
    INSUFFICIENT_RAM_FOR_VRAM = "insufficient_ram_for_vram"
    SYSBOX_NOT_ENABLED = "sysbox_not_enabled"
    FULL_8X_WITHOUT_NCU_OR_SPLIT = "flagship_without_ncu_or_split"  # wire code, append-only: consumers key on it (DAH-5197 keeps the value)
    CANNOT_APPLY_GPU_POWER_CAP = "cannot_apply_gpu_power_cap"
    OUTDATED_EXECUTOR_IMAGE = "outdated_executor_image"
    PORT_LIMITED_REMAINDER = "port_limited_remainder"
    # Spot-node pay: an idle spot node that is not paid
    SPOT_WITHOUT_LIUM_FILLER = "spot_without_lium_filler"
    SPOT_NO_FILLER_REVENUE_FOR_GPU_CONFIG = "spot_no_filler_revenue_for_gpu_config"
    SPOT_NO_HEADROOM_AT_BURN_CAP = "spot_no_headroom_at_burn_cap"
    # Group C: the validation run itself did not pass; context.reason_code names the check
    VALIDATION_FAILED = "validation_failed"
    # Group A (appended): the backend keeps the node unlisted until the provider confirms an e-mail
    PROVIDER_EMAIL_NOT_CONFIRMED = "provider_email_not_confirmed"
    # Rented: in the mining pool, but the Sysbox portion zeroed the mining score
    RENTED_SYSBOX_NOT_CONFIRMED = "rented_sysbox_not_confirmed"
    # Group B (appended): free splits of a partly rented split node without disk room for their share (DAH-4961)
    DISK_LIMITED_REMAINDER = "disk_limited_remainder"
    # Group B (appended): the free splits' pay was capped by a port check deferred for disk pressure (DAH-5851), not
    # by the node's ports; not a listing gate, the free GPUs stay listed on the last completed check's ports
    PORT_CHECK_DEFERRED_REMAINDER = "port_check_deferred_remainder"
    # Group A (appended): unrented, and the backend reports a problem on the node's filler entry (DAH-7419)
    FILLER_LOW_OUTPUT = "filler_low_output"
    # Rented (appended): a non-fatal check zeroed the score while the rental runs on; context.detail has its values
    RENTED_SCORE_ZEROED = "rented_score_zeroed"
    # Group B (appended): idle on a Linux kernel older than MIN_IDLE_PAY_KERNEL (DAH-7683)
    KERNEL_BELOW_MINIMUM = "kernel_below_minimum"


# The reason code a failed run carries when no check produced one (an exception in the pipeline).
UNCLASSIFIED_VALIDATION_FAILURE = "PIPELINE_VALIDATION_ERROR"

# port_check_deferred_cause → the reason the provider message gives for the deferral
_DEFERRED_BECAUSE = {
    "disk_pressure": "writes were still being flushed to the Docker filesystem",
    "no_test_container": "Docker started no port test container",
}


class IncentiveReason(BaseModel):
    """One structured zero-incentive reason as it travels on the wire (DAH-2340).

    Single definition for the whole validator: built here by the catalog
    (`MinerLogLine.to_incentive_reason`) and reused by `ExecutorSpecRequest`.
    The contract stays additive by growing `context` keys, never by renaming.
    """

    reason: str               # stable, APPEND-ONLY machine-readable code the backend keys off
    message_for_miner: str    # free text, may change any time
    # per-reason details shown next to the message, e.g. soft_limit_threshold,
    # gpu_model, gpu_count, executor_id, incentive
    context: dict[str, Any] = Field(default_factory=dict)


class MinerLogLine(BaseModel):
    """One line of the miner-facing incentive log.

    Built ONLY via the named constructors below (the catalog). The constructor bakes
    every field in; recording takes no arguments:

        line: MinerLogLine = MinerLogLine.no_payout_because_spot_tier(result)
        result.record_incentive_log(line)
    """

    message: str                                                   # plain-English, shown to the miner
    fields: dict[str, Any] = Field(default_factory=dict)           # structured payload next to the message
    reason: ZeroIncentiveReason | None = None                      # machine-readable zero-incentive code; None for reports
    internal_message: str | None = None                            # separate internal-log wording (both-pools exclusions only)
    internal_fields: dict[str, Any] = Field(default_factory=dict)  # full extra dict for that internal log

    def to_log_line(self) -> str:
        """Render as one string; the caller appends it to result.incentive_logs."""
        return _m(self.message, extra=self.fields).to_full_string()

    def to_incentive_reason(self) -> IncentiveReason:
        """Typed wire reason for MACHINE_SPEC_CHANNEL (DAH-2340): zero-incentive lines only, never internal_* fields."""
        # fields carries "reason" for the Loki extra; in the wire model the code already sits top-level.
        context: dict[str, Any] = {key: value for key, value in self.fields.items() if key != "reason"}
        return IncentiveReason(reason=self.reason.value, message_for_miner=self.message, context=context)

    def as_internal_log(self) -> _StructuredMessage:
        """The same line as an `_m` object, for mirroring into the internal logger."""
        return _m(self.message, extra=get_extra_info(self.fields))

    def to_internal_log(self) -> _StructuredMessage:
        """The separate internal observability log (both-pools exclusions only).

        Uses `internal_message`/`internal_fields` baked in by `_no_payout`; the caller
        just does `logger.info(exclusion.to_internal_log())`.
        """
        return _m(self.internal_message, extra=self.internal_fields)

    @staticmethod
    def _no_payout(
        result: JobResult,
        reason: ZeroIncentiveReason,
        message: str,
        extra_fields: dict[str, Any] | None = None,
        internal_message: str | None = None,
        internal_extra_fields: dict[str, Any] | None = None,
    ) -> MinerLogLine:
        """Shared shape of every zero-incentive reason: executor identity + reason + incentive 0."""
        fields: dict[str, Any] = {
            "executor_id": str(result.executor_info.uuid),
            "gpu_model": result.gpu_model,
            "gpu_count": result.gpu_count,
            "reason": reason,
            "incentive": 0.0,
            **(extra_fields or {}),
        }
        internal_fields: dict[str, Any] = {}
        if internal_message is not None:
            internal_fields = {
                "executor_id": str(result.executor_info.uuid),
                "gpu_model": result.gpu_model,
                "gpu_count": result.gpu_count,
                "reason": reason,
                "score": 0,
                "pool": "none",
                **(internal_extra_fields or {}),
            }
        return MinerLogLine(
            message=message,
            fields=fields,
            reason=reason,
            internal_message=internal_message,
            internal_fields=internal_fields,
        )

    # ── Group A: excluded from BOTH pools (mining + unrented) — earns nothing ─

    @staticmethod
    def no_payout_because_banned_network_abuse(result: JobResult) -> MinerLogLine:
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.BANNED_NETWORK_ABUSE,
            message="Provider or a GPU on this node is banned. Ineligible for scoring and rentals",
            internal_message="Executor excluded from both pools - provider or GPU banned",
        )

    @staticmethod
    def no_payout_because_spot_tier(result: JobResult) -> MinerLogLine:
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.SPOT_TIER,
            # The spot list does not say why, so name every cause.
            message=(
                "No subnet incentive: this executor is rated as spot for this cycle (the node "
                "is set to Spot, its account is demoted for penalties, Lium banned its hotkey by hand, "
                "Lium pinned the machine as "
                "spot, or an open rental on it was contracted under the spot tier), and "
                "spot-rated executors do not earn subnet incentive."
            ),
            internal_message="Executor excluded from both pools - spot tier",
        )

    @staticmethod
    def no_payout_because_discord_not_connected(result: JobResult) -> MinerLogLine:
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.PROVIDER_DISCORD_NOT_CONNECTED,
            message=(
                "No subnet incentive: provider Discord is not connected. Connect your "
                "provider Discord for this executor to start earning incentive."
            ),
            internal_message="Executor excluded from both pools - provider Discord not connected",
            internal_extra_fields={"provider_discord_connected": result.provider_discord_connected},
        )

    @staticmethod
    def no_payout_because_email_not_confirmed(result: JobResult) -> MinerLogLine:
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.PROVIDER_EMAIL_NOT_CONFIRMED,
            message=(
                "No idle pay or rented extra: the provider account has not confirmed an e-mail "
                "address. Confirm your e-mail under Profile Settings in the provider portal to "
                "remove this hold. A listed node stays listed and rented. Other listing and "
                "incentive requirements still apply."
            ),
            internal_message="Executor excluded from both pools - provider e-mail not confirmed",
        )

    @staticmethod
    def no_payout_because_paused_for_new_rentals(result: JobResult) -> MinerLogLine:
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.NEW_RENTALS_PAUSED,
            message=(
                "No subnet incentive: this executor is paused for new rentals and earns "
                "nothing while paused. Resume new rentals to start earning again."
            ),
            internal_message="Executor excluded from both pools - paused for new rentals",
        )

    @staticmethod
    def no_payout_because_filler_low_output(result: JobResult) -> MinerLogLine:
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.FILLER_LOW_OUTPUT,
            message=(
                "Pearl output far below normal: Pearl on this node mines far below what this GPU model normally "
                "does, so the node gets no idle pay. Remove anything on the host that slows the GPUs while Pearl "
                "runs (clock locks, power limits, paused processes) and check the connection to the mining pool. "
                "Idle pay comes back on its own once Pearl is back to normal."
            ),
            internal_message="Executor excluded from both pools - the backend reports a problem on a filler entry",
        )

    @staticmethod
    def no_payout_because_provider_maintenance(result: JobResult) -> MinerLogLine:
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.PROVIDER_MAINTENANCE,
            message=(
                "No subnet incentive: this executor is in a maintenance window and earns nothing "
                "until the window ends or you click I have finished."
            ),
            internal_message="Executor excluded from both pools - provider maintenance window",
        )

    @staticmethod
    def no_payout_because_running_own_default_job(result: JobResult) -> MinerLogLine:
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.MINER_DEFAULT_JOB,
            message=(
                "No subnet incentive: this executor is running your own default job instead "
                "of a Lium job, and executors on your own job do not earn subnet incentive."
            ),
            internal_message="Executor excluded from both pools - running miner's own default job",
        )

    @staticmethod
    def no_payout_because_outdated_executor_image(result: JobResult, executor_image_ref: str) -> MinerLogLine:
        report = result.executor_image_report or {}
        expected_ref = report.get("expected_ref") or executor_image_ref
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.OUTDATED_EXECUTOR_IMAGE,
            message=image_remediation(str(expected_ref), report.get("status"), report.get("observed_digest")),
            extra_fields={
                "executor_image_status": report.get("status"),
                "observed_digest": report.get("observed_digest"),
                "expected_digest": report.get("expected_digest"),
                "expected_ref": expected_ref,
            },
            internal_message="Executor excluded from both pools because a required image is outdated",
        )

    @staticmethod
    def no_payout_because_hotkey_excluded_from_scoring(result: JobResult) -> MinerLogLine:
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.HOTKEY_EXCLUDED_FROM_SCORING,
            message=(
                "No subnet incentive: this validator's configuration excludes this hotkey from "
                "scoring. The executor is still validated and rentable as usual."
            ),
            internal_message="Executor excluded from both pools - hotkey excluded from scoring",
        )

    # ── Group B: idle but not qualified for the unrented pool ─────────────────

    @staticmethod
    def no_payout_because_gpu_model_not_in_unrented_program(result: JobResult) -> MinerLogLine:
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.GPU_MODEL_NOT_ELIGIBLE_FOR_UNRENTED_INCENTIVE,
            message=(
                f"No subnet incentive while idle: GPU model {result.gpu_model} is not part of "
                "the unrented (idle-node) incentive program, so this executor earns nothing "
                "unless rented. Rent it out to earn."
            ),
        )

    @staticmethod
    def no_payout_because_price_above_market_soft_limit(
        result: JobResult, market_p90: float, rate: float
    ) -> MinerLogLine:
        price_per_gpu: float | None = result.executor_info.price_per_gpu
        soft_limit: float = round(market_p90 * rate, 4)
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.PRICE_ABOVE_MARKET_P90_SOFT_LIMIT,
            message=(
                f"No unrented incentive: your price ${price_per_gpu}/GPU/h is above the "
                f"soft price limit ${soft_limit} (configured base price for this GPU model "
                f"${market_p90} x {rate}). Lower the price to ${soft_limit} or below to earn the "
                "unrented incentive."
            ),
            extra_fields={
                "price_per_gpu": price_per_gpu,
                "machine_price_p90": market_p90,
                "soft_limit_rate": rate,
                "soft_limit_threshold": soft_limit,
            },
        )

    @staticmethod
    def no_payout_because_insufficient_disk_for_vram(
        result: JobResult, measured: InsufficientDisk
    ) -> MinerLogLine:
        # takes the measurement whole: the two totals are interchangeable floats, and swapping
        # them would quietly tell the miner to add disk he already has
        required_disk_gb: float = round(measured.vram_gb * measured.rate, 1)
        if measured.disk_unknown:
            # no reading: "0 GB of total disk" would be false
            fix = (
                "Install containerd's ctr CLI on the host (the containerd package ships it)"
                if measured.needs_ctr
                else "Fix the cause above so Docker's containerd answers with a root on the host"
            )
            message = (
                f"No unrented incentive: this executor's disk could not be measured, because the validator could not "
                f"find where Docker's containerd image store keeps containers ({measured.unknown_cause}). An idle "
                f"executor must have at least {measured.rate}x its {measured.vram_gb} GB of GPU VRAM "
                f"({required_disk_gb} GB) in total disk. {fix}, or rent it out to earn."
            )
        else:
            message = (
                f"No unrented incentive: this executor has {measured.disk_gb} GB of total disk but "
                f"{measured.vram_gb} GB of GPU VRAM. An idle executor must have at least "
                f"{measured.rate}x its GPU VRAM in disk to earn the unrented incentive. Give it at "
                f"least {required_disk_gb} GB of total disk, or rent it out to earn."
            )
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.INSUFFICIENT_DISK_FOR_VRAM,
            message=message,
            extra_fields={
                "total_vram_gb": measured.vram_gb,
                "total_disk_gb": None if measured.disk_unknown else measured.disk_gb,
                # unknown is not measured-short: consumers must not tell this provider to add disk
                "disk_unknown": measured.disk_unknown,
                "min_disk_to_vram_rate": measured.rate,
                "required_disk_gb": required_disk_gb,
            },
        )

    @staticmethod
    def no_payout_because_insufficient_ram_for_vram(
        result: JobResult, measured: InsufficientRam
    ) -> MinerLogLine:
        required_ram_gb: float = measured.required_ram_gb
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.INSUFFICIENT_RAM_FOR_VRAM,
            message=(
                f"No unrented incentive: this executor has {measured.ram_gb} GB of RAM but "
                f"{measured.vram_gb} GB of GPU VRAM. An idle executor needs system RAM of at least "
                f"{measured.rate}x its GPU VRAM to earn the unrented incentive. Give it at least "
                f"{required_ram_gb} GB of RAM, or rent it out to earn."
            ),
            extra_fields={
                "total_vram_gb": measured.vram_gb,
                "total_ram_gb": measured.ram_gb,
                "min_ram_to_vram_rate": measured.rate,
                "required_ram_gb": required_ram_gb,
            },
        )

    @staticmethod
    def no_payout_because_kernel_below_minimum(result: JobResult, kernel: str) -> MinerLogLine:
        required = ".".join(map(str, MIN_IDLE_PAY_KERNEL))
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.KERNEL_BELOW_MINIMUM,
            message=(
                f"No unrented incentive: this executor runs Linux kernel {kernel}. On a kernel older than {required}, "
                "a large write by a renter can stop Docker on the whole node. Install kernel "
                f"{required} or newer and reboot the host, or rent this executor out to earn."
            ),
            extra_fields={"kernel": kernel, "required_kernel": required},
        )

    @staticmethod
    def no_payout_because_no_unrented_capacity_for_gpu_count(
        result: JobResult, count_bucket: int | None
    ) -> MinerLogLine:
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.NO_UNRENTED_CAPACITY_FOR_GPU_COUNT,
            message=(
                f"No unrented incentive: there is currently no unrented-incentive capacity for "
                f"{result.gpu_count}x {result.gpu_model} (its GPU-count tier has no cap this "
                f"cycle). Rent this executor out to earn."
            ),
            extra_fields={
                "count_bucket": count_bucket,
                "max_cap": result.max_cap,
                "unrented_cap_multiplier": result.unrented_cap_multiplier,
                "total_rental_cost": result.total_rental_cost,
            },
        )

    @staticmethod
    def no_payout_because_nvidia_driver_below_minimum(result: JobResult, required: str | None) -> MinerLogLine:
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.NVIDIA_DRIVER_BELOW_MINIMUM,
            message=(
                f"No unrented incentive: NVIDIA driver {result.nvidia_driver_version} is below "
                f"{required or 'the minimum version'}, the version the network requires for its branch. Upgrade the "
                "NVIDIA driver on this executor to earn the unrented incentive."
            ),
            extra_fields={
                "nvidia_driver_version": result.nvidia_driver_version,
                # the portal and the CLI show this instead of their own copy of the rule
                "required_nvidia_driver_version": required,
                # recorded only at multiplier 0; a node blocked before pricing never gets it set
                "driver_multiplier": 0.0,
            },
        )

    @staticmethod
    def no_payout_because_sysbox_not_enabled(result: JobResult) -> MinerLogLine:
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.SYSBOX_NOT_ENABLED,
            message=(
                "No unrented incentive: this executor does not run the sysbox runtime, which is "
                "required for unrented incentive. Enable sysbox on this executor to earn."
            ),
            extra_fields={"sysbox_runtime": result.sysbox_runtime},
        )

    @staticmethod
    def no_payout_because_full_8x_without_ncu_or_split(
        result: JobResult, missing: MissingFull8xCapability
    ) -> MinerLogLine:
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.FULL_8X_WITHOUT_NCU_OR_SPLIT,
            message=(
                f"No unrented incentive: an idle {result.gpu_count}x {result.gpu_model} must offer "
                "NCU profiling, GPU splitting or confidential computing. Either open the host "
                "profiling counters (NVreg_RestrictProfilingToAdminUsers=0, then reboot), which "
                "also makes the node rentable only as a whole host, or set a minimum GPU count "
                "below the full node in the Miner Portal on a host that supports docker storage "
                "limits, or run the executor inside a confidential VM whose TDX attestation "
                "passes, or rent it out to earn."
            ),
            extra_fields={
                "ncu_profiling_access": missing.ncu_profiling_access,
                "ncu_profiling_scrape_error": missing.ncu_profiling_scrape_error,
                "supports_gpu_splitting": result.supports_gpu_splitting,
                "gpu_splitting_min_count": result.gpu_splitting_min_count,
            },
        )

    @staticmethod
    def no_payout_because_cannot_apply_gpu_power_cap(
        result: JobResult, incapable: PowerCapIncapable
    ) -> MinerLogLine:
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.CANNOT_APPLY_GPU_POWER_CAP,
            message=(
                "No unrented incentive: this executor's container cannot set a GPU power limit "
                "(nvidia-smi -pl), which Lium's own idle jobs need. The official executor stack "
                "already runs privileged, so first update it: 'docker compose pull && docker "
                "compose up -d' in neurons/executor. If you run a custom compose, give the "
                "executor container privileged: true (or CAP_SYS_ADMIN) and make sure "
                "/dev/nvidiactl is owned by root inside it - under sysbox the device is mapped "
                "to an unprivileged uid, so the executor must run outside the sysbox user "
                "namespace. Fix it, or rent this executor out to earn."
            ),
            extra_fields={
                "container_cap_eff": incapable.container_cap_eff,
                "nvidiactl_owner_uid": incapable.nvidiactl_owner_uid,
            },
        )

    @staticmethod
    def no_payout_because_port_limited_remainder(
        result: JobResult, port_limited: PortLimitedRemainder
    ) -> MinerLogLine:
        # `result` is the free portion; the message names the GPUs the missing ports leave unpaid.
        unpaid: int = port_limited.unpaid_gpu_count
        if port_limited.free_split_count == 0:
            # fewer free GPUs than the minimum rental: no port change makes them rentable
            return MinerLogLine._no_payout(
                result,
                reason=ZeroIncentiveReason.PORT_LIMITED_REMAINDER,
                message=(
                    f"No unrented incentive for the {unpaid} free GPU(s) on this partially rented node: "
                    "they are fewer than its minimum rental, so nobody can rent them. The rented GPUs "
                    "keep earning. Idle pay resumes when the rental ends."
                ),
                extra_fields={
                    "gpu_count": unpaid,
                    "available_port_count": port_limited.available_port_count,
                    "required_port_count": port_limited.required_port_count,
                    "free_split_count": 0,
                    "paid_split_count": 0,
                },
            )
        if port_limited.port_check_deferred:
            # DAH-5851: the count is this deferred cycle's filler ports; the node's own free ports were not measured,
            # so naming it as the node's free ports (or asking for more ports) would misstate the node
            because = _DEFERRED_BECAUSE.get(
                port_limited.port_check_deferred_cause, _DEFERRED_BECAUSE["disk_pressure"]
            )
            return MinerLogLine._no_payout(
                result,
                reason=ZeroIncentiveReason.PORT_CHECK_DEFERRED_REMAINDER,
                message=(
                    f"No unrented incentive this cycle for {unpaid} of the free GPUs on this partially rented "
                    f"node: its port check was deferred because {because}, "
                    "and idle pay counts only ports measured in the same cycle "
                    f"({port_limited.available_port_count} this time). The free GPUs stay listed on the ports "
                    "from the last completed check and the rented GPUs keep earning. How many of the free GPUs "
                    "earn after this depends on the free ports the next completed port check measures."
                ),
                extra_fields={
                    "gpu_count": unpaid,
                    "available_port_count": port_limited.available_port_count,
                    "required_port_count": port_limited.required_port_count,
                    "free_split_count": port_limited.free_split_count,
                    "paid_split_count": port_limited.paid_split_count,
                },
            )
        if port_limited.paid_split_count:
            lead = (
                f"No unrented incentive for {unpaid} of the free GPUs on this partially rented node: "
                f"it has {port_limited.available_port_count} free port(s) for "
                f"{port_limited.free_split_count} free GPU split(s), and each split needs its own port "
                f"for a renter, so {port_limited.paid_split_count} split(s) keep earning. "
            )
        else:
            lead = (
                f"No unrented incentive for the {unpaid} free GPU(s) on this partially rented node: "
                f"it has {port_limited.available_port_count} free port(s) and needs at least "
                f"{MIN_PORT_COUNT} to list and rent them, so nobody can rent these GPUs right now. "
            )
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.PORT_LIMITED_REMAINDER,
            message=(
                lead + "The rented GPUs keep earning. Full idle pay resumes when the rental ends or the "
                f"node has {port_limited.required_port_count} open free ports."
            ),
            extra_fields={
                "gpu_count": unpaid,
                "available_port_count": port_limited.available_port_count,
                "required_port_count": port_limited.required_port_count,
                "free_split_count": port_limited.free_split_count,
                "paid_split_count": port_limited.paid_split_count,
            },
        )

    @staticmethod
    def no_payout_because_disk_limited_remainder(
        result: JobResult, disk_limited: DiskLimitedRemainder, min_free_disk_gb: int
    ) -> MinerLogLine:
        # `result` is the free portion; the message names the GPUs the missing disk room leaves unpaid
        unpaid: int = disk_limited.unpaid_gpu_count
        floor: str = f"{min_free_disk_gb} GB"
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.DISK_LIMITED_REMAINDER,
            message=(
                f"No unrented incentive for the {unpaid} free GPU(s) on this partially rented node: it has less "
                f"than {floor} free disk, so they are not listed. The rented GPUs keep earning. Idle pay resumes "
                f"when the node has {floor} free."
            ),
            extra_fields={
                "gpu_count": unpaid,
                "free_split_count": disk_limited.free_split_count,
                "paid_split_count": disk_limited.paid_split_count,
                "required_free_gb": min_free_disk_gb,
            },
        )

    # ── Spot-node pay: an idle spot node that is not paid ────────────────────

    @staticmethod
    def no_payout_because_spot_without_lium_filler(result: JobResult) -> MinerLogLine:
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.SPOT_WITHOUT_LIUM_FILLER,
            message=(
                "No subnet incentive: this spot-tier executor is not running a Lium filler job. "
                "Spot-tier executors earn only while Lium's filler jobs run on them."
            ),
            extra_fields={"has_lium_filler": result.has_lium_filler},
        )

    @staticmethod
    def no_payout_because_spot_no_filler_revenue_for_gpu_config(result: JobResult) -> MinerLogLine:
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.SPOT_NO_FILLER_REVENUE_FOR_GPU_CONFIG,
            message=(
                f"No subnet incentive: there is no average filler revenue yet for the "
                f"{result.gpu_count}x {result.gpu_model} configuration, and spot-tier pay is "
                "measured against it."
            ),
            extra_fields={"filler_revenue_per_gpu_hour": result.filler_revenue_per_gpu_hour},
        )

    @staticmethod
    def no_payout_because_spot_no_headroom_at_burn_cap(result: JobResult, paid_fraction: float) -> MinerLogLine:
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.SPOT_NO_HEADROOM_AT_BURN_CAP,
            message=(
                "No subnet incentive this cycle: the unrented pool already takes the whole burn "
                "emission, so nothing is left for spot-tier pay, which is paid on top of it."
            ),
            extra_fields={
                "effective_rate": result.effective_rate,
                "unbucketed_share": result.unbucketed_share,
                "paid_fraction": paid_fraction,
            },
        )

    # ── Rented: in the mining pool but scored 0 ──────────────────────────────

    @staticmethod
    def no_payout_because_rented_sysbox_not_confirmed(result: JobResult) -> MinerLogLine:
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.RENTED_SYSBOX_NOT_CONFIRMED,
            message=(
                "Rented node: our Sysbox test did not pass, so the rented GPUs earn no incentive this cycle. Run "
                "`nvidia-smi` on the host. \"Driver/library version mismatch\" means the NVIDIA driver was updated "
                "without a reboot. To fix that mismatch, click Pause New Rentals and wait until every rental on the "
                "node has ended. Backups and restores can continue for hours. Wait until `sudo docker ps -q --filter "
                "name=lium-storage-` succeeds and prints nothing, and `sudo pgrep -f \"(backup|restore)_storage[.]py\"` "
                "prints nothing too. Only then reboot the host and run `docker compose up -d` in the executor directory. "
                "If you paused rentals for this fix, click Resume New Rentals once the node is ready. If `nvidia-smi` shows no "
                "mismatch, check that Sysbox is installed and running."
            ),
            extra_fields={
                "sysbox_runtime": result.sysbox_runtime,
                "sysbox_multiplier": result.sysbox_multiplier,
            },
        )

    @staticmethod
    def no_payout_because_rented_score_zeroed(result: JobResult, warning: str) -> MinerLogLine:
        # the measured values change with every reading: kept out of the message, which the portal groups by
        causes: list[str] = [cause.partition(" (")[0] for cause in warning.split(" | ")]
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.RENTED_SCORE_ZEROED,
            message=f"No subnet incentive while rented: {'; '.join(causes)}. Open the node in the portal for the fix.",
            extra_fields={"detail": warning},
        )

    # ── Group C: the validation run did not pass ─────────────────────────────

    @staticmethod
    def validation_failure_code(result: JobResult) -> str:
        """The reason code of the event that ended the run; the fallback when there is none."""
        event = result.validation_event
        return (
            result.failure_reason_code
            or (event.reason_code if event is not None else None)
            or UNCLASSIFIED_VALIDATION_FAILURE
        )

    @staticmethod
    def no_payout_because_validation_failed(result: JobResult) -> MinerLogLine:
        event = result.validation_event
        reason_code: str = MinerLogLine.validation_failure_code(result)
        # the event's check_id/remediation belong to it only when it is the one that ended the run
        same_event: bool = event is not None and event.reason_code == reason_code
        return MinerLogLine._no_payout(
            result,
            reason=ZeroIncentiveReason.VALIDATION_FAILED,
            message=(
                f"No subnet incentive: validation did not pass this cycle ({reason_code}). "
                "Fix the failed check to earn; the node's validation log names it."
            ),
            extra_fields={
                "reason_code": reason_code,
                "check_id": event.check_id if same_event else None,
                "remediation": event.remediation if same_event else None,
            },
        )

    # ── Calculation reports: the per-cycle lines every scored node gets ───────

    @staticmethod
    def mining_score_calculated(result: JobResult, rental_tier_factor: float = 1.0) -> MinerLogLine:
        formula: str = (
            "score * gpu_portion * gpu_count / total_gpu_count * sysbox_multiplier * uptime_multiplier "
            "* driver_multiplier"
        )
        tier_fields: dict[str, Any] = {}
        if rental_tier_factor != 1.0:
            # Only a rented FLEX or spot node carries the factor, so every other line reads as before.
            factor_name: str = "flex_rental_factor" if result.is_flex else "spot_rental_factor"
            formula += f" * {factor_name}"
            tier_fields = {factor_name: rental_tier_factor}
        return MinerLogLine(
            message=f"Mining score is calculated successfully. Formula: {formula}",
            fields={
                "executor_id": str(result.executor_info.uuid),
                "gpu_model": result.gpu_model,
                "gpu_count": result.gpu_count,
                "sysbox_multiplier": result.sysbox_multiplier,
                "driver_multiplier": result.driver_multiplier,
                "nvidia_driver_version": result.nvidia_driver_version,
                "uptime_multiplier": result.uptime_multiplier,
                "mining_score": result.mining_score,
                "gpu_portion": result.gpu_portion,
                "total_gpu_count": result.total_gpu_count,
                "rental_created": result.rental_created_at,
                **tier_fields,
            },
        )

    @staticmethod
    def mining_incentive_calculated(
        hotkey: str, result: JobResult, total_mining_score: float, mining_share: float
    ) -> MinerLogLine:
        return MinerLogLine(
            message=(
                "Incentive score is calculated successfully. Formula: mining_share * mining_score "
                "/ total_mining_score"
            ),
            fields={
                "hotkey": hotkey,
                "executor_id": str(result.executor_info.uuid),
                "mining_score": result.mining_score,
                "total_mining_score": total_mining_score,
                "mining_share": mining_share,
                "gpu_model": result.gpu_model,
                "gpu_count": result.gpu_count,
                "incentive": result.incentive,
            },
        )

    @staticmethod
    def rental_incentive_calculated(hotkey: str, result: JobResult, count_bucket: int) -> MinerLogLine:
        return MinerLogLine(
            message=(
                "Rental price incentive for executor is calculated successfully. Formula: "
                "rental_share * gpu_count * effective_rate / total_rental_cost"
            ),
            fields={
                "hotkey": hotkey,
                "executor_id": str(result.executor_info.uuid),
                "gpu_model": result.gpu_model,
                "gpu_count": result.gpu_count,
                "hourly_rate": result.hourly_rate,
                "sysbox_runtime": result.sysbox_runtime,
                "sysbox_multiplier": result.sysbox_multiplier,
                "provider_discord_connected": result.provider_discord_connected,
                "nvidia_driver_version": result.nvidia_driver_version,
                "driver_multiplier": result.driver_multiplier,
                "unrented_cap_multiplier": result.unrented_cap_multiplier,
                "effective_rate": result.effective_rate,
                "total_unrented_by_gpu_type": result.total_unrented_by_gpu_type,
                "count_bucket": count_bucket,
                "max_cap": result.max_cap,
                "cap_dilution_applied": result.cap_dilution_applied,
                "rental_share": result.rental_share,
                "burn_share": result.burn_share,
                "incentive": result.incentive,
                "total_rental_cost": result.total_rental_cost,
                **(
                    {}
                    if result.flex_midpoint_weight is None
                    else {
                        "flex_midpoint_weight": result.flex_midpoint_weight,
                        "flex_secure_half_rate": result.flex_secure_half_rate,
                        "flex_spot_half_rate": result.flex_spot_half_rate,
                    }
                ),
            },
        )

    @staticmethod
    def flex_pay_above_bucket_rate_calculated(
        result: JobResult, incentive_above_bucket_rate: float, paid_fraction: float
    ) -> MinerLogLine:
        # report line, not a zero reason
        return MinerLogLine(
            message=(
                "Unrented incentive: a FLEX executor is paid flex_secure_half_rate + flex_spot_half_rate per GPU. "
                "The part above effective_rate in the line above is paid on top of it. Formula: unbucketed_share * "
                "gpu_count * (floor_top_up_rate + flex_spot_half_rate) / unbucketed_rental_cost (paid_fraction < 1: "
                "the pool had room for only that part of spot pay and floor top-ups)."
            ),
            fields={
                "executor_id": str(result.executor_info.uuid),
                "gpu_model": result.gpu_model,
                "gpu_count": result.gpu_count,
                "event": "flex_pay_above_bucket_rate_calculated",
                "effective_rate": result.effective_rate,
                "flex_secure_half_rate": result.flex_secure_half_rate,
                "flex_spot_half_rate": result.flex_spot_half_rate,
                "floor_top_up_rate": result.floor_top_up_rate,
                "unbucketed_share": result.unbucketed_share,
                "unbucketed_rental_cost": result.unbucketed_rental_cost,
                "paid_fraction": paid_fraction,
                "incentive_above_bucket_rate": incentive_above_bucket_rate,
                "incentive": result.incentive,
            },
        )

    @staticmethod
    def spot_pay_incentive_calculated(
        hotkey: str,
        result: JobResult,
        secure_rate: float,
        filler_rate: float,
        paid_fraction: float,
        pay_factor: float,
        secure_share: float = 1.0,
        floor_factor: float = 0.0,
    ) -> MinerLogLine:
        cap_note: str = (
            f" Spot cap dilution applied: {result.spot_gpus_in_bucket} idle Spot GPUs of this GPU model "
            f"in the {result.count_bucket}-GPU bucket against a cap of {result.spot_cap}, so the rate is "
            f"multiplied by {result.spot_cap_multiplier:.4f}."
            if result.spot_cap_multiplier is not None and result.spot_cap_multiplier < 1
            else ""
        )
        return MinerLogLine(
            message=(
                "Spot-tier incentive for executor is calculated successfully. Formula: "
                "unbucketed_share * gpu_count * effective_rate / unbucketed_rental_cost, "
                f"effective_rate = min({pay_factor:g} * filler_revenue_per_gpu_hour, secure_rate) "
                f"(secure_rate = {secure_share:g} * secure_pay * sysbox_multiplier * driver_multiplier; secure_pay = "
                f"max(hourly_rate * the Secure cap multiplier of the GPU model and bucket, {floor_factor:g} * "
                "filler_revenue_per_gpu_hour where a Secure node gets that floor: a sample at the Secure size): "
                "what an idle Secure node of this configuration is paid) "
                "* spot_cap_multiplier (min(spot GPUs, spot_cap) / spot GPUs: idle Spot GPUs of the "
                "GPU model and bucket share the Secure cap, in a pool of their own) "
                "* spot_pool_multiplier (below 1 when the GPU model's spot nodes together would be paid "
                f"more than {pay_factor:g} x what its fillers earn per hour, filler_revenue_usd_per_hour); "
                "paid on top of the rental share (paid_fraction < 1: the pool had room for only "
                "that part of spot pay and floor top-ups)" + cap_note
            ),
            fields={
                "hotkey": hotkey,
                "executor_id": str(result.executor_info.uuid),
                "gpu_model": result.gpu_model,
                "gpu_count": result.gpu_count,
                "filler_revenue_per_gpu_hour": result.filler_revenue_per_gpu_hour,
                "filler_rate": filler_rate,
                "hourly_rate": result.hourly_rate,
                "sysbox_multiplier": result.sysbox_multiplier,
                "driver_multiplier": result.driver_multiplier,
                "secure_rate": secure_rate,
                "count_bucket": result.count_bucket,
                "spot_cap": result.spot_cap,
                "spot_gpus_in_bucket": result.spot_gpus_in_bucket,
                "spot_cap_multiplier": result.spot_cap_multiplier,
                "filler_revenue_usd_per_hour": result.filler_revenue_usd_per_hour,
                "spot_pool_multiplier": result.spot_pool_multiplier,
                "effective_rate": result.effective_rate,
                "rental_share": result.rental_share,
                "burn_share": result.burn_share,
                "incentive": result.incentive,
                "unbucketed_share": result.unbucketed_share,
                "unbucketed_rental_cost": result.unbucketed_rental_cost,
                "paid_fraction": paid_fraction,
            },
        )

    @staticmethod
    def secure_filler_revenue_floor_applied(
        result: JobResult,
        diluted_rate: float,
        floored_rate: float,
        top_up_incentive: float,
        paid_fraction: float,
        floor_factor: float,
    ) -> MinerLogLine:
        # report line, not a zero reason: the node is paid more than its listed or diluted rate
        floor: str = (
            f"the {floored_rate:g} USD per GPU-hour Lium guarantees it while it is idle"
            if floored_rate == result.idle_pay_floor_per_gpu_hour
            else f"{floor_factor:g} x the average filler revenue for its GPU configuration"
        )
        return MinerLogLine(
            message=(
                f"Unrented incentive: this executor's listed or diluted rate is below {floor}, "
                "so the difference is paid on top "
                "of the line above. Formula: unbucketed_share * gpu_count * floor_top_up_rate / "
                "unbucketed_rental_cost (paid_fraction < 1: the pool had room for only that part of "
                "spot pay and floor top-ups)."
            ),
            fields={
                "executor_id": str(result.executor_info.uuid),
                "gpu_model": result.gpu_model,
                "gpu_count": result.gpu_count,
                "event": "secure_filler_revenue_floor_applied",
                "hourly_rate": result.hourly_rate,
                "unrented_cap_multiplier": result.unrented_cap_multiplier,
                "diluted_rate": diluted_rate,
                "floored_rate": floored_rate,
                "filler_revenue_per_gpu_hour": result.filler_revenue_per_gpu_hour,
                "floor_top_up_rate": result.floor_top_up_rate,
                "unbucketed_share": result.unbucketed_share,
                "unbucketed_rental_cost": result.unbucketed_rental_cost,
                "paid_fraction": paid_fraction,
                "top_up_incentive": top_up_incentive,
                "incentive": result.incentive,
            },
        )

    @staticmethod
    def secure_filler_revenue_floor_not_paid(
        result: JobResult, diluted_rate: float, floored_rate: float, floor_factor: float
    ) -> MinerLogLine:
        # report line, not a zero reason: the node keeps the pay in the line above
        return MinerLogLine(
            message=(
                f"Unrented incentive: {floor_factor:g} x the average filler revenue for this GPU configuration is "
                "above this executor's listed or diluted rate, but no top-up is paid this cycle: the "
                "unrented pool already takes the whole burn emission, and top-ups are paid on top of it."
            ),
            fields={
                "executor_id": str(result.executor_info.uuid),
                "gpu_model": result.gpu_model,
                "gpu_count": result.gpu_count,
                "event": "secure_filler_revenue_floor_not_paid",
                "diluted_rate": diluted_rate,
                "floored_rate": floored_rate,
                "floor_top_up_rate": result.floor_top_up_rate,
                "unbucketed_share": result.unbucketed_share,
                "incentive": result.incentive,
            },
        )

    @staticmethod
    def unrented_bucket_reassigned(result: JobResult) -> MinerLogLine:
        # DAH-2528 report line, not a zero reason: the node is paid, in a better bucket.
        return MinerLogLine(
            message=(
                f"Unrented incentive: the {result.bucket_reassigned_from}x "
                f"{result.gpu_model} tier was over its capacity when this executor "
                f"was placed, so it is rated against its {result.count_bucket}x "
                f"split tier, which had free capacity and pays a better rate."
            ),
            fields={
                "executor_id": str(result.executor_info.uuid),
                "gpu_model": result.gpu_model,
                "gpu_count": result.gpu_count,
                "event": "unrented_bucket_reassigned",
                "bucket_reassigned_from": result.bucket_reassigned_from,
                "bucket_reassigned_from_multiplier": result.bucket_reassigned_from_multiplier,
                "count_bucket": result.count_bucket,
                "max_cap": result.max_cap,
                "unrented_cap_multiplier": result.unrented_cap_multiplier,
            },
        )

    @staticmethod
    def mining_score_missing(hotkey: str, result: JobResult) -> MinerLogLine:
        # Internal-error case: scoring finished without a mining score. Should not happen.
        return MinerLogLine(
            message="Mining score is not set for job result. This should not happen.",
            fields={
                "hotkey": hotkey,
                "executor_id": str(result.executor_info.uuid),
                "score": result.score,
                "job_score": result.job_score,
                "gpu_model": result.gpu_model,
                "gpu_count": result.gpu_count,
            },
        )
