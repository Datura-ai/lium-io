import time
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from datura.requests.miner_requests import ExecutorSSHInfo
from incentive.miner_incentive_log import IncentiveReason
from protocol.vc_protocol.validator_requests import (
    AVAILABILITY_CATEGORY as AVAILABILITY_CATEGORY,
    PodContainerState,
    PodSshObservation,
    ValidationEvent,
)
from pydantic import BaseModel, Field, PrivateAttr

if TYPE_CHECKING:
    from incentive.miner_incentive_log import MinerLogLine


class MixedFormulaInputs(BaseModel):
    """DAH-2467: what a partially rented split node's incentive was computed from.

    The two blocks are whole `JobResult.incentive_formula_inputs` payloads — the mining
    one for the rented GPUs, the unrented one for the free GPUs — so the stored numbers
    reproduce the paid incentive, which one flattened block cannot do.
    """

    rented_gpu_count: int
    free_gpu_count: int
    mining: dict[str, Any]
    unrented: dict[str, Any]


# DAH-5805: a run the validator's own Redis ended (no pooled connection, a timeout) says nothing about the node
VALIDATOR_REDIS_UNAVAILABLE = "VALIDATOR_REDIS_UNAVAILABLE"


class IncentiveFields(BaseModel):
    """Scoring outputs shared by the completed calculation and the flat publication format."""

    # an idle is_flex node: the weight of each half of its pay, and the halves in USD/hour per GPU after its
    # multipliers. flex_secure_half_rate = effective_rate + floor_top_up_rate, both at that weight; the spot
    # half is paid from the unbucketed share next to floor_top_up_rate.
    flex_midpoint_weight: float | None = None
    flex_secure_half_rate: float | None = None
    flex_spot_half_rate: float | None = None
    # the miner hotkey is in settings.SCORING_EXCLUDED_HOTKEYS (or, while unrented, in
    # IDLE_INCENTIVE_EXCLUDED_HOTKEYS): no incentive from any pool, set by BaseIncentive.calculate_mining_scores. Validation, listing and rentals are unchanged.
    is_hotkey_excluded_from_scoring: bool = False
    # Incentive relevant fields
    mining_score: float | None = None                   # Score for mining pool for scoring logic
    sysbox_multiplier: float | None = None              # Multiplier for sysbox runtime for scoring logic
    driver_multiplier: float | None = None              # Multiplier for the minimum NVIDIA driver requirement
    uptime_multiplier: float | None = None              # Multiplier for uptime
    gpu_portion: float | None = None                    # Portion of the GPU model for scoring logic
    total_gpu_count: int | None = None                  # Total number of GPUs of the same model
    incentive: float | None = None                      # Incentive score for the executor in this cycle
    # DAH-2467: how `incentive` splits across the two pools. Always sums to `incentive`.
    incentive_rented: float | None = None
    incentive_idle: float | None = None
    mining_share: float | None = None
    total_mining_score: float | None = None

    # V2 incentive relevant fields
    effective_rate: float | None = None              # Effective rate for the executor in this cycle for scoring logic
    hourly_rate: float | None = None                  # Hourly rate for the executor in this cycle for scoring logic
    max_cap: int | None = None                        # Max cap for GPU counts in this cycle for scoring logic
    count_bucket: int | None = None                    # gpu_count_bucket the executor is accounted against; 0 = aggregate-cap path
    bucket_reassigned_from: int | None = None          # DAH-2528: gpu_count bucket the executor left because it was over cap
    bucket_reassigned_from_multiplier: float | None = None  # source bucket's cap multiplier at reassignment time
    total_unrented_by_gpu_type: float | None = None          # Weighted GPU count for the executor in this cycle for scoring logic
    cap_dilution_applied: bool | None = None           # Whether the cap dilution is applied for the executor in this cycle for scoring logic
    eligible_for_rental_share: bool = False
    # spot-node pay: set on a spot node that qualifies; its effective_rate is then the paid rate
    spot_pay_candidate: bool = False
    # the share of its own spot rate a spot node is paid: below 1 when its GPU model's spot nodes would
    # together be paid more than the model's fillers earn per hour (filler_revenue_usd_per_hour)
    spot_pool_multiplier: float | None = None
    # DAH-5944: idle spot GPUs have their own cap per (GPU model, bucket) at the secure numbers. Kept apart
    # from max_cap / total_unrented_by_gpu_type / unrented_cap_multiplier, which mean a secure tier.
    spot_cap: int | None = None
    spot_gpus_in_bucket: int | None = None
    spot_cap_multiplier: float | None = None
    # Spot pay and secure-floor top-ups are paid on top of the burn-capped rental share:
    # unbucketed_share is the emission share that pays them, unbucketed_rental_cost their USD/hour,
    # floor_top_up_rate the per-GPU USD/hour the floor added to this node (after its multipliers),
    # on top of its effective_rate, which stays the listed or diluted rate.
    # Set only on a node paid from that share, so every other node's output is unchanged.
    unbucketed_share: float | None = None
    unbucketed_rental_cost: float | None = None
    floor_top_up_rate: float | None = None
    unrented_cap_multiplier: float | None = None          # Cap dilution multiplier: min(count, cap) / count
    rental_share: float | None = None                  # Rental share for the executor in this cycle for scoring logic
    burn_share: float | None = None                    # Burn share for the executor in this cycle for scoring logic
    total_rental_cost: float | None = None              # Total rental cost for the executor in this cycle for scoring logic
    rental_share_raw: float | None = None
    total_burn_emission: float | None = None
    validator_tao_price_usd: float | None = None
    validator_alpha_rate_tao_per_block: float | None = None
    estimated_epoch_emission_usd: float | None = None
    tempo_blocks: int | None = None
    seconds_per_block: int | None = None
    fixed_ratio: float | None = None


    # Delivery buffers with dedicated export paths (full_log_text, direct publish);
    # excluded so no model_dump ever serializes them raw.
    incentive_logs: list[str] = Field(default_factory=list, exclude=True)
    # DAH-2340 wire reasons for the backend; [] when no catalogued reason was recorded.
    zero_incentive_reasons: list[IncentiveReason] = Field(default_factory=list, exclude=True)

    def scoring_values(self) -> dict[str, Any]:
        # Public serialization omits the log and reason buffers.
        return {name: getattr(self, name) for name in IncentiveFields.model_fields}


class JobResult(IncentiveFields):
    spec: dict | None = None
    # the GPU anchor refused the scraped set: specs are published as None (the backend keeps the stored node and its
    # rentals, and no GPU sync runs on the refused set); `spec` stays the scrape for scoring and the checks that read it
    specs_withheld: bool = False
    executor_info: ExecutorSSHInfo
    score: float
    job_score: float
    collateral_deposited: bool = False
    job_batch_id: str
    log_status: str
    log_text: str
    validation_event: ValidationEvent | None = None
    # One timestamp shared by every executor finalized in this validator cycle.
    # It is assigned after final weights are calculated and is the accounting/day key.
    scored_at: datetime | None = None
    # When this node check started, set by the run every check goes through (wave, rerun, express lane): the backend
    # dates the check's look by it, not by job_batch_id.
    check_started_at: datetime | None = None
    check_finished_at: datetime | None = Field(default=None, exclude=True)
    gpu_model: str | None = None
    gpu_count: int = 0
    sysbox_runtime: bool = False
    nvidia_driver_version: str = ""  # reported gpu.driver string, e.g. "580.95.05"
    supports_gpu_splitting: bool = False
    gpu_splitting_min_count: int | None = None
    ssh_pub_keys: list[str] | None = None
    is_rented: bool = False
    # set by TaskService when the run reached the node and ended on a check of its own: a result that sends None
    # (stored list kept) still counts as one of the validator's own readings in the cycle's outage share. Not sent
    reached_the_node: bool = Field(default=False, exclude=True)
    # GPUs held by rented pods (DAH-2467). None = unknown (old backend or not rented) — the
    # executor is then scored whole-box; set and below gpu_count on a split node, the incentive
    # engine scores the free GPUs in the unrented pool.
    rented_gpu_count: int | None = None
    # DAH-5933: the pod ids of the node's own rental in the snapshot this result was scored with, sorted; [] = scored
    # idle, None = not known (kept before this field, or a verdict the snapshot's rental does not match). A kept result
    # stands in for a later cycle only for this exact rental state (executor_rollout.kept_result_stands_in).
    rental_pod_ids: list[str] | None = None
    # DAH-2467: the free remainder of a partially rented split node. It is always rated at the
    # minimum-split tier and rate, never as a bundle of its own size.
    is_split_remainder: bool = False
    # DAH-3698: free GPUs of the remainder left out of the idle pool for want of a free port per split
    port_unpaid_gpu_count: int = 0
    is_spot: bool = False
    # in the backend's provider_spot_executor_ids, the spot pay list: set to Spot by its provider, or
    # force-spot by a penalty demotion; not a banned hotkey, pin or no-incentive rental. Gates spot-node pay.
    is_on_spot_pay_list: bool = False
    # tier "flex" in the backend's executor_configs, under the rental_price algorithm: paid idle the midpoint of
    # a secure node's pay and a spot node's, rented FLEX_RENTAL_INCENTIVE_FACTOR of a rented secure node's.
    # Such a node is neither is_spot nor is_on_spot_pay_list.
    is_flex: bool = False
    is_new_rentals_paused: bool = False
    is_filler_low_output: bool = False  # the backend reports a problem on a filler entry: no unrented incentive
    is_in_maintenance: bool = False  # inside a running provider maintenance window: no incentive, rented or not
    is_provider_banned: bool = False
    provider_discord_connected: bool = True
    is_provider_email_held: bool = False
    rental_created_at: datetime | None = None
    default_job_owner: str | None = None  # "miner" | "lium" | None; miner default job is excluded from unrented incentive
    has_lium_filler: bool = False  # the backend lists at least one active Lium filler container on the node
    # the node's GPU configuration's average filler USD per GPU-hour; None = no usable sample
    filler_revenue_per_gpu_hour: float | None = None
    # the same average at the Spot sample size, read for an is_flex node only: the spot half of its pay
    filler_revenue_per_gpu_hour_at_spot_sample: float | None = None
    # the same average at the Secure sample size, read for an is_spot node only: the floor part of its ceiling
    filler_revenue_per_gpu_hour_at_secure_sample: float | None = None
    # DAH-5128: what Lium's fillers earn per hour in total on the node's GPU model; the most all its
    # idle spot nodes are paid together. None = no usable sample
    filler_revenue_usd_per_hour: float | None = None
    # the least USD per GPU-hour the backend guarantees this idle node; None = no guarantee
    idle_pay_floor_per_gpu_hour: float | None = None

    # tdx attestation relevant fields
    attestation_digest: str | None = None
    tee_type: str | None = None
    tdx_attestation_passed: bool = False
    # G1 — NVIDIA CC GPU attestation outcome (None = not performed)
    gpu_attestation_passed: bool | None = None
    executor_image_report: dict[str, Any] | None = None
    # DAH-3338: container state per rented pod plus reaped orphans; None = the cycle never
    # observed any (not reached the rented-state check, nothing reaped).
    pod_states: list[PodContainerState] | None = None
    # this node's rented pods as the cycle's SSH probe saw them (services/pod_ssh_probe.py);
    # None when the node has no rented pod with an ssh_port or the probe did not run.
    pod_ssh: list[PodSshObservation] | None = None
    # DAH-5651: ContextState.host_runtime_fault, this cycle's DinD test container on the host never answered
    host_runtime_fault: bool = False
    # ContextState.kernel_gpu_uuids: this cycle's own kernel GPU read, None when none was made or it failed
    kernel_gpu_uuids_read: list[str] | None = None
    # ContextState.sysbox_daemon_down: a rented node whose scrape saw sysbox-fs or sysbox-mgr down
    sysbox_daemon_down: bool = False
    # ContextState.rented_pod_faults: {pod_id: [host-side fault codes]} for the rented pods this cycle judged
    rented_pod_faults: dict[str, list[str]] | None = None
    # DAH-7358: ContextState.rental_held_failures, a rented node's check failures this cycle
    rental_held_failures: list[ValidationEvent] = Field(default_factory=list)
    # DAH-6784: Context.idle_checks_passed of the pipeline run; None from a path that ran no checks
    idle_checks_passed: list[str] | None = None
    # True only when this cycle opened the shell with known_hosts pinned to executor_info.ssh_host_key,
    # so the node proved it holds that key. Results for nodes the cycle never reached stay False.
    ssh_host_key_verified: bool = False
    # False also for a run that ended before the account check; node_account_mismatched is the proven refusal
    node_account_passed: bool = Field(default=False, exclude=True)
    node_account_mismatched: bool = Field(default=False, exclude=True)

    inspector_outcome: str = "SKIPPED"

    # DAH-2748: every reachability check this cycle failed, with what we saw when we tried.
    # The backend hides such a node from the market until a cycle reports none. None means this
    # cycle never got to check — a failure before the connect leaves the stored errors alone
    # rather than re-listing a node nobody tested.
    availability_errors: list[dict[str, Any]] | None = None

    # DAH-3405: the reason code of the event that ended a run without a score (the failed
    # check's, the finalize or rented halt event's, or EXECUTOR_SSH_UNREACHABLE when the connect
    # itself failed). None on a scored run and on an error no check produced. Read by the
    # rollout-grace classifier at the end of the cycle.
    failure_reason_code: str | None = None
    # The miner hotkey that keeps this machine's score this cycle, set on the other hotkeys' copies
    # when duplicate enforcement zeroes them (checks/duplicate_executor.py).
    duplicate_kept_by: str | None = Field(default=None, exclude=True)
    # Such a copy under the keeper's own executor UUID: one backend row, so it is not published
    # and the row hears only the copy that kept the score.
    duplicate_shares_kept_row: bool = Field(default=False, exclude=True)
    # DAH-6596: when what this result says was observed (time.monotonic()): its construction, or for a row from the
    # miner's answer the answer itself. Such a row observed before an express pass of the same node under the same
    # cycle id is older news than that pass and is not published.
    observed_at: float = Field(default_factory=time.monotonic, exclude=True)
    # DAH-8886: NodeCheckLease.run_id of the check behind this result; None for a row built without checking the node
    run_id: int | None = Field(default=None, exclude=True)
    # DAH-4658: the node's last scored result, standing in for a scrape the renter's GPU reset hid the cards
    # from; scored like the cycle it came from, never published
    carried_for_renter_gpu_reset: bool = Field(default=False, exclude=True)
    # DAH-7118: the node's last pass, credited for a cycle the rental-change rule withholds
    # (carry_rental_change_passes) or for a create stop (DAH-7343); never published, never kept as a pass, does not
    # keep the miner active alone
    carried_for_rental_change: bool = Field(default=False, exclude=True)
    # DAH-5718: the validator's own SSH session died in the port check; no verdict this cycle (withheld at cycle end),
    # only the findings of the checks that finished are published
    session_lost_in_port_check: bool = Field(default=False, exclude=True)

    _mixed_formula_inputs: "MixedFormulaInputs | None" = PrivateAttr(default=None)

    def copy_for_scoring(self) -> "JobResult":
        # Only these lists are extended in place. Scoring reads the large spec without modifying it.
        return self.model_copy(
            update={
                "incentive_logs": self.incentive_logs.copy(),
                "zero_incentive_reasons": self.zero_incentive_reasons.copy(),
            }
        )

    def set_incentive_split(self, rented: float, idle: float) -> None:
        """Record the two-pool breakdown and keep `incentive` equal to their sum."""
        self.incentive_rented = rented
        self.incentive_idle = idle
        self.incentive = rented + idle

    def record_mixed_formula_inputs(self, inputs: "MixedFormulaInputs") -> None:
        """Take both portions' formula snapshots — call it while each portion still holds
        the GPU count its own formula ran on, before the merge restores the whole box."""
        self._mixed_formula_inputs = inputs

    def record_incentive_log(self, line: "MinerLogLine") -> None:
        """Append the line to the miner-facing log; zero-incentive lines also become data for the backend."""
        self.incentive_logs.append(line.to_log_line())
        if line.reason is not None:
            self.zero_incentive_reasons.append(line.to_incentive_reason())

    @property
    def incentive_source(self) -> str:
        """Classify the executor's finalized contribution for this cycle."""
        if self.incentive is None:
            return "unknown"
        if self.incentive <= 0:
            return "zero_incentive"
        if self._is_mixed:
            return "mixed"
        return "rented_emission" if self.is_rented else "idle_incentive"

    @property
    def _is_mixed(self) -> bool:
        """True when the merge produced this row from a rented and a free portion (DAH-2467).

        Keyed on the snapshot, not on the two amounts: a free portion that scored 0 still
        went through the mixed formula, and every label must agree on one answer.
        """
        return self._mixed_formula_inputs is not None

    @property
    def node_state_at_cycle(self) -> str:
        if self._is_mixed:
            return "mixed"
        return "rented" if self.is_rented else "idle"

    @property
    def incentive_formula_version(self) -> str:
        if self._is_mixed:
            return "mixed_v1"
        return "rental_price_v2" if self._paid_from_rental_share else "mining_v1"

    @property
    def _paid_from_rental_share(self) -> bool:
        return self.eligible_for_rental_share or self.spot_pay_candidate

    @property
    def incentive_formula_inputs(self) -> dict[str, Any]:
        """Snapshot the exact scalar inputs needed to explain this cycle's incentive."""
        if self._mixed_formula_inputs is not None:
            # The property's contract is a plain JSON-ready dict, and the payload is
            # published straight into a JSON message.
            return self._mixed_formula_inputs.model_dump()
        if self._paid_from_rental_share:
            inputs: dict[str, Any] = {
                "rental_share": self.rental_share,
                "rental_share_raw": self.rental_share_raw,
                "total_burn_emission": self.total_burn_emission,
                "burn_share": self.burn_share,
                "gpu_model": self.gpu_model,
                "gpu_count": self.gpu_count,
                "hourly_rate": self.hourly_rate,
                "unrented_cap_multiplier": self.unrented_cap_multiplier,
                "sysbox_multiplier": self.sysbox_multiplier,
                "driver_multiplier": self.driver_multiplier,
                "effective_rate": self.effective_rate,
                "total_rental_cost": self.total_rental_cost,
                "count_bucket": self.count_bucket,
                "bucket_reassigned_from": self.bucket_reassigned_from,
                "bucket_reassigned_from_multiplier": self.bucket_reassigned_from_multiplier,
                "max_cap": self.max_cap,
                "total_unrented_by_gpu_type": self.total_unrented_by_gpu_type,
                "cap_dilution_applied": self.cap_dilution_applied,
                "validator_tao_price_usd": self.validator_tao_price_usd,
                "validator_alpha_rate_tao_per_block": self.validator_alpha_rate_tao_per_block,
                "estimated_epoch_emission_usd": self.estimated_epoch_emission_usd,
                "tempo_blocks": self.tempo_blocks,
                "seconds_per_block": self.seconds_per_block,
                "fixed_ratio": self.fixed_ratio,
            }
            if self.unbucketed_share is not None:
                # rental_price_v2 has two terms once these keys are present (documented in the
                # lium_protocol README, 1.5.0):
                #   rental term:     rental_share * gpu_count * effective_rate / total_rental_cost
                #   unbucketed term: unbucketed_share * gpu_count * floor_top_up_rate / unbucketed_rental_cost
                # A floored secure node is paid both. A spot node (spot_pay: true) is paid only the
                # unbucketed term, with floor_top_up_rate = effective_rate.
                inputs["unbucketed_share"] = self.unbucketed_share
                inputs["unbucketed_rental_cost"] = self.unbucketed_rental_cost
                inputs["floor_top_up_rate"] = self.floor_top_up_rate
                if self.spot_pay_candidate:
                    inputs["spot_pay"] = True
            if self.flex_midpoint_weight is not None:
                # effective_rate = flex_midpoint_weight * hourly_rate * unrented_cap_multiplier * the multipliers;
                # the unbucketed term pays floor_top_up_rate + flex_spot_half_rate
                inputs["flex_midpoint_weight"] = self.flex_midpoint_weight
                inputs["flex_secure_half_rate"] = self.flex_secure_half_rate
                inputs["flex_spot_half_rate"] = self.flex_spot_half_rate
            return inputs
        return {
            "score": self.score,
            "mining_share": self.mining_share,
            "mining_score": self.mining_score,
            "total_mining_score": self.total_mining_score,
            "rental_share": self.rental_share,
            "rental_share_raw": self.rental_share_raw,
            "total_burn_emission": self.total_burn_emission,
            "burn_share": self.burn_share,
            "gpu_portion": self.gpu_portion,
            "gpu_model": self.gpu_model,
            "gpu_count": self.gpu_count,
            "total_gpu_count": self.total_gpu_count,
            "sysbox_multiplier": self.sysbox_multiplier,
            "uptime_multiplier": self.uptime_multiplier,
            "driver_multiplier": self.driver_multiplier,
            "validator_tao_price_usd": self.validator_tao_price_usd,
            "validator_alpha_rate_tao_per_block": self.validator_alpha_rate_tao_per_block,
            "estimated_epoch_emission_usd": self.estimated_epoch_emission_usd,
            "tempo_blocks": self.tempo_blocks,
            "seconds_per_block": self.seconds_per_block,
            "fixed_ratio": self.fixed_ratio,
        }

    @property
    def full_log_text(self) -> str:
        """Return the full log text including the incentive logs."""
        if not self.log_text or not self.incentive_logs:
            return self.log_text
        text: str = self.log_text + "\n\n Incentive Scores Calculation Logs: " + "\n\n".join(self.incentive_logs)
        if self._is_mixed:
            text += (
                f"\n\nPartially rented split node total: rented {self.incentive_rented} "
                f"+ idle {self.incentive_idle} = {self.incentive}"
            )
        return text

    @property
    def is_successful(self):
        return (self.score > 0 or self.job_score > 0) and self.gpu_model and self.gpu_count > 0


def build_msg(
    *,
    event: str,
    reason: str,
    severity: str,
    impact: str,
    remediation: str = "",
    category: str = "runtime",
    what: dict | None = None,
    warnings: list[str] | None = None,
    help_uri: str | None = None,
    check_id: str = "",
    pipeline_id: str | None = None,
    ctx: dict | None = None,
) -> ValidationEvent:
    """Return a consistent structured message with timestamp and trace ID."""
    return ValidationEvent(
        event=event,
        reason_code=reason,
        severity=severity,
        category=category,
        impact=impact,
        remediation=remediation,
        what_we_saw=what or {},
        warnings=warnings or [],
        help_uri=help_uri,
        check_id=check_id,
        pipeline_id=pipeline_id,
        trace_id=str(uuid.uuid4()),
        when=datetime.now(UTC),
        context=ctx or {},
    )
