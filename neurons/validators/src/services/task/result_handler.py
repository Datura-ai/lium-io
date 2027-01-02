"""Result handling for validator task execution.

This module handles the post-pipeline processing: persisting verification data to Redis
and converting the validation context into a JobResult for reporting.
"""

import logging
import time
from datetime import datetime
from typing import Any, Callable, Optional

from datura.requests.miner_requests import ExecutorSSHInfo
from payload_models.payloads import MinerJobRequestPayload
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse
from protocol.vc_protocol.validator_requests import ResetVerifiedJobReason, ValidationEvent
from services.efa_link_probe import SPEC_KEY as EFA_LINK_SPEC_KEY
from services.gpu_spec_table import (
    classify_gpu_model,
    list_sxm_on_pcie_adapter_as_pcie,
    reference_gpu_model,
)
from services.redis_service import (
    GPU_ANCHOR_KEY,
    INSPECTOR_EVENT_CHANNEL,
    RedisService,
)
from services.roce_link_probe import SPEC_KEY as ROCE_LINK_SPEC_KEY

from core.config import settings
from core.utils import _m, get_extra_info
from incentive.config import BASE_GPU_MAP

from .checks.container_download_speed import SPECS_KEYS, slow_download_mbps
from .checks.rental_owner import listed_under_another_miner, rental_of_this_node
from .checks.verifyx import hold_verifyx_ema, verifyx_ema_hold_reason
from .event_report_fit import fit_event_report
from .models import JobResult
from .pipeline import Context

logger = logging.getLogger(__name__)


def _canonicalize_published_gpu_names(specs: dict) -> dict:
    gpu = specs.get("gpu")
    if not isinstance(gpu, dict):
        return specs

    details = gpu.get("details")
    if not isinstance(details, list):
        return specs

    canonical_details = [
        {
            **detail,
            "name": classify_gpu_model(detail.get("name"), detail.get("capacity")),
        }
        if isinstance(detail, dict) and detail.get("name")
        else detail
        for detail in details
    ]
    canonical_details = list_sxm_on_pcie_adapter_as_pcie(specs, canonical_details)
    if canonical_details == details:
        return specs

    return {**specs, "gpu": {**gpu, "details": canonical_details}}


def pods_rented_gpu_count(rented_data: RentedExecutorsResponse | None, executor_uuid: str) -> int | None:
    """GPUs the node's rented pods hold, or None when a pod does not report its count."""
    return rental_gpu_count(rented_data.executors.get(executor_uuid) if rented_data else None)


def rental_gpu_count(rented_executor: RentedExecutor | None) -> int | None:
    """GPUs one rental record's pods hold, or None when it has no pod or a pod does not report its count."""
    if not rented_executor or not rented_executor.pods:
        return None
    pod_gpu_counts: list[int | None] = [pod.gpu_count for pod in rented_executor.pods]
    if any(count is None or count <= 0 for count in pod_gpu_counts):
        return None
    return sum(pod_gpu_counts)


def rental_pay_flags(rented_data: RentedExecutorsResponse | None, executor_uuid, miner_hotkey: str) -> dict[str, Any]:
    """The pay flags one rental list gives a node. A result and a row credited in its place (DAH-7118) both read
    them here, so a credited row's flags come from the same list as its layout."""
    uuid = str(executor_uuid)
    if listed_under_another_miner(rented_data, uuid, miner_hotkey):
        # these entries are the other miner's node: this one gets the flags of a node on no list
        sent = rented_data.provider_discord_connected_executor_ids is not None  # not sent stays unknown
        rented_data = RentedExecutorsResponse(executors={}, provider_discord_connected_executor_ids=[] if sent else None)
    is_spot = bool(rented_data and executor_uuid in rented_data.spot_executor_ids)
    connected = rented_data.provider_discord_connected_executor_ids if rented_data else None
    is_on_spot_pay_list = bool(is_spot and executor_uuid in rented_data.provider_spot_executor_ids)
    executor_config = rented_data.executor_configs.get(uuid) if rented_data else None
    # the FLEX rule is the rental_price algorithm's; under another one the node stays the Spot node the lists make it
    is_flex = bool(
        executor_config and executor_config.tier == "flex" and settings.incentive.algorithm == "rental_price"
    )
    return {
        "is_spot": is_spot and not is_flex,
        "is_on_spot_pay_list": is_on_spot_pay_list and not is_flex,
        "is_flex": is_flex,
        "is_new_rentals_paused": bool(rented_data and executor_uuid in rented_data.new_rentals_paused_executor_ids),
        "is_in_maintenance": bool(rented_data and executor_uuid in rented_data.maintenance_executor_ids),
        "is_provider_email_held": bool(
            rented_data and executor_uuid in rented_data.provider_email_held_executor_ids
        ),
        "provider_discord_connected": connected is None or uuid in connected,
        "default_job_owner": rented_data.get_default_job_owner(executor_uuid) if rented_data else None,
        "has_lium_filler": bool(rented_data and rented_data.get_filler_containers(executor_uuid)),
        # DAH-7419: only the exact value the validator acts on counts; another, a null or a missing error_type does not
        "is_filler_low_output": bool(
            rented_data
            and any(filler.error_type == "low_output" for filler in rented_data.fillers_by_executor.get(uuid, []))
        ),
    }


class ResultHandler:
    """Handles post-pipeline result processing and persistence."""

    def __init__(self, redis_service: RedisService, dry_run: bool = False):
        """Initialize result handler with Redis service.

        Args:
            redis_service: Redis service for persisting verification data
            dry_run: If True, skip Redis writes
        """
        self.redis_service = redis_service
        self.dry_run = dry_run

    async def handle_result(
        self,
        context: Context,
        miner_info: MinerJobRequestPayload,
        executor_info: ExecutorSSHInfo,
        verified_job_info: dict,
        log_text: str,
        success: bool,
        validation_event: ValidationEvent | None = None,
        hold_reset: Callable[[dict], bool] | None = None,
    ) -> JobResult:
        """Handle task result by persisting verification data and building JobResult.

        Args:
            context: Final pipeline context containing all validation state
            miner_info: Miner job request payload
            executor_info: Executor SSH connection info
            verified_job_info: Previous verification job info from Redis
            log_text: Log message for this result
            success: Whether validation succeeded
            validation_event: Structured final validation outcome
            hold_reset: given a verified-job reset's clear_verified_job_info arguments, files it for the cycle end
                and returns True, or returns False and the reset is sent here (DAH-3405)

        Returns:
            JobResult containing all validation outcomes
        """
        # Log the result
        logger.info(
            _m(
                "Handle task result",
                extra={
                    "miner_hotkey": miner_info.miner_hotkey,
                    "executor_id": executor_info.uuid,
                    "success": success,
                    "score": context.score,
                    "job_score": context.job_score,
                    "job_batch_id": miner_info.job_batch_id,
                    # counted from the executor task's start, as the per-node task limit is
                    "pipeline_elapsed_s": round(time.monotonic() - context.started_at_monotonic, 1),
                },
            )
        )

        # DAH-3593: INFO either way. A failed run's verdict was already emitted by the pipeline
        # sink at its own level; this second copy carried the full what_we_saw JSON at WARNING,
        # 2,600 lines in two days. log_status still says "warning" to the backend.
        log_status = "info" if success else "warning"
        logger.info(log_text)

        # Persist verification data to Redis (unless in DRY_RUN mode)
        claim_lost = False
        if not self.dry_run:
            claim_lost = (
                await self._persist_verification_data(
                    miner_hotkey=miner_info.miner_hotkey,
                    executor_id=executor_info.uuid,
                    verified_job_info=verified_job_info,
                    context=context,
                    success=success,
                    hold_reset=hold_reset,
                )
                is True
            )
        else:
            logger.info("DRY_RUN: Skipping Redis persistence")
        # a set the anchor did not take (an identity check refused it, or the write lost the claim, a first anchor's
        # too): in every mode the specs are published as None, so the backend's GPU sync never takes the refused set.
        # The result's own spec stays the scrape, for scoring and the checks that read it.
        specs_withheld = (
            context.gpu_set_refused
            or claim_lost
            or (
                bool(context.gpu_reanchor)
                and not (context.gpu_reanchor_identity_cleared and context.gpu_reanchor_hardware_cleared)
            )
            # a first anchor: the anchor write's own test (an identity pass that read the cards, both verdicts positive);
            # a failed scrape lists no cards, so it has no set to hold back and its other fields (Spot) still publish
            or (
                bool(context.state.specs)
                and not context.gpu_reanchor
                and not ((verified_job_info or {}).get(GPU_ANCHOR_KEY) or "").strip()
                and not (
                    context.gpu_anchor_holders_seen is not None
                    and context.gpu_attestation_identity_passed
                    and context.hardware_identity_passed
                )
            )
        )
        if claim_lost and not settings.GPU_ATTESTATION_IDENTITY_ENFORCEMENT_ENABLED:
            # shadow: the anchor stayed on its old cards; the refusal is only logged
            logger.warning(
                _m(
                    "shadow, score not changed: GPU anchor claim lost, another node holds a card of this set",
                    extra={"miner_hotkey": miner_info.miner_hotkey, "executor_id": executor_info.uuid},
                )
            )
            claim_lost = False
        if claim_lost:
            # another node's anchor holds a card this cycle's set claimed: the set was not anchored, so it is not scored
            log_status = "warning"
            logger.warning(
                _m(
                    "GPU anchor claim lost: another node holds a card of this set, the result is scored 0",
                    extra={"miner_hotkey": miner_info.miner_hotkey, "executor_id": executor_info.uuid},
                )
            )

        if not self.dry_run and context.state.inspector_event:
            await self._publish_inspector_event(
                context.state.inspector_event,
                miner_info.miner_hotkey,
            )

        # Parse GPU model and count from gpu_model_count string
        gpu_model: Optional[str] = None
        gpu_count = 0
        gpu_model_count = context.state.gpu_model_count or ""

        if gpu_model_count and ":" in gpu_model_count:
            parts = gpu_model_count.split(":")
            gpu_model = parts[0]
            gpu_count = int(parts[1])
        # DAH-5088: the result is scored under its reference model's key (rate, base, caps, price
        # anchor, per-type pool); the card's own name stays in the published specs.
        gpu_details = context.state.gpu_details or []
        capacity_mb = gpu_details[0].get("capacity") if gpu_details else None
        gpu_model = reference_gpu_model(gpu_model, capacity_mb) or gpu_model

        rented_data = context.state.rented_data
        pay_flags = rental_pay_flags(rented_data, executor_info.uuid, miner_info.miner_hotkey)
        is_spot = pay_flags["is_spot"]
        filler_revenue_per_gpu_hour = (
            rented_data.get_filler_revenue_per_gpu_hour(
                BASE_GPU_MAP.get(gpu_model or ""),
                gpu_count,
                settings.get_filler_revenue_min_gpu_hours(is_spot),
            )
            if rented_data
            else None
        )
        filler_revenue_per_gpu_hour_at_spot_sample = (
            rented_data.get_filler_revenue_per_gpu_hour(
                BASE_GPU_MAP.get(gpu_model or ""),
                gpu_count,
                settings.get_filler_revenue_min_gpu_hours(is_spot=True),
            )
            if pay_flags["is_flex"]
            else None
        )
        filler_revenue_per_gpu_hour_at_secure_sample = (
            rented_data.get_filler_revenue_per_gpu_hour(
                BASE_GPU_MAP.get(gpu_model or ""),
                gpu_count,
                settings.get_filler_revenue_min_gpu_hours(is_spot=False),
            )
            if rented_data and is_spot
            else None
        )
        filler_revenue_usd_per_hour = (
            rented_data.get_filler_revenue_usd_per_hour(
                BASE_GPU_MAP.get(gpu_model or ""), settings.FILLER_REVENUE_MIN_GPU_HOURS
            )
            if rented_data
            else None
        )

        # add TDX attestation and spot tier to specs (propagated to compute-app
        # via MACHINE_SPEC_CHANNEL → executor.specs)
        specs = _canonicalize_published_gpu_names(
            {
                # only the validator's own link probes may write link measurements
                **{
                    key: value
                    for key, value in (context.state.specs or {}).items()
                    if key not in (ROCE_LINK_SPEC_KEY, EFA_LINK_SPEC_KEY)
                },
                "tdx_attestation_passed": context.tdx_attestation_passed,
                # the raw Spot list: FLEX pay does not change the tier the backend stores and shows
                "is_spot": bool(rented_data and executor_info.uuid in rented_data.spot_executor_ids),
            }
        )
        specs = self._specs_with_verifyx_ema_hold(context, specs, validation_event)
        # DAH-7387: here, not in a check, so a cycle that any check ended still sends it (the backend keeps only the
        # latest specs)
        for direction, key in SPECS_KEYS.items():
            specs[key] = await slow_download_mbps(
                self.redis_service, miner_info.miner_hotkey, executor_info.uuid, direction
            )
        # G1 — NVIDIA CC GPU attestation outcome. Only added when a verification
        # was actually performed (None → key omitted), mirroring gpu_metrics.
        # Rides executor.specs to the backend like tdx_attestation_passed.
        if context.gpu_attestation_passed is not None:
            specs["gpu_attestation_passed"] = context.gpu_attestation_passed
        # FP32 TFLOPS metrics (device-0 representative), captured by CapabilityCheck.
        # Only added when present; absent → fail-safe (TFLOPS disabled/failed). The
        # backend types this nested object as MachineSpecs.gpu_metrics.
        if context.state.gpu_metrics is not None:
            specs["gpu_metrics"] = context.state.gpu_metrics

        # DAH-2265 Plan 2: advisory cached-template signal — whether this executor has the
        # recommended default image pre-pulled (so DOCKER_PULL is a no-op for default-template
        # rentals). Captured by CachedTemplateVerificationCheck. Only published when measured
        # (None → skipped/fail-open, key omitted). Rides executor.specs like gpu_metrics; no
        # scoring impact.
        if context.state.recommended_image_cached is not None:
            specs["recommended_image_cached"] = context.state.recommended_image_cached

        # DAH-2265 digest: advisory digest-match for the recommended image. False = the node
        # holds STALE content under an unchanged tag (re-pull needed). Only published when
        # compared (None → not cached / no backend digest / unreadable, key omitted). Rides
        # executor.specs like recommended_image_cached; no scoring impact.
        if context.state.recommended_image_digest_match is not None:
            specs["recommended_image_digest_match"] = context.state.recommended_image_digest_match

        executor_image_report = (
            context.state.executor_image_report.as_dict()
            if context.state.executor_image_report
            else None
        )
        if executor_image_report is not None:
            specs["executor_image"] = executor_image_report

        # NVIDIA driver version string reported by NVML (e.g. "580.95.05"). Used by the
        # minimum-driver requirement gate.
        nvidia_driver_version = str(specs.get("gpu", {}).get("driver") or "")
        inspector_outcome = (
            context.state.inspector_event.get("outcome")
            if context.state.inspector_event
            else "SKIPPED"
        )

        # Build and return JobResult
        return JobResult(
            spec=specs,
            executor_info=executor_info,
            score=0.0 if claim_lost else context.score,
            job_score=0.0 if claim_lost else context.job_score,
            specs_withheld=specs_withheld,
            collateral_deposited=context.collateral_deposited,
            job_batch_id=miner_info.job_batch_id,
            log_status=log_status,
            log_text=str(log_text),
            validation_event=validation_event,
            gpu_model=gpu_model,
            gpu_count=gpu_count,
            sysbox_runtime=context.state.sysbox_runtime,
            nvidia_driver_version=nvidia_driver_version,
            supports_gpu_splitting=context.state.supports_gpu_splitting,
            gpu_splitting_min_count=context.state.gpu_splitting_min_count,
            ssh_pub_keys=context.ssh_pub_keys,
            is_rented=context.rented,
            rented_gpu_count=self._get_rented_gpu_count(context),
            rental_pod_ids=self._get_rental_pod_ids(context),
            **pay_flags,
            is_provider_banned=context.is_provider_banned,
            rental_created_at=self._get_rental_created_at(context),
            filler_revenue_per_gpu_hour=filler_revenue_per_gpu_hour,
            filler_revenue_per_gpu_hour_at_spot_sample=filler_revenue_per_gpu_hour_at_spot_sample,
            filler_revenue_per_gpu_hour_at_secure_sample=filler_revenue_per_gpu_hour_at_secure_sample,
            filler_revenue_usd_per_hour=filler_revenue_usd_per_hour,
            tdx_attestation_passed=context.tdx_attestation_passed,
            gpu_attestation_passed=context.gpu_attestation_passed,
            executor_image_report=executor_image_report,
            inspector_outcome=inspector_outcome,
            # DAH-3338: the whole list; MinerService.publish_machine_specs bounds the spec's copy
            # and cuts the PodStatesReport chunks.
            pod_states=list(context.state.pod_states) or None,
            host_runtime_fault=context.state.host_runtime_fault,
            kernel_gpu_uuids_read=context.state.kernel_gpu_uuids,
            sysbox_daemon_down=context.state.sysbox_daemon_down,
            rented_pod_faults=context.state.rented_pod_faults,
            rental_held_failures=list(context.state.rental_held_failures),
            idle_checks_passed=list(dict.fromkeys(context.idle_checks_passed)),
        )

    @staticmethod
    def _specs_with_verifyx_ema_hold(
        context: Context,
        specs: dict[str, Any],
        validation_event: ValidationEvent | None,
    ) -> dict[str, Any]:
        """``specs`` with the VerifyX EMA held when this cycle must not move it."""
        # The pipeline names the fatal check that ended the run in the last event's summary.
        failed_check_id = (
            validation_event.what_we_saw.get("steps_failed") if validation_event else None
        )
        ema_hold_reason = verifyx_ema_hold_reason(context, failed_check_id)
        if not ema_hold_reason:
            return specs
        held_specs = hold_verifyx_ema(context, specs)
        if held_specs.get("network") != specs.get("network"):
            logger.info(
                _m(
                    "VerifyX EMA held: this cycle's sample does not move it",
                    extra=get_extra_info(
                        {
                            "executor_id": context.executor.uuid,
                            "reason": ema_hold_reason,
                            "measured": specs.get("network"),
                            "published": held_specs.get("network"),
                        }
                    ),
                )
            )
        return held_specs

    @staticmethod
    def _get_rented_gpu_count(context: Context) -> int | None:
        """Total GPUs held by rented pods (DAH-2467), or None when unknown.

        None (not rented, no pod data, or a backend that doesn't report per-pod gpu_count yet)
        keeps today's whole-box rented scoring.
        """
        if not context.rented:
            return None
        return pods_rented_gpu_count(context.state.rented_data, context.executor.uuid)

    @staticmethod
    def _get_rental_pod_ids(context: Context) -> list[str] | None:
        """The snapshot's rental of this node as the verdict read it: [] idle, its pod ids rented, None when the two
        disagree or the rental lists no pod."""
        rental = rental_of_this_node(context)
        if not context.rented:
            return [] if rental is None else None
        if rental is None or not rental.pods:
            return None
        return sorted(str(pod.pod_id) for pod in rental.pods)

    @staticmethod
    def _get_rental_created_at(context: Context) -> datetime | None:
        rented_data = context.state.rented_data
        if not rented_data or not context.rented:
            return None
        rented_executor = rented_data.executors.get(context.executor.uuid)
        if not rented_executor or not rented_executor.pods:
            return None
        created_dates = [p.created_at for p in rented_executor.pods if p.created_at]
        return max(created_dates) if created_dates else None

    @staticmethod
    def _is_filler_low_output(context: Context, executor_info: ExecutorSSHInfo) -> bool:
        """The backend reports a problem on one of the node's filler entries (DAH-7419)."""
        return rental_pay_flags(context.state.rented_data, executor_info.uuid, context.miner_hotkey)[
            "is_filler_low_output"
        ]

    @staticmethod
    def _get_provider_discord_connected(context: Context) -> bool:
        return rental_pay_flags(context.state.rented_data, context.executor.uuid, context.miner_hotkey)[
            "provider_discord_connected"
        ]

    async def _persist_verification_data(
        self,
        miner_hotkey: str,
        executor_id: str,
        verified_job_info: dict,
        context: Context,
        success: bool,
        hold_reset: Callable[[dict], bool] | None = None,
    ) -> bool:
        """Persist verification data to Redis based on validation outcome; True when the write kept the old GPU anchor
        because another node holds a card of the set this cycle claimed (the claim was lost).

        Args:
            miner_hotkey: Miner's hotkey
            executor_id: Executor UUID
            verified_job_info: Previous verification info
            context: Pipeline context with verification state
            success: Whether validation succeeded
            hold_reset: see handle_result
        """
        # a full set of other cards becomes the anchor only once both identity checks passed it this cycle
        reanchor = (
            context.gpu_reanchor
            and context.gpu_reanchor_identity_cleared
            and context.gpu_reanchor_hardware_cleared
        )
        holders_seen = context.gpu_anchor_holders_seen
        lost = None
        if success:
            # On success, update verification data if we have GPU info
            gpu_model_count = context.state.gpu_model_count or ""
            gpu_uuids = context.state.gpu_uuids or ""

            if gpu_model_count and gpu_uuids:
                # a first anchor and a renewed hold need this cycle's identity pass (holders_seen) and both identity
                # verdicts positive: a rented cycle ends as a success after a refusal that is not fatal while rented
                seen = (
                    holders_seen
                    if context.gpu_attestation_identity_passed and context.hardware_identity_passed
                    else None
                )
                lost = await self.redis_service.set_verified_job_info(
                    miner_hotkey=miner_hotkey,
                    executor_id=executor_id,
                    # a full set of other cards: this cycle's set becomes the anchor
                    prev_info={**verified_job_info, GPU_ANCHOR_KEY: ""} if reanchor else verified_job_info,
                    success=True,
                    spec=gpu_model_count,
                    uuids=gpu_uuids if seen is not None else "",
                    holders_seen=seen,
                    attested=context.gpu_attested_identities,
                    claimed=context.gpu_claimed_identities,
                    pins=context.gpu_identity_pins if seen is not None else None,
                )
        else:
            # On failure, either clear or mark as failed
            if context.clear_verified_job_info:
                reason = self._resolve_clear_reason(context.clear_verified_job_reason)
                # DAH-2865: the address and cycle this check ran in, so the backend can drop a reset that arrives
                # after the provider moved the node to another address under the same id, however late it arrives
                evidence = {
                    **(context.clear_verified_job_evidence or {}),
                    "executor_ip": context.executor.address,
                    "executor_port": context.executor.port,
                    **({"job_batch_id": context.config.job_batch_id} if context.config.job_batch_id else {}),
                }
                reset = dict(
                    miner_hotkey=miner_hotkey,
                    executor_id=executor_id,
                    prev_info=verified_job_info,
                    reason=reason,
                    evidence=evidence,
                    unrented_only=context.clear_verified_job_unrented_only,
                    reanchor_uuids=(context.state.gpu_uuids or '') if reanchor else '',
                    respec=(context.state.gpu_model_count or '') if context.gpu_respec else '',
                    holders_seen=holders_seen,
                    attested=context.gpu_attested_identities,
                    claimed=context.gpu_claimed_identities,
                    # a re-anchor rechecks the binding pins its identity check read, as a passing write does
                    pins=context.gpu_identity_pins if reanchor else None,
                )
                if hold_reset is not None and hold_reset(reset):
                    return False
                lost = await self.redis_service.clear_verified_job_info(**reset)
            else:
                # a full set of other cards stays anchored when a later check failed, or it re-anchors every cycle
                reanchor_uuids = (context.state.gpu_uuids or '') if reanchor else ''
                lost = await self.redis_service.set_verified_job_info(
                    miner_hotkey=miner_hotkey,
                    executor_id=executor_id,
                    # a cleared anchor marks the re-anchor as this pass's own change (kept over a concurrent write)
                    prev_info={**verified_job_info, GPU_ANCHOR_KEY: ""} if reanchor_uuids else verified_job_info,
                    success=False,
                    uuids=reanchor_uuids,
                    holders_seen=holders_seen,
                    attested=context.gpu_attested_identities,
                    claimed=context.gpu_claimed_identities,
                    pins=context.gpu_identity_pins if reanchor_uuids else None,
                )
        return lost is True

    @staticmethod
    def _resolve_clear_reason(reason_value: Optional[str]) -> ResetVerifiedJobReason:
        """Resolve clear reason string to enum value.

        Args:
            reason_value: String representation of clear reason

        Returns:
            ResetVerifiedJobReason enum value
        """
        if not reason_value:
            return ResetVerifiedJobReason.DEFAULT

        try:
            return ResetVerifiedJobReason(reason_value)
        except ValueError:
            return ResetVerifiedJobReason.DEFAULT

    async def _publish_inspector_event(self, event: dict, miner_hotkey: str) -> None:
        # DAH-6478: capped here, before Redis; an oversized message drops the connector's whole subscription
        payload = fit_event_report({**event, "miner_hotkey": miner_hotkey})
        if payload is None:
            return
        try:
            await self.redis_service.publish(
                INSPECTOR_EVENT_CHANNEL,
                payload,
            )
        except Exception as e:
            logger.error(
                _m(
                    "Failed to publish inspector event",
                    extra=get_extra_info(
                        {
                            "miner_hotkey": miner_hotkey,
                            "executor_id": event.get("executor_id"),
                            "error": str(e),
                        }
                    ),
                ),
                exc_info=True,
            )
