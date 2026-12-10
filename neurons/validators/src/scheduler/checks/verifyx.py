from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

from protocol.vc_protocol.compute_requests import NetworkEMA

from scheduler.checks.base import (
    CONTAINER_PROBE_START_BLOCKERS,
    Check,
    CheckInput,
    Decision,
    Family,
    StartBlocker,
    TargetKind,
    Verdict,
)
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.commands.step_result import StepStatus
from scheduler.commands.verifyx import ProveHostResources, VerifyXProof
from scheduler.targets import Node
from services.task.checks.verifyx import (
    MIN_VERIFYX_EMA_DOWNLOAD_SPEED_MBPS,
    gated_download_ema,
    gated_upload_ema,
    verifyx_resource_specs,
    verifyx_verdict,
)
from services.verifyx_validation_service import VerifyXFailureClass, VerifyXValidationService, _is_speed_reading


class VerifyXReason(StrEnum):
    VERIFY_FAILED = "verify_failed"
    EXECUTOR_CRASH = "executor_crash"
    EMPTY_RESPONSE = "empty_response"
    CIPHER_REJECTED = "cipher_rejected"
    NETWORK_SPEED_TOO_SLOW = "network_speed_too_slow"
    COLD_SAMPLE = "cold_sample"
    TIMED_OUT = "timed_out"
    STEP_SKIPPED = "step_skipped"
    STEP_FAILED = "step_failed"
    NO_OUTPUT = "no_output"


FAILURE_REASON_BY_FAILURE_CLASS: dict[VerifyXFailureClass | None, VerifyXReason] = {
    VerifyXFailureClass.EXECUTOR_CRASH: VerifyXReason.EXECUTOR_CRASH,
    VerifyXFailureClass.EMPTY_RESPONSE: VerifyXReason.EMPTY_RESPONSE,
    VerifyXFailureClass.CIPHER_REJECTED: VerifyXReason.CIPHER_REJECTED,
}
UNKNOWN_REASON_BY_STEP_STATUS: dict[StepStatus, VerifyXReason] = {
    StepStatus.TIMEOUT: VerifyXReason.TIMED_OUT,
    StepStatus.SKIPPED: VerifyXReason.STEP_SKIPPED,
    StepStatus.FAILED: VerifyXReason.STEP_FAILED,
    StepStatus.OK: VerifyXReason.NO_OUTPUT,
}


@dataclass(frozen=True)
class VerifyXMemory:
    # the averages of the node's last ok decision, as the wave reads them back from the backend
    ema_verifyx_download_speed: float | None = None
    ema_verifyx_upload_speed: float | None = None
    is_cold_sample_taken: bool = False    # a never-measured node's first download sample was already set aside


@dataclass(frozen=True)
class VerifyXEvidence:
    step_status: StepStatus
    seconds_waited: float
    failure_class: VerifyXFailureClass | None
    error_message: str | None
    download_speed: Any    # as the node's answer carried it, a malformed reading included
    upload_speed: Any
    ema_verifyx_download_speed: float | None    # what the gate read
    ema_verifyx_upload_speed: float | None
    node_library_sha256: str | None
    expected_library_sha256: str | None


def is_download_sample_below_gate(network_figures: dict[str, Any]) -> bool:
    # the wave's `_is_cold_sample_below_gate`, for the one sample of a node whose probe otherwise passed
    download_speed = network_figures.get("download_speed")
    return not _is_speed_reading(download_speed) or download_speed < MIN_VERIFYX_EMA_DOWNLOAD_SPEED_MBPS


class VerifyXCheck(Check):
    name = "verifyx"
    family = Family.GPU
    target_kind = TargetKind.IDLE_NODE
    memory_type = VerifyXMemory
    start_blockers = (*CONTAINER_PROBE_START_BLOCKERS, StartBlocker.GPU_BUSY)

    def __init__(self, *, verifyx_validation_service: VerifyXValidationService) -> None:
        self.verifyx_validation_service = verifyx_validation_service

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [
            ReadMachineSpecs(),
            ProveHostResources(
                executor_id=target.executor_id,
                miner_hotkey=target.miner_hotkey,
                verifyx_validation_service=self.verifyx_validation_service,
            ),
        ]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # the judged VerifyX answer of an idle node, its network speeds averaged with the node's own past
        verifyx_proof: VerifyXProof = check_input.readings[ProveHostResources]
        memory: VerifyXMemory = check_input.memory or VerifyXMemory()
        previous_ema = NetworkEMA(
            ema_verifyx_download_speed=memory.ema_verifyx_download_speed,
            ema_verifyx_upload_speed=memory.ema_verifyx_upload_speed,
        )
        judged_figures = verifyx_proof.judged_figures
        network_figures: dict[str, Any] = (judged_figures or {}).get("network") or {}
        ema_verifyx_download_speed = gated_download_ema(network_figures, previous_ema) if judged_figures else None
        ema_verifyx_upload_speed = gated_upload_ema(network_figures, previous_ema) if judged_figures else None
        evidence = VerifyXEvidence(
            step_status=verifyx_proof.step_status,
            seconds_waited=verifyx_proof.seconds_waited,
            failure_class=verifyx_proof.failure_class,
            error_message=verifyx_proof.error_message,
            download_speed=network_figures.get("download_speed"),
            upload_speed=network_figures.get("upload_speed"),
            ema_verifyx_download_speed=ema_verifyx_download_speed,
            ema_verifyx_upload_speed=ema_verifyx_upload_speed,
            node_library_sha256=verifyx_proof.node_library_sha256,
            expected_library_sha256=verifyx_proof.expected_library_sha256,
        )
        if verifyx_proof.is_timed_out:
            return Decision(Verdict.UNKNOWN, reason=VerifyXReason.TIMED_OUT, next_memory=memory, evidence=evidence)
        if not verifyx_proof.is_judged:
            return Decision(
                Verdict.UNKNOWN,
                reason=UNKNOWN_REASON_BY_STEP_STATUS[verifyx_proof.step_status],
                next_memory=memory,
                evidence=evidence,
            )
        if not (judged_figures and judged_figures.get("success")):
            return Decision(
                Verdict.FAILED,
                reason=FAILURE_REASON_BY_FAILURE_CLASS.get(verifyx_proof.failure_class, VerifyXReason.VERIFY_FAILED),
                next_memory=memory,
                evidence=evidence,
            )

        is_never_measured = memory.ema_verifyx_download_speed is None
        if is_never_measured and not memory.is_cold_sample_taken and is_download_sample_below_gate(network_figures):
            # as the wave's cold-sample retry: the next sample decides
            return Decision(
                Verdict.UNKNOWN,
                reason=VerifyXReason.COLD_SAMPLE,
                next_memory=replace(memory, is_cold_sample_taken=True),
                evidence=evidence,
            )
        scraped_specs = check_input.readings[ReadMachineSpecs].specs
        resource_specs = verifyx_resource_specs(judged_figures, scraped_specs)
        # The wave selects alternate samples using cycle history when the external service limits a direction.
        measured_speeds = {}
        for direction, source_changed in (("download", "cloudflare_fallback"), ("upload", "cloudflare_upload_fallback")):
            speed = network_figures.get(f"{direction}_speed")
            if not network_figures.get(source_changed) and _is_speed_reading(speed):
                measured_speeds[f"verifyx_{direction}_speed"] = speed
        if measured_speeds:
            resource_specs["network"] = {**(scraped_specs.get("network") or {}), **measured_speeds}
        if not verifyx_verdict(judged_figures, previous_ema, first_pass=False):
            # the wave's backend keeps a node's averages only from a cycle that passed
            return Decision(
                Verdict.FAILED, reason=VerifyXReason.NETWORK_SPEED_TOO_SLOW, next_memory=memory, evidence=evidence,
                spec_values=resource_specs,
            )
        for direction, average in (("download", ema_verifyx_download_speed), ("upload", ema_verifyx_upload_speed)):
            if f"verifyx_{direction}_speed" in measured_speeds and average is not None:
                resource_specs["network"][f"ema_verifyx_{direction}_speed"] = average
        return Decision(
            Verdict.OK,
            next_memory=VerifyXMemory(
                ema_verifyx_download_speed=ema_verifyx_download_speed,
                ema_verifyx_upload_speed=ema_verifyx_upload_speed,
                is_cold_sample_taken=memory.is_cold_sample_taken,
            ),
            evidence=evidence,
            spec_values=resource_specs,
        )
