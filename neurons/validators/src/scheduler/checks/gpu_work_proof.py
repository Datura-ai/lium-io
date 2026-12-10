from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from scheduler.checks.base import Check, CheckInput, Decision, Family, StartBlocker, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.commands.matmul import GpuWorkAnswer, GpuWorkProof, ProveGpuWork
from scheduler.commands.step_result import StepStatus
from scheduler.targets import Node
from services.matrix_validation_service import ValidationService


class GpuWorkProofReason(StrEnum):
    VERIFY_FAILED = "verify_failed"
    CUDA_NOT_READY = "cuda_not_ready"
    NO_CUDA_DEVICE = "no_cuda_device"
    VRAM_UNAVAILABLE = "vram_unavailable"
    TIMED_OUT = "timed_out"
    STEP_SKIPPED = "step_skipped"
    STEP_FAILED = "step_failed"
    NO_OUTPUT = "no_output"


FAILURE_REASON_BY_ANSWER: dict[GpuWorkAnswer, GpuWorkProofReason] = {
    GpuWorkAnswer.REJECTED: GpuWorkProofReason.VERIFY_FAILED,
    GpuWorkAnswer.CUDA_NOT_READY: GpuWorkProofReason.CUDA_NOT_READY,
    GpuWorkAnswer.NO_CUDA_DEVICE: GpuWorkProofReason.NO_CUDA_DEVICE,
}
UNKNOWN_REASON_BY_STEP_STATUS: dict[StepStatus, GpuWorkProofReason] = {
    StepStatus.TIMEOUT: GpuWorkProofReason.TIMED_OUT,
    StepStatus.SKIPPED: GpuWorkProofReason.STEP_SKIPPED,
    StepStatus.FAILED: GpuWorkProofReason.STEP_FAILED,
    StepStatus.OK: GpuWorkProofReason.NO_OUTPUT,
}


@dataclass(frozen=True)
class GpuWorkProofEvidence:
    step_status: StepStatus
    answer: GpuWorkAnswer
    seconds_waited: float
    error_message: str | None
    is_sealed: bool | None
    metrics: dict[str, Any] | None


class GpuWorkProofCheck(Check):
    name = "gpu_work_proof"
    family = Family.GPU
    target_kind = TargetKind.IDLE_NODE
    start_blockers = (
        StartBlocker.NO_TELEMETRY,
        StartBlocker.DOCKER_NOT_ANSWERING,
        StartBlocker.CONTAINER_JUST_STARTED,
        StartBlocker.PROBE_CONTAINER_RUNNING,
        StartBlocker.RENTAL_CONTAINER_PRESENT,
        StartBlocker.GPU_BUSY,
    )

    def __init__(self, *, validation_service: ValidationService) -> None:
        self.validation_service = validation_service

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [
            ReadMachineSpecs(),
            ProveGpuWork(
                executor_id=target.executor_id,
                miner_hotkey=target.miner_hotkey,
                validation_service=self.validation_service,
            ),
        ]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # the judged answer of an idle node to one matmul challenge
        gpu_work_proof: GpuWorkProof = check_input.readings[ProveGpuWork]
        evidence = GpuWorkProofEvidence(
            step_status=gpu_work_proof.step_status,
            answer=gpu_work_proof.answer,
            seconds_waited=gpu_work_proof.seconds_waited,
            error_message=gpu_work_proof.error_message,
            is_sealed=gpu_work_proof.is_sealed,
            metrics=gpu_work_proof.metrics,
        )
        if gpu_work_proof.answer is GpuWorkAnswer.CORRECT:
            return Decision(Verdict.OK, evidence=evidence)
        if gpu_work_proof.is_timed_out:
            return Decision(Verdict.UNKNOWN, reason=GpuWorkProofReason.TIMED_OUT, evidence=evidence)
        if gpu_work_proof.answer is GpuWorkAnswer.NOT_JUDGED:
            return Decision(
                Verdict.UNKNOWN, reason=UNKNOWN_REASON_BY_STEP_STATUS[gpu_work_proof.step_status], evidence=evidence
            )
        if gpu_work_proof.answer is GpuWorkAnswer.VRAM_UNAVAILABLE:
            return Decision(Verdict.UNKNOWN, reason=GpuWorkProofReason.VRAM_UNAVAILABLE, evidence=evidence)
        return Decision(Verdict.FAILED, reason=FAILURE_REASON_BY_ANSWER[gpu_work_proof.answer], evidence=evidence)
