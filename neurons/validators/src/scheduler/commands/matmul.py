from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, ClassVar

from scheduler.commands.base import ChallengeCommand, Command, NodeCommand, OpenChallenge
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.commands.step_result import StepResultReading, StepStatus
from services.matrix_validation_service import (
    MATRIX_VERIFY_TIMEOUT_SECONDS,
    MatmulChallenge,
    ValidationResult,
    ValidationService,
)
from services.task.checks.capability import _failure_template
from services.task.messages import CapabilityMessages, MessageTemplate


@dataclass(frozen=True)
class RunMatmul(NodeCommand):
    # runs on the node through liumd: the matmul step of `liumd run`, one challenge on no particular card
    name: ClassVar[str] = "run_matmul/1"
    reading_type: ClassVar[type] = StepResultReading
    dim_n: int
    dim_k: int
    seed: int
    cipher_text: str


class GpuWorkAnswer(StrEnum):
    # how the wave's own functions class the node's answer to the challenge
    NOT_JUDGED = "not_judged"    # the step gave nothing to judge, or gave it too late
    CORRECT = "correct"
    REJECTED = "rejected"
    CUDA_NOT_READY = "cuda_not_ready"
    NO_CUDA_DEVICE = "no_cuda_device"
    VRAM_UNAVAILABLE = "vram_unavailable"


GPU_WORK_ANSWER_BY_WAVE_FAILURE: dict[MessageTemplate, GpuWorkAnswer] = {
    CapabilityMessages.VERIFY_FAILED: GpuWorkAnswer.REJECTED,
    CapabilityMessages.VERIFY_FAILED_CUDA_NOT_READY: GpuWorkAnswer.CUDA_NOT_READY,
    CapabilityMessages.VERIFY_FAILED_NO_CUDA_DEVICE: GpuWorkAnswer.NO_CUDA_DEVICE,
    CapabilityMessages.VERIFY_FAILED_VRAM_UNAVAILABLE: GpuWorkAnswer.VRAM_UNAVAILABLE,
}


@dataclass(frozen=True)
class GpuWorkProof:
    step_status: StepStatus
    answer: GpuWorkAnswer
    is_timed_out: bool
    seconds_waited: float    # the validator's clock around the request
    error_message: str | None = None    # the node's step error, or why the answer was not accepted
    is_sealed: bool | None = None    # None when no answer was judged
    metrics: dict[str, Any] | None = None


def get_gpu_work_answer(judged_result: ValidationResult) -> GpuWorkAnswer:
    if judged_result.success:
        return GpuWorkAnswer.CORRECT
    return GPU_WORK_ANSWER_BY_WAVE_FAILURE[_failure_template(judged_result)]


class OpenGpuWorkChallenge(OpenChallenge):
    def __init__(self, *, validation_service: ValidationService, matmul_challenge: MatmulChallenge) -> None:
        self.validation_service = validation_service
        self.matmul_challenge = matmul_challenge
        self.node_command = RunMatmul(
            dim_n=matmul_challenge.params.dim_n,
            dim_k=matmul_challenge.params.dim_k,
            seed=matmul_challenge.params.seed,
            cipher_text=matmul_challenge.params.cipher_text,
        )

    def judge_answer(self, node_answer: StepResultReading, seconds_waited: float) -> GpuWorkProof:
        # the step's output, judged by the wave's one function; a step without output or past the wave's cap is not
        is_timed_out = node_answer.status is StepStatus.TIMEOUT or seconds_waited > MATRIX_VERIFY_TIMEOUT_SECONDS
        if node_answer.status is not StepStatus.OK or node_answer.stdout is None or is_timed_out:
            return GpuWorkProof(
                step_status=node_answer.status,
                answer=GpuWorkAnswer.NOT_JUDGED,
                is_timed_out=is_timed_out,
                seconds_waited=seconds_waited,
                error_message=node_answer.error,
            )
        judged_result = self.validation_service.evaluate_matmul_output(
            self.matmul_challenge, stdout=node_answer.stdout, stderr=node_answer.stderr_tail or ""
        )
        return GpuWorkProof(
            step_status=node_answer.status,
            answer=get_gpu_work_answer(judged_result),
            is_timed_out=False,
            seconds_waited=seconds_waited,
            error_message=judged_result.error_message or None,
            is_sealed=judged_result.sealed,
            metrics=judged_result.metrics,
        )

    def close(self) -> None:
        self.matmul_challenge.close()


@dataclass(frozen=True)
class ProveGpuWork(ChallengeCommand):
    executor_id: str
    miner_hotkey: str
    validation_service: ValidationService = field(compare=False, repr=False)

    def get_needed_node_commands(self) -> list[NodeCommand]:
        return [ReadMachineSpecs()]

    def open_challenge(self, readings_by_command: dict[Command, Any]) -> OpenGpuWorkChallenge:
        # one challenge sized and sealed for the cards the node's specs name, as the wave builds it
        machine_specs: MachineSpecsReading = readings_by_command[ReadMachineSpecs()]
        matmul_challenge = self.validation_service.prepare_matmul_challenge(
            machine_specs.specs, {"executor_uuid": self.executor_id, "miner_hotkey": self.miner_hotkey}
        )
        if not matmul_challenge.params.cipher_text:
            # the validator's own library failed: there is nothing to send
            matmul_challenge.close()
            raise RuntimeError("matmul cipher text is empty")
        return OpenGpuWorkChallenge(validation_service=self.validation_service, matmul_challenge=matmul_challenge)
