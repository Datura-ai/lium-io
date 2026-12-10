from dataclasses import dataclass, field
from typing import Any, ClassVar

from scheduler.commands.base import ChallengeCommand, Command, NodeCommand, OpenChallenge
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.commands.step_result import StepResultReading, StepStatus
from services.verifyx_validation_service import (
    VERIFYX_COMMAND_TIMEOUT_SECONDS,
    SSHCapture,
    VerifyXChallenge,
    VerifyXFailureClass,
    VerifyXValidationService,
)


@dataclass(frozen=True)
class RunVerifyX(NodeCommand):
    # runs on the node through liumd: the VerifyX step of `liumd run`
    active_worker_seconds = VERIFYX_COMMAND_TIMEOUT_SECONDS
    name: ClassVar[str] = "run_verifyx/1"
    reading_type: ClassVar[type] = StepResultReading
    seed: int
    cipher_text: str


@dataclass(frozen=True)
class VerifyXProof:
    step_status: StepStatus
    is_judged: bool    # False when the step gave nothing to judge, or gave it too late
    is_timed_out: bool
    seconds_waited: float    # the validator's clock around the request
    # the service's judged figures of the answer (`VerifyXResponse.data`); None when it judged none
    judged_figures: dict[str, Any] | None = None
    failure_class: VerifyXFailureClass | None = None    # how the service classed an answer it judged no figures from
    error_message: str | None = None    # the node's step error, or the service's
    node_library_sha256: str | None = None
    expected_library_sha256: str | None = None


class OpenVerifyXChallenge(OpenChallenge):
    def __init__(
        self,
        *,
        verifyx_validation_service: VerifyXValidationService,
        verifyx_challenge: VerifyXChallenge,
        default_extra: dict[str, Any],
    ) -> None:
        self.verifyx_validation_service = verifyx_validation_service
        self.verifyx_challenge = verifyx_challenge
        self.default_extra = default_extra
        self.node_command = RunVerifyX(seed=verifyx_challenge.seed, cipher_text=verifyx_challenge.cipher_text)

    def judge_answer(self, node_answer: StepResultReading, seconds_waited: float) -> VerifyXProof:
        # the step's output, judged by the wave's one function; a step without output or past the wave's cap is not
        is_timed_out = node_answer.status is StepStatus.TIMEOUT or seconds_waited > VERIFYX_COMMAND_TIMEOUT_SECONDS
        if node_answer.status is not StepStatus.OK or node_answer.stdout is None or is_timed_out:
            return VerifyXProof(
                step_status=node_answer.status,
                is_judged=False,
                is_timed_out=is_timed_out,
                seconds_waited=seconds_waited,
                error_message=node_answer.error,
            )
        judged_response = self.verifyx_validation_service.evaluate_verifyx_capture(
            self.verifyx_challenge,
            SSHCapture(stdout=node_answer.stdout, stderr=node_answer.stderr_tail, exit_status=node_answer.exit_status),
            self.default_extra,
            record_tally=False,
        )
        failure_class = (judged_response.diagnostics or {}).get("failure_class")
        return VerifyXProof(
            step_status=node_answer.status,
            is_judged=True,
            is_timed_out=False,
            seconds_waited=seconds_waited,
            judged_figures=judged_response.data,
            failure_class=VerifyXFailureClass(failure_class) if failure_class else None,
            error_message=judged_response.error,
            node_library_sha256=(node_answer.data or {}).get("lib_sha256"),
            expected_library_sha256=self.verifyx_challenge.expected_lib_sha256,
        )

    def close(self) -> None:
        # the challenge's native object is freed with the challenge itself
        pass


@dataclass(frozen=True)
class ProveHostResources(ChallengeCommand):
    executor_id: str
    miner_hotkey: str
    verifyx_validation_service: VerifyXValidationService = field(compare=False, repr=False)

    def get_needed_node_commands(self) -> list[NodeCommand]:
        return [ReadMachineSpecs()]

    def open_challenge(self, readings_by_command: dict[Command, Any]) -> OpenVerifyXChallenge:
        # one VerifyX challenge for the cards the node's specs name, with the wave's scored settings
        machine_specs: MachineSpecsReading = readings_by_command[ReadMachineSpecs()]
        default_extra = {"executor_uuid": self.executor_id, "miner_hotkey": self.miner_hotkey}
        return OpenVerifyXChallenge(
            verifyx_validation_service=self.verifyx_validation_service,
            verifyx_challenge=self.verifyx_validation_service.prepare_verifyx_challenge(
                machine_specs.specs, default_extra
            ),
            default_extra=default_extra,
        )
