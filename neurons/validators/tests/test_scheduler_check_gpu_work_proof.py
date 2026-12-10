"""DAH-8032: the gpu_work_proof rule on the judged answer to the matmul challenge, and its registration."""

from unittest.mock import MagicMock

import pytest
import scheduler.construct as scheduler_construct
from core.config import settings
from scheduler.checks.base import Decision, Family, StartBlocker, TargetKind, Verdict
from scheduler.checks.gpu_work_proof import GpuWorkProofCheck, GpuWorkProofEvidence, GpuWorkProofReason
from scheduler.checks.verifyx import VerifyXCheck
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.commands.matmul import GpuWorkAnswer, GpuWorkProof, ProveGpuWork
from scheduler.commands.step_result import StepStatus
from scheduler.construct import construct_scheduler
from scheduler.core import Scheduler
from scheduler_factories import NODE, build_check_input


def build_gpu_work_proof(**changed_fields) -> GpuWorkProof:
    return GpuWorkProof(
        **{
            "step_status": StepStatus.OK,
            "answer": GpuWorkAnswer.CORRECT,
            "is_timed_out": False,
            "seconds_waited": 6.5,
            "is_sealed": True,
            "metrics": {"tflops": 42.0},
            **changed_fields,
        }
    )


def decide_on_gpu_work_proof(**changed_fields) -> Decision:
    readings = {ProveGpuWork: build_gpu_work_proof(**changed_fields)}
    return GpuWorkProofCheck(validation_service=MagicMock()).decide_verdict(build_check_input(readings))


def construct_scheduler_over_mocks() -> Scheduler:
    return construct_scheduler(
        backend_client=MagicMock(), miner_service=MagicMock(), subtensor_client=MagicMock(), keypair=MagicMock()
    )


def test_the_needed_commands_are_the_specs_and_the_challenge_built_from_them():
    # Arrange
    validation_service = MagicMock()

    # Act
    commands = GpuWorkProofCheck(validation_service=validation_service).get_needed_commands(NODE)

    # Assert
    assert commands == [
        ReadMachineSpecs(),
        ProveGpuWork(executor_id="executor-1", miner_hotkey="miner-hotkey", validation_service=validation_service),
    ]
    assert commands[1].validation_service is validation_service


def test_the_check_runs_on_idle_nodes_in_the_gpu_family_and_a_busy_card_blocks_its_start():
    # Arrange / Act
    check = GpuWorkProofCheck(validation_service=MagicMock())

    # Assert
    assert check.family is Family.GPU
    assert check.target_kind is TargetKind.IDLE_NODE
    assert set(check.start_blockers) == {
        StartBlocker.NO_TELEMETRY,
        StartBlocker.DOCKER_NOT_ANSWERING,
        StartBlocker.CONTAINER_JUST_STARTED,
        StartBlocker.PROBE_CONTAINER_RUNNING,
        StartBlocker.RENTAL_CONTAINER_PRESENT,
        StartBlocker.GPU_BUSY,
    }


def test_a_correct_answer_is_ok_with_the_figures_as_evidence():
    # Arrange / Act
    decision = decide_on_gpu_work_proof()

    # Assert
    assert decision == Decision(
        Verdict.OK,
        evidence=GpuWorkProofEvidence(
            step_status=StepStatus.OK,
            answer=GpuWorkAnswer.CORRECT,
            seconds_waited=6.5,
            error_message=None,
            is_sealed=True,
            metrics={"tflops": 42.0},
        ),
    )


@pytest.mark.parametrize(
    ("answer", "expected_reason"),
    [
        (GpuWorkAnswer.REJECTED, GpuWorkProofReason.VERIFY_FAILED),
        (GpuWorkAnswer.CUDA_NOT_READY, GpuWorkProofReason.CUDA_NOT_READY),
        (GpuWorkAnswer.NO_CUDA_DEVICE, GpuWorkProofReason.NO_CUDA_DEVICE),
    ],
)
def test_an_answer_judged_wrong_fails_with_its_reason(answer, expected_reason):
    # Arrange / Act
    decision = decide_on_gpu_work_proof(answer=answer, error_message="UUID mismatch", metrics=None)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == expected_reason
    assert decision.evidence.error_message == "UUID mismatch"


def test_an_answer_of_a_card_without_free_memory_is_unknown():
    # Arrange / Act
    decision = decide_on_gpu_work_proof(answer=GpuWorkAnswer.VRAM_UNAVAILABLE, metrics=None)

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason == GpuWorkProofReason.VRAM_UNAVAILABLE


@pytest.mark.parametrize(
    ("step_status", "expected_reason"),
    [
        (StepStatus.TIMEOUT, GpuWorkProofReason.TIMED_OUT),
        (StepStatus.SKIPPED, GpuWorkProofReason.STEP_SKIPPED),
        (StepStatus.FAILED, GpuWorkProofReason.STEP_FAILED),
        (StepStatus.OK, GpuWorkProofReason.NO_OUTPUT),
    ],
)
def test_a_step_that_was_not_judged_is_unknown_with_the_reason_of_its_status(step_status, expected_reason):
    # Arrange / Act
    decision = decide_on_gpu_work_proof(
        step_status=step_status, answer=GpuWorkAnswer.NOT_JUDGED, is_sealed=None, metrics=None
    )

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason == expected_reason


def test_an_answer_the_validator_waited_too_long_for_is_unknown_as_timed_out():
    # Arrange / Act
    decision = decide_on_gpu_work_proof(
        answer=GpuWorkAnswer.NOT_JUDGED, is_timed_out=True, is_sealed=None, metrics=None
    )

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason == GpuWorkProofReason.TIMED_OUT


def test_the_constructed_scheduler_has_no_gpu_family_checks_by_default():
    # Arrange / Act
    scheduler = construct_scheduler_over_mocks()

    # Assert
    assert settings.SCHEDULER_GPU_CHECKS_ENABLED is False
    assert Family.GPU not in scheduler.checks_by_family


def test_the_constructed_scheduler_runs_both_gpu_checks_at_the_gpu_period_with_the_setting_on(monkeypatch):
    # Arrange
    monkeypatch.setattr(settings, "SCHEDULER_GPU_CHECKS_ENABLED", True)
    validation_service = MagicMock()
    verifyx_validation_service = MagicMock()
    monkeypatch.setattr(scheduler_construct, "ValidationService", lambda: validation_service)
    monkeypatch.setattr(scheduler_construct, "VerifyXValidationService", lambda: verifyx_validation_service)

    # Act
    scheduler = construct_scheduler_over_mocks()

    # Assert
    gpu_work_proof_check, verifyx_check = scheduler.checks_by_family[Family.GPU]
    assert isinstance(gpu_work_proof_check, GpuWorkProofCheck)
    assert gpu_work_proof_check.validation_service is validation_service
    assert isinstance(verifyx_check, VerifyXCheck)
    assert verifyx_check.verifyx_validation_service is verifyx_validation_service
    assert scheduler.period_seconds_by_family[Family.GPU] == settings.SCHEDULER_GPU_PERIOD_SECONDS
    assert settings.SCHEDULER_GPU_PERIOD_SECONDS == 900
