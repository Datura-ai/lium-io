"""DAH-8032: the gpu_work_proof rule on the judged answer to the matmul challenge, and its registration."""

from unittest.mock import MagicMock

import pytest
import scheduler.construct as scheduler_construct
from core.config import settings
from scheduler.checks.base import Decision, Family, StartBlocker, TargetKind, Verdict
from scheduler.checks.gpu_model_measured import GpuModelMeasuredCheck
from scheduler.checks.gpu_work_proof import GpuWorkProofCheck, GpuWorkProofEvidence, GpuWorkProofReason
from scheduler.checks.verifyx import VerifyXCheck
from scheduler.commands.base import NodeCommand
from scheduler.commands.port_probe import StartPortProbe
from scheduler.due_checks import get_commands_from_checks, get_due_checks
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.commands.matmul import (
    CardGpuWorkAnswer,
    CardGpuWorkProof,
    EveryCardGpuWorkProof,
    EveryCardGpuWorkRun,
    GpuWorkAnswer,
    GpuWorkProof,
    ProveGpuWork,
    ProveGpuWorkOnEveryCard,
)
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


ONE_CARD_NODE_NEEDS_NO_CARD_CHALLENGE = EveryCardGpuWorkProof(run=EveryCardGpuWorkRun.NOT_NEEDED, seconds_waited=0.0)


def build_every_card_proof(card_answers: list[CardGpuWorkAnswer], **changed_fields) -> EveryCardGpuWorkProof:
    # the judged cards of a node; the wave's judge fails the node unless every card is correct
    return EveryCardGpuWorkProof(
        **{
            "run": EveryCardGpuWorkRun.JUDGED,
            "seconds_waited": 30.0,
            "step_status": StepStatus.OK,
            "fails_the_node": set(card_answers) != {CardGpuWorkAnswer.CORRECT},
            "card_proofs": tuple(
                CardGpuWorkProof(card_index=card_index, answer=card_answer, wave_reason="")
                for card_index, card_answer in enumerate(card_answers)
            ),
            **changed_fields,
        }
    )


def decide_on_gpu_work_proof(
    every_card: EveryCardGpuWorkProof = ONE_CARD_NODE_NEEDS_NO_CARD_CHALLENGE, **changed_fields
) -> Decision:
    readings = {ProveGpuWorkOnEveryCard: every_card, ProveGpuWork: build_gpu_work_proof(**changed_fields)}
    return GpuWorkProofCheck(validation_service=MagicMock()).decide_verdict(build_check_input(readings))


def construct_scheduler_over_mocks() -> Scheduler:
    return construct_scheduler(
        backend_client=MagicMock(), miner_service=MagicMock(), subtensor_client=MagicMock(), keypair=MagicMock()
    )


def test_the_needed_commands_are_the_specs_the_cards_challenges_and_then_the_challenge_on_no_card():
    # Arrange
    validation_service = MagicMock()

    # Act
    commands = GpuWorkProofCheck(validation_service=validation_service).get_needed_commands(NODE)

    # Assert
    assert commands == [
        ReadMachineSpecs(),
        ProveGpuWorkOnEveryCard(
            executor_id="executor-1", miner_hotkey="miner-hotkey", validation_service=validation_service
        ),
        ProveGpuWork(executor_id="executor-1", miner_hotkey="miner-hotkey", validation_service=validation_service),
    ]
    assert commands[1].validation_service is validation_service
    assert commands[2].validation_service is validation_service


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
        spec_values={"gpu_metrics": {"tflops": 42.0}},
        evidence=GpuWorkProofEvidence(
            step_status=StepStatus.OK,
            answer=GpuWorkAnswer.CORRECT,
            seconds_waited=6.5,
            error_message=None,
            is_sealed=True,
            metrics={"tflops": 42.0},
            every_card=ONE_CARD_NODE_NEEDS_NO_CARD_CHALLENGE,
        ),
    )


def test_correct_work_without_metrics_leaves_the_field_absent():
    decision = decide_on_gpu_work_proof(metrics=None)

    assert decision.verdict is Verdict.OK
    assert decision.spec_values is None


def test_every_card_correct_and_the_challenge_on_no_card_correct_is_ok():
    # Arrange
    every_card = build_every_card_proof([CardGpuWorkAnswer.CORRECT, CardGpuWorkAnswer.CORRECT])

    # Act
    decision = decide_on_gpu_work_proof(every_card)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.every_card is every_card


@pytest.mark.parametrize(
    ("card_answers", "expected_verdict", "expected_reason"),
    [
        (
            [CardGpuWorkAnswer.CORRECT, CardGpuWorkAnswer.REFUSED],
            Verdict.FAILED,
            GpuWorkProofReason.CARD_VERIFY_FAILED,
        ),
        (
            [CardGpuWorkAnswer.REFUSED, CardGpuWorkAnswer.VRAM_BUSY, CardGpuWorkAnswer.NOT_JUDGED],
            Verdict.FAILED,
            GpuWorkProofReason.CARD_VERIFY_FAILED,
        ),
        (
            [CardGpuWorkAnswer.CORRECT, CardGpuWorkAnswer.VRAM_BUSY, CardGpuWorkAnswer.NOT_JUDGED],
            Verdict.UNKNOWN,
            GpuWorkProofReason.CARD_VRAM_UNAVAILABLE,
        ),
        (
            [CardGpuWorkAnswer.CORRECT, CardGpuWorkAnswer.NOT_JUDGED],
            Verdict.UNKNOWN,
            GpuWorkProofReason.CARD_NOT_JUDGED,
        ),
    ],
)
def test_a_card_without_a_correct_answer_decides_before_the_challenge_on_no_card(
    card_answers, expected_verdict, expected_reason
):
    # Arrange
    every_card = build_every_card_proof(card_answers)

    # Act
    decision = decide_on_gpu_work_proof(every_card)

    # Assert
    assert decision.verdict is expected_verdict
    assert decision.reason == expected_reason


def test_correct_cards_over_the_waves_wall_clock_fail():
    # Arrange
    every_card = build_every_card_proof(
        [CardGpuWorkAnswer.CORRECT, CardGpuWorkAnswer.CORRECT], fails_the_node=True, is_over_wall_clock=True
    )

    # Act
    decision = decide_on_gpu_work_proof(every_card)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == GpuWorkProofReason.CARDS_OVER_WALL_CLOCK


def test_a_refused_card_the_wave_does_not_enforce_leaves_the_verdict_to_the_challenge_on_no_card():
    # Arrange
    every_card = build_every_card_proof([CardGpuWorkAnswer.CORRECT, CardGpuWorkAnswer.REFUSED], fails_the_node=False)

    # Act
    decision = decide_on_gpu_work_proof(every_card)

    # Assert
    assert decision.verdict is Verdict.OK


def test_cards_that_passed_do_not_cover_a_rejected_answer_to_the_challenge_on_no_card():
    # Arrange
    every_card = build_every_card_proof([CardGpuWorkAnswer.CORRECT, CardGpuWorkAnswer.CORRECT])

    # Act
    decision = decide_on_gpu_work_proof(every_card, answer=GpuWorkAnswer.REJECTED, metrics=None)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == GpuWorkProofReason.VERIFY_FAILED


def test_cards_no_challenge_could_be_built_for_are_unknown():
    # Arrange
    every_card = EveryCardGpuWorkProof(run=EveryCardGpuWorkRun.NOT_PROBED, seconds_waited=0.0)

    # Act
    decision = decide_on_gpu_work_proof(every_card)

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason == GpuWorkProofReason.CARDS_NOT_PROBED


@pytest.mark.parametrize(
    ("step_status", "expected_reason"),
    [
        (StepStatus.TIMEOUT, GpuWorkProofReason.TIMED_OUT),
        (StepStatus.SKIPPED, GpuWorkProofReason.STEP_SKIPPED),
        (StepStatus.FAILED, GpuWorkProofReason.STEP_FAILED),
        (StepStatus.OK, GpuWorkProofReason.NO_OUTPUT),
    ],
)
def test_a_cards_step_that_gave_no_cards_run_is_unknown_with_the_reason_of_its_status(step_status, expected_reason):
    # Arrange
    every_card = EveryCardGpuWorkProof(
        run=EveryCardGpuWorkRun.NOT_ANSWERED, seconds_waited=2.0, step_status=step_status
    )

    # Act
    decision = decide_on_gpu_work_proof(every_card)

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason == expected_reason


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
    assert Family.GPU not in {check.family for check in scheduler.checks}


@pytest.mark.parametrize("comparison", [False, True])
def test_the_constructed_scheduler_runs_the_gpu_checks_at_the_gpu_period_with_the_setting_on(monkeypatch, comparison):
    # Arrange
    monkeypatch.setattr(settings, "SCHEDULER_GPU_CHECKS_ENABLED", True)
    monkeypatch.setattr(settings, "VALIDATION_COMPARISON_ENABLED", comparison)
    validation_service = MagicMock()
    verifyx_validation_service = MagicMock()
    monkeypatch.setattr(scheduler_construct, "ValidationService", lambda: validation_service)
    monkeypatch.setattr(scheduler_construct, "VerifyXValidationService", lambda: verifyx_validation_service)

    # Act
    scheduler = construct_scheduler_over_mocks()

    # Assert
    registry_pull, = [check for check in scheduler.checks if check.name == "registry_pull"]
    assert registry_pull.target_kind is TargetKind.IDLE_NODE
    gpu_checks = [check for check in scheduler.checks if check.family is Family.GPU]
    assert all(check.target_kind is TargetKind.IDLE_NODE for check in gpu_checks)
    disk_pressure, = [check for check in scheduler.checks if check.name == "disk_pressure"]
    assert disk_pressure.target_kind is (TargetKind.IDLE_NODE if comparison else TargetKind.NODE)
    gpu_work_proof_check, gpu_model_measured_check, verifyx_check = gpu_checks[:3]
    assert isinstance(gpu_work_proof_check, GpuWorkProofCheck)
    assert gpu_work_proof_check.validation_service is validation_service
    assert isinstance(gpu_model_measured_check, GpuModelMeasuredCheck)
    assert gpu_model_measured_check.validation_service is validation_service
    assert isinstance(verifyx_check, VerifyXCheck)
    assert verifyx_check.verifyx_validation_service is verifyx_validation_service
    assert scheduler.period_seconds_by_family[Family.GPU] == settings.SCHEDULER_GPU_PERIOD_SECONDS
    assert settings.SCHEDULER_GPU_PERIOD_SECONDS == 900


def test_shadow_pass_starts_short_lived_listeners_last_in_the_node_batch(monkeypatch):
    monkeypatch.setattr(settings, "VALIDATION_COMPARISON_ENABLED", True)
    monkeypatch.setattr(settings, "SCHEDULER_GPU_CHECKS_ENABLED", True)
    monkeypatch.setattr(scheduler_construct, "ValidationService", MagicMock())
    monkeypatch.setattr(scheduler_construct, "VerifyXValidationService", MagicMock())
    scheduler = construct_scheduler_over_mocks()

    due = get_due_checks(scheduler.checks, NODE, {}, due_before=100)
    node_commands = [command for command in get_commands_from_checks(due) if isinstance(command, NodeCommand)]

    assert isinstance(node_commands[-1], StartPortProbe)
