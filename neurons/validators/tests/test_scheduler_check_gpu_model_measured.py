"""DAH-8032: the gpu_model_measured rule on the figures the matmul challenges measured, with its memory."""

from dataclasses import replace
from unittest.mock import MagicMock

from daos.scheduler_check_state import dump_to_json_value
from pydantic import TypeAdapter
from scheduler.checks.base import Decision, Verdict
from scheduler.checks.gpu_model_measured import (
    GpuModelMeasuredCheck,
    GpuModelMeasuredFailure,
    GpuModelMeasuredMemory,
    GpuModelMeasuredUnknown,
)
from scheduler.checks.gpu_work_proof import GpuWorkProofCheck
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
from scheduler_factories import NODE, build_check_input
from services.task.checks.gpu_model_truth import expected_cc_and_sm, gpu_model_mismatch, not_measured
from test_scheduler_machine_specs import build_machine_specs_reading, build_raw_machine_specs

MACHINE_SPECS = build_machine_specs_reading(build_raw_machine_specs())
MODEL_COMPUTE_CAPABILITY, MODEL_SM_COUNT = expected_cc_and_sm(MACHINE_SPECS.gpu_model)
FIGURES_OF_THE_MODEL = {"cc": MODEL_COMPUTE_CAPABILITY, "sm_count": MODEL_SM_COUNT, "device": MACHINE_SPECS.gpu_model}
FIGURES_BELOW_THE_MODEL = {"cc": "6.1", "sm_count": 1, "device": "another card"}
NO_FIGURES = {"tflops": 42.0}
SECOND_CARD_BELOW_THE_MODEL = gpu_model_mismatch(MACHINE_SPECS.specs, FIGURES_BELOW_THE_MODEL, 1)


def decide_on_measured_figures(
    metrics_of_each_card: list[dict],
    *,
    memory: GpuModelMeasuredMemory | None = None,
    metrics_of_the_challenge_on_no_card: dict = FIGURES_OF_THE_MODEL,
    answer: GpuWorkAnswer = GpuWorkAnswer.CORRECT,
) -> Decision:
    every_card = EveryCardGpuWorkProof(
        run=EveryCardGpuWorkRun.JUDGED,
        seconds_waited=30.0,
        step_status=StepStatus.OK,
        card_proofs=tuple(
            CardGpuWorkProof(
                card_index=card_index, answer=CardGpuWorkAnswer.CORRECT, wave_reason="", is_sealed=True, metrics=metrics
            )
            for card_index, metrics in enumerate(metrics_of_each_card)
        ),
    )
    gpu_work_proof = GpuWorkProof(
        step_status=StepStatus.OK,
        answer=answer,
        is_timed_out=False,
        seconds_waited=6.5,
        is_sealed=True,
        metrics=metrics_of_the_challenge_on_no_card,
    )
    readings = {ReadMachineSpecs: MACHINE_SPECS, ProveGpuWorkOnEveryCard: every_card, ProveGpuWork: gpu_work_proof}
    check = GpuModelMeasuredCheck(validation_service=MagicMock())
    return check.decide_verdict(build_check_input(readings, memory=memory))


def test_the_check_asks_for_the_work_proofs_commands_and_starts_under_its_start_blockers():
    # Arrange
    validation_service = MagicMock()

    # Act
    check = GpuModelMeasuredCheck(validation_service=validation_service)

    # Assert
    work_proof_check = GpuWorkProofCheck(validation_service=validation_service)
    assert check.get_needed_commands(NODE) == work_proof_check.get_needed_commands(NODE)
    assert check.start_blockers == work_proof_check.start_blockers
    assert check.memory_type is GpuModelMeasuredMemory


def test_the_fixture_figures_are_the_ones_the_wave_judges_the_reported_model_by():
    # Arrange / Act
    mismatch_of_the_model_itself = gpu_model_mismatch(MACHINE_SPECS.specs, FIGURES_OF_THE_MODEL, 0)

    # Assert
    assert mismatch_of_the_model_itself is None
    assert SECOND_CARD_BELOW_THE_MODEL is not None


def test_every_card_measured_as_the_reported_model_is_ok_and_remembered_as_measured():
    # Arrange / Act
    decision = decide_on_measured_figures([FIGURES_OF_THE_MODEL, FIGURES_OF_THE_MODEL])

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.next_memory == GpuModelMeasuredMemory(mismatches=(), measured_ok_card_indexes=(0, 1))


def test_a_card_measured_below_the_reported_model_fails_and_is_stored():
    # Arrange / Act
    decision = decide_on_measured_figures([FIGURES_OF_THE_MODEL, FIGURES_BELOW_THE_MODEL])

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == GpuModelMeasuredFailure.BELOW_MODEL
    assert decision.evidence.mismatches == (SECOND_CARD_BELOW_THE_MODEL,)
    assert decision.next_memory == GpuModelMeasuredMemory(
        mismatches=(SECOND_CARD_BELOW_THE_MODEL,), measured_ok_card_indexes=(0,)
    )


def test_a_stored_mismatch_is_cleared_when_its_card_is_measured_as_the_model():
    # Arrange
    memory = GpuModelMeasuredMemory(mismatches=(SECOND_CARD_BELOW_THE_MODEL,), measured_ok_card_indexes=(0,))

    # Act
    decision = decide_on_measured_figures([FIGURES_OF_THE_MODEL, FIGURES_OF_THE_MODEL], memory=memory)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.next_memory == GpuModelMeasuredMemory(mismatches=(), measured_ok_card_indexes=(0, 1))


def test_a_stored_mismatch_stands_when_its_card_gave_no_figures():
    # Arrange
    memory = GpuModelMeasuredMemory(mismatches=(SECOND_CARD_BELOW_THE_MODEL,), measured_ok_card_indexes=(0,))

    # Act
    decision = decide_on_measured_figures([FIGURES_OF_THE_MODEL, NO_FIGURES], memory=memory)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.next_memory.mismatches == (SECOND_CARD_BELOW_THE_MODEL,)


def test_a_stored_mismatch_for_a_model_the_card_no_longer_reports_is_dropped():
    # Arrange
    mismatch_of_another_model = replace(SECOND_CARD_BELOW_THE_MODEL, reported_gpu_model="NVIDIA GeForce RTX 3090")
    memory = GpuModelMeasuredMemory(mismatches=(mismatch_of_another_model,))

    # Act
    decision = decide_on_measured_figures([FIGURES_OF_THE_MODEL, NO_FIGURES], memory=memory)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.next_memory.mismatches == ()


def test_the_first_card_without_figures_passes_once_after_a_measured_pass_and_is_not_measured_after_that():
    # Arrange
    memory_after_a_measured_pass = GpuModelMeasuredMemory(measured_ok_card_indexes=(0,))

    # Act
    first_decision = decide_on_measured_figures(
        [], memory=memory_after_a_measured_pass, metrics_of_the_challenge_on_no_card=NO_FIGURES
    )
    second_decision = decide_on_measured_figures(
        [], memory=first_decision.next_memory, metrics_of_the_challenge_on_no_card=NO_FIGURES
    )

    # Assert
    assert first_decision.verdict is Verdict.OK
    assert first_decision.next_memory == GpuModelMeasuredMemory()
    assert second_decision.verdict is Verdict.FAILED
    assert second_decision.reason == GpuModelMeasuredFailure.NOT_MEASURED
    assert second_decision.next_memory.mismatches == (not_measured(MACHINE_SPECS.specs, 0),)


def test_a_node_whose_gpu_work_is_not_proven_is_unknown_and_keeps_its_memory():
    # Arrange
    memory = GpuModelMeasuredMemory(mismatches=(SECOND_CARD_BELOW_THE_MODEL,), measured_ok_card_indexes=(0,))

    # Act
    decision = decide_on_measured_figures(
        [FIGURES_OF_THE_MODEL, FIGURES_OF_THE_MODEL], memory=memory, answer=GpuWorkAnswer.REJECTED
    )

    # Assert
    assert decision == Decision(
        Verdict.UNKNOWN, reason=GpuModelMeasuredUnknown.GPU_WORK_NOT_PROVEN, next_memory=memory
    )


def test_the_memory_is_read_back_from_the_table_as_it_was_saved():
    # Arrange
    memory = GpuModelMeasuredMemory(mismatches=(SECOND_CARD_BELOW_THE_MODEL,), measured_ok_card_indexes=(0,))

    # Act
    memory_read_back = TypeAdapter(GpuModelMeasuredCheck.memory_type).validate_python(dump_to_json_value(memory))

    # Assert
    assert memory_read_back == memory
