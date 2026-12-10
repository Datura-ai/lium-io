"""DAH-8032: the gpu_vram rule on the machine specs reading."""

from scheduler.checks.base import Decision, Verdict
from scheduler.checks.gpu_vram import GpuVramCheck, GpuVramEvidence, GpuVramFailure
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler_factories import build_check_input
from test_scheduler_machine_specs import build_machine_specs_reading, build_raw_machine_specs


def decide_on_document(raw_document: dict) -> Decision:
    readings = {ReadMachineSpecs: build_machine_specs_reading(raw_document)}
    return GpuVramCheck().decide_verdict(build_check_input(readings))


def test_a_model_with_its_own_vram_is_ok():
    # Arrange
    raw_document = build_raw_machine_specs()

    # Act
    decision = decide_on_document(raw_document)

    # Assert
    assert decision == Decision(
        Verdict.OK, evidence=GpuVramEvidence(gpu_model="NVIDIA H100 80GB HBM3", gpu_capacity_mb=81559)
    )


def test_a_model_with_another_models_vram_fails():
    # Arrange
    raw_document = build_raw_machine_specs()
    for gpu_detail in raw_document["data_gpu"]["gpu_details"]:
        gpu_detail["gpu.capacity"] = 24576

    # Act
    decision = decide_on_document(raw_document)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == GpuVramFailure.VRAM_MISMATCH


def test_returned_document_without_a_card_fails_the_vram_precheck():
    # Arrange
    raw_document = {"gpu_scrape_error": "NVMLError(16)"}

    # Act
    decision = decide_on_document(raw_document)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == GpuVramFailure.VRAM_MISMATCH
