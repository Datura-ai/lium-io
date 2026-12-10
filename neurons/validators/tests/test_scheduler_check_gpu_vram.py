"""DAH-8032: the gpu_vram rule on the machine specs reading."""

from scheduler.checks.base import CheckInput, Decision, Verdict
from scheduler.checks.gpu_vram import GpuVramCheck, GpuVramEvidence, GpuVramFailure, GpuVramUnknown
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.targets import Node
from test_scheduler_machine_specs import build_machine_specs_reading, build_raw_machine_specs

from protocol.vc_protocol.compute_requests import RentedExecutorsResponse

CHECKED_AT = 1_765_000_000.0
NODE = Node(executor_id="executor-1", miner_hotkey="miner-hotkey", is_rented=False, rented_pods=())


def decide_on_document(raw_document: dict) -> Decision:
    return GpuVramCheck().decide_verdict(
        CheckInput(
            target=NODE,
            readings={ReadMachineSpecs: build_machine_specs_reading(raw_document)},
            backend_data=RentedExecutorsResponse(executors={}),
            memory=None,
            checked_at=CHECKED_AT,
        )
    )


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


def test_no_card_read_is_unknown():
    # Arrange
    raw_document = {"gpu_scrape_error": "NVMLError(16)"}

    # Act
    decision = decide_on_document(raw_document)

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason == GpuVramUnknown.NO_GPU_READ
