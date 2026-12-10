"""DAH-8032: the gpu_model_valid rule on the machine specs reading."""

from scheduler.checks.base import CheckInput, Decision, Verdict
from scheduler.checks.gpu_model_valid import (
    GpuModelValidCheck,
    GpuModelValidEvidence,
    GpuModelValidFailure,
)
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.targets import Node
from test_scheduler_machine_specs import build_machine_specs_reading, build_raw_machine_specs

from protocol.vc_protocol.compute_requests import RentedExecutorsResponse

CHECKED_AT = 1_765_000_000.0
NODE = Node(executor_id="executor-1", miner_hotkey="miner-hotkey", is_rented=False, rented_pods=())
H100 = "NVIDIA H100 80GB HBM3"


def decide_on_document(raw_document: dict) -> Decision:
    return GpuModelValidCheck().decide_verdict(
        CheckInput(
            target=NODE,
            readings={ReadMachineSpecs: build_machine_specs_reading(raw_document)},
            backend_data=RentedExecutorsResponse(executors={}),
            memory=None,
            checked_at=CHECKED_AT,
        )
    )


def test_cards_of_one_supported_model_are_ok():
    # Arrange
    raw_document = build_raw_machine_specs()

    # Act
    decision = decide_on_document(raw_document)

    # Assert
    assert decision == Decision(
        Verdict.OK,
        evidence=GpuModelValidEvidence(
            gpu_count=2, gpu_details_count=2, card_models=(H100, H100), card_references=(H100, H100)
        ),
    )


def test_an_unsupported_first_card_fails():
    # Arrange
    raw_document = build_raw_machine_specs()
    raw_document["data_gpu"]["gpu_details"][0]["gpu.name"] = "AMD Instinct MI300X"

    # Act
    decision = decide_on_document(raw_document)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == GpuModelValidFailure.UNSUPPORTED_MODEL


def test_an_unsupported_later_card_fails():
    # Arrange
    raw_document = build_raw_machine_specs()
    raw_document["data_gpu"]["gpu_details"][1]["gpu.name"] = "AMD Instinct MI300X"

    # Act
    decision = decide_on_document(raw_document)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == GpuModelValidFailure.UNSUPPORTED_MODEL


def test_a_zero_count_fails_as_unsupported():
    # Arrange
    raw_document = build_raw_machine_specs()
    raw_document["data_gpu"]["gpu_count"] = 0

    # Act
    decision = decide_on_document(raw_document)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == GpuModelValidFailure.UNSUPPORTED_MODEL


def test_fewer_details_than_the_count_fails():
    # Arrange
    raw_document = build_raw_machine_specs()
    raw_document["data_gpu"]["gpu_count"] = 3

    # Act
    decision = decide_on_document(raw_document)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == GpuModelValidFailure.DETAILS_MISMATCH


def test_cards_of_two_supported_models_fail():
    # Arrange
    raw_document = build_raw_machine_specs()
    raw_document["data_gpu"]["gpu_details"][1].update({"gpu.name": "NVIDIA A100-SXM4-80GB", "gpu.capacity": 81920})

    # Act
    decision = decide_on_document(raw_document)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == GpuModelValidFailure.MIXED_MODELS
