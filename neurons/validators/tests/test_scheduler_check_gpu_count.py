"""DAH-8032: the gpu_count rule on the machine specs reading."""

import pytest
from scheduler.checks.base import Decision, Verdict
from scheduler.checks.gpu_count import GpuCountCheck, GpuCountEvidence, GpuCountFailure
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler_factories import build_check_input
from test_scheduler_machine_specs import build_machine_specs_reading, build_raw_machine_specs

from services.const import MAX_GPU_COUNT


def decide_on_gpu_count(gpu_count: int) -> Decision:
    raw_document = build_raw_machine_specs()
    raw_document["data_gpu"]["gpu_count"] = gpu_count
    readings = {ReadMachineSpecs: build_machine_specs_reading(raw_document)}
    return GpuCountCheck().decide_verdict(build_check_input(readings))


def test_a_gpu_count_up_to_the_maximum_is_ok():
    # Arrange / Act
    decision = decide_on_gpu_count(MAX_GPU_COUNT)

    # Assert
    assert decision == Decision(
        Verdict.OK, evidence=GpuCountEvidence(gpu_count=MAX_GPU_COUNT, max_gpu_count=MAX_GPU_COUNT)
    )


def test_a_gpu_count_above_the_maximum_fails():
    # Arrange / Act
    decision = decide_on_gpu_count(MAX_GPU_COUNT + 1)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == GpuCountFailure.EXCEEDS_MAX


@pytest.mark.parametrize("gpu_section", [{}, {"gpu_count": None}, {"gpu_count": False}, {"gpu_count": "1"}, {"gpu_count": -1}])
def test_a_missing_or_invalid_count_cannot_clear_the_previous_result(gpu_section):
    reading = build_machine_specs_reading({"data_gpu": gpu_section})

    decision = GpuCountCheck().decide_verdict(build_check_input({ReadMachineSpecs: reading}))

    assert decision.verdict is Verdict.UNKNOWN
