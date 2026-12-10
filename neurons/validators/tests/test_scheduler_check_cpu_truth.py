"""DAH-8032: the cpu_truth rule on the machine specs and the kernel-present CPU readings."""

from scheduler.checks.base import Decision, Verdict
from scheduler.checks.cpu_truth import (
    CpuTruthCheck,
    CpuTruthEvidence,
    CpuTruthFailure,
    CpuTruthUnknown,
)
from scheduler.commands.cpu_present import CpuPresentReading, ReadCpuPresent
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler_factories import NODE, build_check_input
from test_scheduler_machine_specs import build_machine_specs_reading, build_raw_machine_specs

from services.task.checks.cpu_truth import CPU_TRUTH_MARGIN_CORES


def decide_on(advertised_cpu_count: int | None, present: str) -> Decision:
    raw_document = build_raw_machine_specs()
    raw_document["data_cpu"]["cpu_count"] = advertised_cpu_count
    readings = {
        ReadMachineSpecs: build_machine_specs_reading(raw_document),
        ReadCpuPresent: CpuPresentReading(present=present),
    }
    return CpuTruthCheck().decide_verdict(build_check_input(readings))


def test_the_needed_commands_are_the_specs_and_the_present_population():
    # Arrange / Act
    commands = CpuTruthCheck().get_needed_commands(NODE)

    # Assert
    assert commands == [ReadMachineSpecs(), ReadCpuPresent()]


def test_an_advertised_count_equal_to_the_present_population_is_ok():
    # Arrange / Act
    decision = decide_on(128, "0-127")

    # Assert
    assert decision == Decision(
        Verdict.OK, evidence=CpuTruthEvidence(advertised_cpu_count=128, present="0-127", present_cpu_count=128)
    )


def test_an_advertised_count_within_the_margin_is_ok():
    # Arrange / Act
    decision = decide_on(64 + CPU_TRUTH_MARGIN_CORES, "0-63")

    # Assert
    assert decision.verdict is Verdict.OK


def test_an_advertised_count_past_the_margin_fails():
    # Arrange / Act
    decision = decide_on(176, "0-21,44-65")

    # Assert
    assert decision == Decision(
        Verdict.FAILED,
        reason=CpuTruthFailure.CPU_MISMATCH,
        evidence=CpuTruthEvidence(advertised_cpu_count=176, present="0-21,44-65", present_cpu_count=44),
    )


def test_a_missing_advertised_count_is_unknown():
    # Arrange / Act
    decision = decide_on(None, "0-63")

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason == CpuTruthUnknown.ADVERTISED_COUNT_MISSING


def test_an_unparsable_present_population_is_unknown():
    # Arrange / Act
    decision = decide_on(64, "zero-63")

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason == CpuTruthUnknown.PRESENT_UNREADABLE
