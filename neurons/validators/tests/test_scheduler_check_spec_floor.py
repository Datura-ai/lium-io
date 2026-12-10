"""DAH-8032: the spec_floor rule on the machine specs reading."""

from scheduler.checks.base import Decision, Verdict
from scheduler.checks.spec_floor import SpecFloorCheck, SpecFloorEvidence, SpecFloorFailure
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler_factories import build_check_input
from test_scheduler_machine_specs import build_machine_specs_reading, build_raw_machine_specs


def decide_on_document(raw_document: dict) -> Decision:
    readings = {ReadMachineSpecs: build_machine_specs_reading(raw_document)}
    return SpecFloorCheck().decide_verdict(build_check_input(readings))


def test_specs_above_every_floor_are_ok():
    # Arrange
    raw_document = build_raw_machine_specs()

    # Act
    decision = decide_on_document(raw_document)

    # Assert
    assert decision == Decision(Verdict.OK, evidence=SpecFloorEvidence(findings=()))


def test_specs_below_floors_fail_with_every_finding():
    # Arrange
    raw_document = build_raw_machine_specs()
    raw_document["data_cpu"]["cpu_count"] = 0
    raw_document["data_ram"]["ram_total"] = 1024

    # Act
    decision = decide_on_document(raw_document)

    # Assert
    assert decision == Decision(
        Verdict.FAILED,
        reason=SpecFloorFailure.BELOW_FLOOR,
        evidence=SpecFloorEvidence(findings=("cpu_count", "ram_per_gpu")),
    )


def test_implausible_file_checksums_in_the_reading_fail():
    # Arrange
    raw_document = build_raw_machine_specs()
    raw_document["md5_checksums"] = {"docker": "x", "nvidia_smi": "x", "libnvidia_ml": "x"}

    # Act
    decision = decide_on_document(raw_document)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.evidence == SpecFloorEvidence(findings=("file_checksums",))
