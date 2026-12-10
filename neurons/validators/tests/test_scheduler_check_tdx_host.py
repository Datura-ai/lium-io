"""DAH-8032: the tdx_host rule on the machine specs reading."""

from scheduler.checks.base import Decision, TargetKind, Verdict
from scheduler.checks.tdx_host import TdxHostCheck, TdxHostEvidence
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler_factories import NODE, build_check_input
from test_scheduler_machine_specs import build_machine_specs_reading, build_raw_machine_specs


def decide_on(cpu_model: str | None) -> Decision:
    raw_document = build_raw_machine_specs()
    raw_document["data_cpu"]["cpu_model"] = cpu_model
    readings = {ReadMachineSpecs: build_machine_specs_reading(raw_document)}
    return TdxHostCheck().decide_verdict(build_check_input(readings))


def test_the_check_runs_on_every_node_with_the_specs_alone():
    # Arrange
    check = TdxHostCheck()

    # Act
    commands = check.get_needed_commands(NODE)

    # Assert
    assert commands == [ReadMachineSpecs()]
    assert check.target_kind is TargetKind.NODE


def test_a_tdx_capable_cpu_is_published_as_supported():
    # Arrange / Act
    decision = decide_on("Intel(R) Xeon(R) Platinum 8592+")

    # Assert
    assert decision == Decision(
        Verdict.OK,
        evidence=TdxHostEvidence(cpu_model="Intel(R) Xeon(R) Platinum 8592+"),
        spec_values={"tdx_host_supported": True},
    )


def test_another_cpu_is_published_as_not_supported_and_still_ok():
    # Arrange / Act
    decision = decide_on("AMD EPYC 9454 48-Core Processor")

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.spec_values == {"tdx_host_supported": False}


def test_a_missing_cpu_model_is_published_as_not_supported():
    # Arrange / Act
    decision = decide_on(None)

    # Assert
    assert decision == Decision(
        Verdict.OK, evidence=TdxHostEvidence(cpu_model=""), spec_values={"tdx_host_supported": False}
    )
