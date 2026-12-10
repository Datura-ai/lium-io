"""DAH-8032: the pid_host_required rule on the machine specs reading."""

from scheduler.checks.base import Decision, TargetKind, Verdict
from scheduler.checks.pid_host_required import (
    PidHostRequiredCheck,
    PidHostRequiredEvidence,
    PidHostRequiredReason,
)
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler_factories import NODE, build_check_input
from test_scheduler_machine_specs import build_machine_specs_reading, build_raw_machine_specs


def decide_on_raw_pid_mode_keys(**raw_pid_mode_keys) -> Decision:
    raw_document = build_raw_machine_specs() | raw_pid_mode_keys
    readings = {ReadMachineSpecs: build_machine_specs_reading(raw_document)}
    return PidHostRequiredCheck().decide_verdict(build_check_input(readings))


def test_the_check_runs_on_idle_nodes_with_the_specs():
    # Arrange
    check = PidHostRequiredCheck()

    # Act
    commands = check.get_needed_commands(NODE)

    # Assert
    assert commands == [ReadMachineSpecs()]
    assert check.target_kind is TargetKind.IDLE_NODE


def test_an_executor_in_the_host_pid_mode_is_ok():
    # Arrange / Act
    decision = decide_on_raw_pid_mode_keys(data_executor_pid_mode="host")

    # Assert
    assert decision == Decision(Verdict.OK, evidence=PidHostRequiredEvidence(executor_pid_mode="host"))


def test_an_executor_in_its_own_pid_namespace_fails():
    # Arrange / Act
    decision = decide_on_raw_pid_mode_keys(data_executor_pid_mode="")

    # Assert
    assert decision == Decision(
        Verdict.FAILED,
        reason=PidHostRequiredReason.NOT_HOST_PID_MODE,
        evidence=PidHostRequiredEvidence(executor_pid_mode=""),
    )


def test_a_pid_mode_the_node_could_not_read_is_unknown():
    # Arrange / Act
    decision = decide_on_raw_pid_mode_keys(data_executor_pid_mode_scrape_error="docker inspect failed")

    # Assert
    assert decision == Decision(
        Verdict.UNKNOWN,
        reason=PidHostRequiredReason.PID_MODE_UNREAD,
        evidence=PidHostRequiredEvidence(executor_pid_mode=None),
    )
