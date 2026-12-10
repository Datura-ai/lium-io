"""DAH-8032: the rented_pod_storage rule on the rented pod reading."""

from scheduler.checks.base import Decision, TargetKind, Verdict
from scheduler.checks.rented_pod_init_process import RentedPodUnread
from scheduler.checks.rented_pod_storage import (
    RentedPodStorageCheck,
    RentedPodStorageEvidence,
    RentedPodStorageReason,
)
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.commands.rented_pod import ReadRentedPod
from test_scheduler_rented_pod import POD, build_rented_pod_check_input, build_rented_pod_wire

GIB = 1024**3


def decide_on_rented_pod(executor_pid_mode: str = "host", **wire_changes) -> Decision:
    check_input = build_rented_pod_check_input(
        build_rented_pod_wire(**wire_changes), executor_pid_mode=executor_pid_mode
    )
    return RentedPodStorageCheck().decide_verdict(check_input)


def test_the_check_reads_each_rented_pod_with_the_specs():
    # Arrange
    check = RentedPodStorageCheck()

    # Act
    commands = check.get_needed_commands(POD)

    # Assert
    assert commands == [ReadRentedPod(container_name="container_pod-1"), ReadMachineSpecs()]
    assert check.target_kind is TargetKind.RENTED_POD


def test_a_root_of_the_recorded_size_is_ok():
    # Arrange / Act
    decision = decide_on_rented_pod()

    # Assert
    assert decision == Decision(
        Verdict.OK,
        evidence=RentedPodStorageEvidence(
            storage_opt_size="100G", limit_bytes=100 * GIB, root_filesystem_total_bytes=100 * GIB
        ),
    )


def test_a_root_far_larger_than_the_recorded_size_fails():
    # Arrange / Act
    decision = decide_on_rented_pod(init_process_changes={"root_filesystem_total_bytes": 2000 * GIB})

    # Assert
    assert decision == Decision(
        Verdict.FAILED,
        reason=RentedPodStorageReason.LIMIT_NOT_APPLIED,
        evidence=RentedPodStorageEvidence(
            storage_opt_size="100G", limit_bytes=100 * GIB, root_filesystem_total_bytes=2000 * GIB
        ),
    )


def test_a_pod_without_a_recorded_size_is_unknown():
    # Arrange / Act
    decision = decide_on_rented_pod(container_changes={"storage_opt_size": None})

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason == RentedPodStorageReason.NO_RECORDED_LIMIT


def test_a_root_whose_size_was_not_read_is_unknown():
    # Arrange / Act
    decision = decide_on_rented_pod(init_process_changes={"root_filesystem_total_bytes": None})

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason == RentedPodStorageReason.ROOT_SIZE_NOT_READ


def test_an_executor_outside_the_host_pid_namespace_is_unknown():
    # Arrange / Act
    decision = decide_on_rented_pod(executor_pid_mode="")

    # Assert
    assert decision == Decision(Verdict.UNKNOWN, reason=RentedPodUnread.NOT_HOST_PID_MODE)


def test_a_container_that_is_not_running_is_unknown():
    # Arrange / Act
    decision = decide_on_rented_pod(container_changes={"state": "exited", "init_pid": None}, init_process=None)

    # Assert
    assert decision == Decision(Verdict.UNKNOWN, reason=RentedPodUnread.CONTAINER_NOT_RUNNING)
