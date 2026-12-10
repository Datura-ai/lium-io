"""DAH-8032: the rented_pod_proc_filesystem rule on the rented pod reading."""

from scheduler.checks.base import Decision, TargetKind, Verdict
from scheduler.checks.rented_pod_init_process import RentedPodUnread
from scheduler.checks.rented_pod_proc_filesystem import (
    RentedPodProcFilesystemCheck,
    RentedPodProcFilesystemEvidence,
    RentedPodProcFilesystemReason,
)
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.commands.rented_pod import ReadRentedPod
from test_scheduler_rented_pod import (
    INIT_START_TICKS,
    POD,
    SYSBOX_FS_WIRE,
    build_rented_pod_check_input,
    build_rented_pod_wire,
)

NOT_CONNECTED = "Transport endpoint is not connected (os error 107)"
SYSBOX_FS_STARTED_AFTER_POD_WIRE = SYSBOX_FS_WIRE | {"start_time_ticks": INIT_START_TICKS + 1}


def decide_on_rented_pod(executor_pid_mode: str = "host", **wire_changes) -> Decision:
    check_input = build_rented_pod_check_input(
        build_rented_pod_wire(**wire_changes), executor_pid_mode=executor_pid_mode
    )
    return RentedPodProcFilesystemCheck().decide_verdict(check_input)


def test_the_check_reads_each_rented_pod_with_the_specs():
    # Arrange
    check = RentedPodProcFilesystemCheck()

    # Act
    commands = check.get_needed_commands(POD)

    # Assert
    assert commands == [ReadRentedPod(container_name="container_pod-1"), ReadMachineSpecs()]
    assert check.target_kind is TargetKind.RENTED_POD


def test_a_proc_sys_that_answers_is_ok():
    # Arrange / Act
    decision = decide_on_rented_pod()

    # Assert
    assert decision == Decision(
        Verdict.OK,
        evidence=RentedPodProcFilesystemEvidence(proc_sys_read_error=None, has_sysbox_fs_restarted_under_pod=False),
    )


def test_a_disconnected_proc_sys_under_a_restarted_sysbox_fs_fails():
    # Arrange / Act
    decision = decide_on_rented_pod(
        init_process_changes={"proc_sys_read_error": NOT_CONNECTED},
        runtime_processes=[SYSBOX_FS_STARTED_AFTER_POD_WIRE],
    )

    # Assert
    assert decision == Decision(
        Verdict.FAILED,
        reason=RentedPodProcFilesystemReason.PROC_FUSE_DISCONNECTED,
        evidence=RentedPodProcFilesystemEvidence(
            proc_sys_read_error=NOT_CONNECTED, has_sysbox_fs_restarted_under_pod=True
        ),
    )


def test_a_disconnected_proc_sys_with_sysbox_fs_installed_and_not_running_fails():
    # Arrange / Act
    decision = decide_on_rented_pod(
        init_process_changes={"proc_sys_read_error": NOT_CONNECTED}, runtime_processes=[]
    )

    # Assert
    assert decision.verdict is Verdict.FAILED


def test_a_disconnected_proc_sys_under_an_older_sysbox_fs_is_ok():
    # Arrange / Act
    decision = decide_on_rented_pod(init_process_changes={"proc_sys_read_error": NOT_CONNECTED})

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.has_sysbox_fs_restarted_under_pod is False


def test_a_helper_child_of_sysbox_fs_is_not_a_restart():
    # Arrange
    helper_child = SYSBOX_FS_STARTED_AFTER_POD_WIRE | {"pid": 901, "parent_pid": SYSBOX_FS_WIRE["pid"]}

    # Act
    decision = decide_on_rented_pod(
        init_process_changes={"proc_sys_read_error": NOT_CONNECTED},
        runtime_processes=[SYSBOX_FS_WIRE, helper_child],
    )

    # Assert
    assert decision.verdict is Verdict.OK


def test_another_read_error_is_unknown_with_a_cut_error():
    # Arrange / Act
    decision = decide_on_rented_pod(init_process_changes={"proc_sys_read_error": "x" * 500})

    # Assert
    assert decision == Decision(
        Verdict.UNKNOWN,
        reason=RentedPodProcFilesystemReason.PROC_SYS_NOT_READ,
        evidence=RentedPodProcFilesystemEvidence(
            proc_sys_read_error="x" * 300, has_sysbox_fs_restarted_under_pod=False
        ),
    )


def test_an_executor_outside_the_host_pid_namespace_is_unknown():
    # Arrange / Act
    decision = decide_on_rented_pod(executor_pid_mode="")

    # Assert
    assert decision == Decision(Verdict.UNKNOWN, reason=RentedPodUnread.NOT_HOST_PID_MODE)


def test_an_init_process_the_node_does_not_see_is_unknown():
    # Arrange / Act
    decision = decide_on_rented_pod(init_process=None)

    # Assert
    assert decision == Decision(Verdict.UNKNOWN, reason=RentedPodUnread.INIT_PROCESS_NOT_VISIBLE)


def test_a_docker_that_did_not_answer_is_unknown():
    # Arrange / Act
    decision = decide_on_rented_pod(
        is_container_present=None, docker_error="no answer within 10s", container=None, init_process=None
    )

    # Assert
    assert decision == Decision(Verdict.UNKNOWN, reason=RentedPodUnread.DOCKER_NOT_ANSWERING)
