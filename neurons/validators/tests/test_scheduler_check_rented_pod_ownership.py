"""DAH-8032: the rented_pod_ownership rule on the rented pod reading, with its memory between runs."""

from datetime import UTC, datetime

from pydantic import TypeAdapter
from scheduler.checks.base import Decision, TargetKind, Verdict
from scheduler.checks.rented_pod_init_process import RentedPodUnread
from scheduler.checks.rented_pod_ownership import (
    RentedPodOwnershipCheck,
    RentedPodOwnershipMemory,
    RentedPodOwnershipReason,
    RestartedRuntime,
    UidMap,
)
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.commands.rented_pod import ReadRentedPod
from test_scheduler_rented_pod import (
    INIT_PROCESS_WIRE,
    INIT_START_TICKS,
    POD,
    POD_UID_BASE,
    SYSBOX_FS_WIRE,
    build_rented_pod_check_input,
    build_rented_pod_wire,
)

BOOT_TIME = 1_765_000_000
OWNERS = INIT_PROCESS_WIRE["owner_uid_by_path"]
# every path at the uid range of an earlier start of the container
OWNERS_OF_ANOTHER_RANGE = {path: POD_UID_BASE + 65536 for path in OWNERS}
# the top directories back at host root, the rest still the pod's
OWNERS_BEING_HANDED_BACK = OWNERS | {"/": 0, "/usr": 0, "/usr/lib": 0}
SEEN_BEING_HANDED_BACK = RentedPodOwnershipMemory(was_seen_being_handed_back=True)


def decide_on_rented_pod(
    memory: RentedPodOwnershipMemory | None = None, executor_pid_mode: str = "host", **wire_changes
) -> Decision:
    check_input = build_rented_pod_check_input(
        build_rented_pod_wire(**wire_changes), memory=memory, executor_pid_mode=executor_pid_mode
    )
    return RentedPodOwnershipCheck().decide_verdict(check_input)


def test_the_check_reads_each_rented_pod_with_the_specs():
    # Arrange
    check = RentedPodOwnershipCheck()

    # Act
    commands = check.get_needed_commands(POD)

    # Assert
    assert commands == [ReadRentedPod(container_name="container_pod-1"), ReadMachineSpecs()]
    assert check.target_kind is TargetKind.RENTED_POD


def test_files_owned_inside_the_namespace_are_ok_and_clear_the_memory():
    # Arrange / Act
    decision = decide_on_rented_pod(memory=SEEN_BEING_HANDED_BACK)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.next_memory == RentedPodOwnershipMemory()
    assert decision.evidence.uid_map == UidMap(host_base_uid=POD_UID_BASE, uid_count=65536)
    assert decision.evidence.paths_outside_namespace == []


def test_a_pod_without_a_user_namespace_is_ok():
    # Arrange / Act
    decision = decide_on_rented_pod(
        init_process_changes={"uid_map_first_line": "0 0 4294967295", "owner_uid_by_path": {"/": 0}}
    )

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.paths_outside_namespace == []


def test_files_of_another_uid_range_fail_as_a_container_restart_when_created_after_the_boot():
    # Arrange / Act
    decision = decide_on_rented_pod(init_process_changes={"owner_uid_by_path": OWNERS_OF_ANOTHER_RANGE})

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == RentedPodOwnershipReason.SHIFTED_AFTER_CONTAINER_RESTART
    assert decision.evidence.paths_outside_namespace == sorted(OWNERS)


def test_files_of_another_uid_range_fail_as_a_host_stop_when_created_before_the_boot():
    # Arrange
    created_before_boot = datetime.fromtimestamp(BOOT_TIME - 3600, UTC).isoformat()

    # Act
    decision = decide_on_rented_pod(
        container_changes={"created_at": created_before_boot},
        init_process_changes={"owner_uid_by_path": OWNERS_OF_ANOTHER_RANGE},
    )

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == RentedPodOwnershipReason.SHIFTED


def test_an_unknown_creation_time_is_judged_by_how_long_after_the_boot_the_init_started():
    # Arrange / Act
    started_with_the_host = decide_on_rented_pod(
        container_changes={"created_at": None},
        init_process_changes={"owner_uid_by_path": OWNERS_OF_ANOTHER_RANGE, "start_time_ticks": 100 * 100},
    )
    started_long_after = decide_on_rented_pod(
        container_changes={"created_at": None},
        init_process_changes={"owner_uid_by_path": OWNERS_OF_ANOTHER_RANGE, "start_time_ticks": 3600 * 100},
    )

    # Assert
    assert started_with_the_host.reason == RentedPodOwnershipReason.SHIFTED
    assert started_long_after.reason == RentedPodOwnershipReason.SHIFTED_AFTER_CONTAINER_RESTART


def test_the_hand_back_shape_is_unknown_on_the_first_read_and_remembered():
    # Arrange / Act
    decision = decide_on_rented_pod(init_process_changes={"owner_uid_by_path": OWNERS_BEING_HANDED_BACK})

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason == RentedPodOwnershipReason.BEING_HANDED_BACK
    assert decision.next_memory == SEEN_BEING_HANDED_BACK


def test_the_hand_back_shape_read_again_fails_and_stays_remembered():
    # Arrange / Act
    decision = decide_on_rented_pod(
        memory=SEEN_BEING_HANDED_BACK, init_process_changes={"owner_uid_by_path": OWNERS_BEING_HANDED_BACK}
    )

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.next_memory == SEEN_BEING_HANDED_BACK
    assert decision.evidence.paths_outside_namespace == ["/", "/usr", "/usr/lib"]


def test_an_unread_root_owner_with_nothing_shifted_is_unknown():
    # Arrange
    owners_without_root = {path: owner_uid for path, owner_uid in OWNERS.items() if path != "/"}

    # Act
    decision = decide_on_rented_pod(
        memory=SEEN_BEING_HANDED_BACK, init_process_changes={"owner_uid_by_path": owners_without_root}
    )

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason == RentedPodOwnershipReason.ROOT_OWNER_NOT_READ
    assert decision.next_memory == SEEN_BEING_HANDED_BACK


def test_an_unreadable_uid_map_is_unknown():
    # Arrange / Act
    not_read = decide_on_rented_pod(init_process_changes={"uid_map_first_line": None})
    not_numbers = decide_on_rented_pod(init_process_changes={"uid_map_first_line": "0 ² 65536"})

    # Assert
    assert not_read.verdict is Verdict.UNKNOWN
    assert not_read.reason == RentedPodOwnershipReason.UID_MAP_NOT_READ
    assert not_numbers.reason == RentedPodOwnershipReason.UID_MAP_NOT_READ


def test_a_runtime_started_after_the_pod_is_named_in_the_evidence_of_an_ok():
    # Arrange
    restarted_sysbox_fs = SYSBOX_FS_WIRE | {"start_time_ticks": INIT_START_TICKS + 6000}

    # Act
    decision = decide_on_rented_pod(runtime_processes=[restarted_sysbox_fs])

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.runtimes_restarted_under_pod == [
        RestartedRuntime(name="sysbox-fs", started_at=datetime.fromtimestamp(BOOT_TIME + 5060, UTC))
    ]


def test_an_executor_outside_the_host_pid_namespace_is_unknown_and_keeps_the_memory():
    # Arrange / Act
    decision = decide_on_rented_pod(memory=SEEN_BEING_HANDED_BACK, executor_pid_mode="")

    # Assert
    assert decision == Decision(
        Verdict.UNKNOWN, reason=RentedPodUnread.NOT_HOST_PID_MODE, next_memory=SEEN_BEING_HANDED_BACK
    )


def test_a_docker_that_did_not_answer_is_unknown():
    # Arrange / Act
    decision = decide_on_rented_pod(
        is_container_present=None, docker_error="no answer within 10s", container=None, init_process=None
    )

    # Assert
    assert decision == Decision(
        Verdict.UNKNOWN, reason=RentedPodUnread.DOCKER_NOT_ANSWERING, next_memory=RentedPodOwnershipMemory()
    )


def test_the_memory_round_trips_through_json():
    # Arrange
    adapter = TypeAdapter(RentedPodOwnershipCheck.memory_type)

    # Act
    restored = adapter.validate_json(adapter.dump_json(SEEN_BEING_HANDED_BACK))

    # Assert
    assert restored == SEEN_BEING_HANDED_BACK
