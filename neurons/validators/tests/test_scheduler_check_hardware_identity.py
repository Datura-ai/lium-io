"""DAH-8032: the hardware_identity rule on the machine specs and the hardware identity readings."""

from datetime import UTC, datetime

from scheduler.checks.base import Decision, Verdict
from scheduler.checks.hardware_identity import (
    AlternationHold,
    HardwareIdentityCheck,
    HardwareIdentityFinding,
    HardwareIdentityMemory,
    IdentityRecord,
)
from scheduler.commands.hardware_identity import HardwareIdentityReading, ReadHardwareIdentity
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler_factories import CHECKED_AT, NODE, build_check_input
from test_scheduler_hardware_identity import (
    BOOT_ID,
    BUS_IDS,
    OTHER_NODE_GPU_UUID,
    build_card_wire,
    build_card_wires,
    build_hardware_identity_reading,
)
from test_scheduler_machine_specs import H100_UUIDS, build_machine_specs_reading, build_raw_machine_specs

from daos.scheduler_check_state import SchedulerCheckStateDao, dump_to_json_value
from models.scheduler_check_state import SchedulerCheckState
from services.task.checks.hardware_identity import BOOT_HISTORY_MAX, DMI_HISTORY_MAX, HW_ID_TTL_SECONDS

OTHER_BOARD = {"dmi_product_uuid": "00000000-0000-0000-0000-00000000000b", "dmi_board_serial": "TEST-BOARD-B"}
OTHER_BOOT_ID = "1a2b3c4d-5e6f-4a7b-8c9d-0e1f2a3b4c5d"
DMI_PATH_MOUNT = "960 950 0:72 / /sys/devices/virtual/dmi/id/product_uuid rw - tmpfs tmpfs rw"


def decide_on_reading(
    reading: HardwareIdentityReading, memory: HardwareIdentityMemory | None = None, checked_at: float = CHECKED_AT
) -> Decision:
    # the machine specs report both H100 cards
    readings = {
        ReadMachineSpecs: build_machine_specs_reading(build_raw_machine_specs()),
        ReadHardwareIdentity: reading,
    }
    return HardwareIdentityCheck().decide_verdict(build_check_input(readings, memory=memory, checked_at=checked_at))


def remember_first_board() -> HardwareIdentityMemory:
    return decide_on_reading(build_hardware_identity_reading()).next_memory


def test_the_needed_commands_are_the_machine_specs_and_the_hardware_identity():
    # Arrange / Act
    commands = HardwareIdentityCheck().get_needed_commands(NODE)

    # Assert
    assert commands == [ReadMachineSpecs(), ReadHardwareIdentity()]


def test_a_node_seen_for_the_first_time_is_ok_and_its_identity_is_remembered():
    # Arrange / Act
    decision = decide_on_reading(build_hardware_identity_reading())

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.findings == ()
    assert decision.evidence.previous_dmi_identity_hash is None
    assert decision.next_memory == HardwareIdentityMemory(
        record=IdentityRecord(
            gpu_uuids=tuple(sorted(H100_UUIDS)),
            dmi_identity_hash=decision.evidence.dmi_identity_hash,
            boot_ids=(BOOT_ID,),
            dmi_identity_hashes=(decision.evidence.dmi_identity_hash,),
            recorded_at=CHECKED_AT,
        ),
        hold=None,
    )


def test_the_same_identity_again_is_ok_and_only_the_record_time_moves():
    # Arrange
    memory = remember_first_board()

    # Act
    decision = decide_on_reading(build_hardware_identity_reading(), memory, checked_at=CHECKED_AT + 300)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.next_memory.record.recorded_at == CHECKED_AT + 300
    assert decision.next_memory.record.boot_ids == memory.record.boot_ids
    assert decision.next_memory.record.dmi_identity_hashes == memory.record.dmi_identity_hashes


def test_a_dmi_identity_that_changed_under_the_same_gpus_and_the_same_boot_fails():
    # Arrange
    memory = remember_first_board()

    # Act
    decision = decide_on_reading(build_hardware_identity_reading(**OTHER_BOARD), memory)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == HardwareIdentityFinding.DMI_CHANGED_UNDER_SAME_GPUS
    assert decision.evidence.findings == (HardwareIdentityFinding.DMI_CHANGED_UNDER_SAME_GPUS,)
    assert decision.evidence.previous_dmi_identity_hash == memory.record.dmi_identity_hash
    assert decision.next_memory.hold is None
    assert len(decision.next_memory.record.dmi_identity_hashes) == 2


def test_a_dmi_identity_that_changed_with_a_boot_id_not_seen_before_is_ok():
    # Arrange
    memory = remember_first_board()

    # Act
    decision = decide_on_reading(build_hardware_identity_reading(**OTHER_BOARD, boot_id=OTHER_BOOT_ID), memory)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.next_memory.record.boot_ids == (BOOT_ID, OTHER_BOOT_ID)


def test_a_boot_id_whose_file_is_not_on_procfs_does_not_excuse_a_changed_dmi_identity():
    # Arrange
    memory = remember_first_board()
    boot_id_file = {"path": "/proc/sys/kernel/random/boot_id", "filesystem": "tmpfs", "kind": "regular file"}
    reading = build_hardware_identity_reading(**OTHER_BOARD, boot_id=OTHER_BOOT_ID, boot_id_file=boot_id_file)

    # Act
    decision = decide_on_reading(reading, memory)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.next_memory.record.boot_ids == (BOOT_ID,)


def test_a_return_to_a_dmi_identity_seen_before_holds_the_node_whatever_the_next_checks_read():
    # Arrange
    changed = decide_on_reading(build_hardware_identity_reading(**OTHER_BOARD), remember_first_board())
    memory_after_change = changed.next_memory

    # Act
    returned = decide_on_reading(build_hardware_identity_reading(), memory_after_change, checked_at=CHECKED_AT + 300)
    unchanged = decide_on_reading(build_hardware_identity_reading(), returned.next_memory, checked_at=CHECKED_AT + 600)

    # Assert
    assert returned.evidence.findings == (
        HardwareIdentityFinding.DMI_CHANGED_UNDER_SAME_GPUS,
        HardwareIdentityFinding.MACHINES_ALTERNATE_BEHIND_NODE,
    )
    assert returned.next_memory.hold == AlternationHold(
        held_since=CHECKED_AT + 300,
        dmi_identity_hashes=(returned.evidence.previous_dmi_identity_hash, returned.evidence.dmi_identity_hash),
    )
    assert unchanged.verdict is Verdict.FAILED
    assert unchanged.reason == HardwareIdentityFinding.MACHINES_ALTERNATE_BEHIND_NODE
    assert unchanged.evidence.alternation_held_since == CHECKED_AT + 300
    assert unchanged.next_memory.hold == returned.next_memory.hold


def test_a_hold_ends_after_the_remembered_period():
    # Arrange
    record = remember_first_board().record
    hold = AlternationHold(held_since=CHECKED_AT, dmi_identity_hashes=("a" * 16, record.dmi_identity_hash))
    memory = HardwareIdentityMemory(record=record, hold=hold)

    # Act
    held = decide_on_reading(build_hardware_identity_reading(), memory, checked_at=CHECKED_AT + HW_ID_TTL_SECONDS - 1)
    released = decide_on_reading(build_hardware_identity_reading(), memory, checked_at=CHECKED_AT + HW_ID_TTL_SECONDS)

    # Assert
    assert held.verdict is Verdict.FAILED
    assert released.verdict is Verdict.OK
    assert released.next_memory.hold is None


def test_a_record_not_written_for_the_remembered_period_is_forgotten():
    # Arrange
    memory = remember_first_board()

    # Act
    decision = decide_on_reading(
        build_hardware_identity_reading(**OTHER_BOARD), memory, checked_at=CHECKED_AT + HW_ID_TTL_SECONDS
    )

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.next_memory.record.dmi_identity_hashes == (decision.evidence.dmi_identity_hash,)


def test_a_mount_on_a_dmi_path_fails_and_the_record_stays_as_it_was():
    # Arrange
    memory = remember_first_board()

    # Act
    decision = decide_on_reading(build_hardware_identity_reading(dmi_mounts=[DMI_PATH_MOUNT]), memory)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == HardwareIdentityFinding.DMI_OVERLAID
    assert decision.evidence.dmi_overlays == ("/sys/devices/virtual/dmi/id/product_uuid tmpfs",)
    assert decision.next_memory == memory


def test_a_dmi_file_that_sysfs_does_not_serve_fails():
    # Arrange
    dmi_files = [{"path": "/sys/devices/virtual/dmi/id/product_uuid", "filesystem": "tmpfs", "kind": "regular file"}]

    # Act
    decision = decide_on_reading(build_hardware_identity_reading(dmi_files=dmi_files))

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == HardwareIdentityFinding.DMI_OVERLAID
    assert decision.next_memory == HardwareIdentityMemory()


def test_unreadable_dmi_identity_files_are_ok_and_nothing_is_remembered():
    # Arrange
    memory = remember_first_board()

    # Act
    decision = decide_on_reading(build_hardware_identity_reading(dmi_product_uuid="", dmi_board_serial=""), memory)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.dmi_identity_hash is None
    assert decision.next_memory == memory


def test_a_reported_card_that_no_kernel_list_names_fails():
    # Arrange
    cards = [build_card_wire(BUS_IDS[0], H100_UUIDS[0], 0), build_card_wire(BUS_IDS[1], OTHER_NODE_GPU_UUID, 1)]

    # Act
    decision = decide_on_reading(build_hardware_identity_reading(gpu_cards=cards, init_gpu_cards=cards))

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == HardwareIdentityFinding.GPU_SOURCES_DISAGREE


def test_a_reported_card_named_only_by_the_whole_list_under_the_init_root_is_ok():
    # Arrange
    reading = build_hardware_identity_reading(gpu_cards=build_card_wires(H100_UUIDS[:1]))

    # Act
    decision = decide_on_reading(reading)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.next_memory.record.gpu_uuids == (H100_UUIDS[0],)


def test_the_remembered_boot_ids_and_dmi_identities_are_bounded_and_the_oldest_go_first():
    # Arrange
    record = remember_first_board().record
    full_record = IdentityRecord(
        gpu_uuids=record.gpu_uuids,
        dmi_identity_hash=record.dmi_identity_hash,
        boot_ids=tuple(f"boot-{number}" for number in range(BOOT_HISTORY_MAX)),
        dmi_identity_hashes=(*(f"dmi-{number}" for number in range(DMI_HISTORY_MAX - 1)), record.dmi_identity_hash),
        recorded_at=CHECKED_AT,
    )

    # Act
    decision = decide_on_reading(build_hardware_identity_reading(**OTHER_BOARD), HardwareIdentityMemory(full_record))

    # Assert
    next_record = decision.next_memory.record
    assert len(next_record.boot_ids) == BOOT_HISTORY_MAX
    assert (next_record.boot_ids[0], next_record.boot_ids[-1]) == ("boot-1", BOOT_ID)
    assert len(next_record.dmi_identity_hashes) == DMI_HISTORY_MAX
    assert (next_record.dmi_identity_hashes[0], next_record.dmi_identity_hashes[-1]) == (
        "dmi-1",
        decision.evidence.dmi_identity_hash,
    )


def test_the_memory_reads_back_from_the_check_table():
    # Arrange
    record = remember_first_board().record
    hold = AlternationHold(held_since=CHECKED_AT, dmi_identity_hashes=("a" * 16, record.dmi_identity_hash))
    memory = HardwareIdentityMemory(record=record, hold=hold)
    check = HardwareIdentityCheck()
    saved_state = SchedulerCheckState(
        target_id=NODE.target_id,
        check_name=check.name,
        executor_id=NODE.executor_id,
        family=check.family,
        memory=dump_to_json_value(memory),
        next_due_at=datetime.fromtimestamp(CHECKED_AT, UTC),
    )

    # Act
    row = SchedulerCheckStateDao(checks=[check]).convert_state_to_row(saved_state)

    # Assert
    assert row.memory == memory
