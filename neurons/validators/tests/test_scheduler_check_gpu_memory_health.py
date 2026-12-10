"""DAH-8032: the gpu_memory_health rule on the GPU health reading, with the wave's state carried in its memory."""

from datetime import UTC, datetime

from scheduler.checks.base import Decision, Verdict
from scheduler.checks.gpu_memory_health import (
    GpuMemoryHealthCheck,
    GpuMemoryHealthFailure,
    GpuMemoryHealthMemory,
    GpuMemoryHealthUnknown,
)
from scheduler.commands.gpu_health import ReadGpuHealth
from scheduler_factories import CHECKED_AT, NODE, build_check_input
from test_scheduler_gpu_health import BOOT_ID, NO_DRIVER_WIRE, build_gpu_health_reading, build_gpu_health_wire

from core.config import settings
from daos.scheduler_check_state import SchedulerCheckStateDao, dump_to_json_value
from models.scheduler_check_state import SchedulerCheckState
from services.task.checks.gpu_memory_health import CARD_HEALTH_TTL_SECONDS, RESET_REQUIRED_STREAK_LIMIT

FIRST_GPU_UUID = "GPU-11111111-1111-1111-1111-111111111111"
OTHER_BOOT_ID = "66666666-7777-8888-9999-000000000000"
# the card of the wave's own test: 1 uncorrectable ECC error, a pending row remap and "Drain and Reset"
BROKEN_CARD = {
    "ecc": {"uncorrected_volatile": 1},
    "remapped_rows": {"corrected": 0, "uncorrected": 1, "pending": True, "failure": False},
    "recovery_action": 4,
}
RESET_ASKED_CARD = {"recovery_action": 1}
RESET_ASKED_WARNING = f"gpu 0 ({FIRST_GPU_UUID}): NVML recovery action GPU_RESET required"
HARDWARE_XID_LINE = {
    "timestamp_s": 2000.25,
    "code": 62,
    "pci_bus": "0000:18:00",
    "text": "NVRM: Xid (PCI:0000:18:00): 62, pid=4242, name=python3",
}
# the fault quotes the line as `dmesg` prints it
HARDWARE_XID_FAULT = (
    f"gpu 0 ({FIRST_GPU_UUID}): new NVRM Xid on a probed GPU: [2000.250000] {HARDWARE_XID_LINE['text']}"
)


def decide_on_first_card(
    first_card: dict | None = None,
    memory: GpuMemoryHealthMemory | None = None,
    *,
    new_xid_lines: tuple[dict, ...] = (),
    boot_id: str = BOOT_ID,
    checked_at: float = CHECKED_AT,
) -> Decision:
    # liumd's sample with the given keys of its first card changed; both cards are healthy as sampled
    wire = build_gpu_health_wire()
    changed_keys = first_card or {}
    wire["gpus"][0].update({**changed_keys, "ecc": {**wire["gpus"][0]["ecc"], **changed_keys.get("ecc", {})}})
    wire["kernel"]["xid_lines"].extend(new_xid_lines)
    wire["kernel"]["boot_id"] = boot_id
    return decide_on_wire(wire, memory, checked_at)


def decide_on_wire(wire: dict, memory: GpuMemoryHealthMemory | None = None, checked_at: float = CHECKED_AT) -> Decision:
    readings = {ReadGpuHealth: build_gpu_health_reading(wire)}
    return GpuMemoryHealthCheck().decide_verdict(build_check_input(readings, memory=memory, checked_at=checked_at))


def test_healthy_cards_are_ok():
    # Act
    decision = decide_on_first_card()

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.flags == ()
    assert decision.evidence.warnings == ()
    assert decision.next_memory.reset_required_streak_by_card == {}


def test_a_card_nvml_reports_broken_fails_with_each_standing_fault_flagged():
    # Act
    decision = decide_on_first_card(BROKEN_CARD)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason is GpuMemoryHealthFailure.GPU_MEMORY_REPORTED_BROKEN
    assert decision.evidence.flags == (
        f"gpu 0 ({FIRST_GPU_UUID}): 1 uncorrected ECC error(s) since the driver loaded",
        f"gpu 0 ({FIRST_GPU_UUID}): row remap pending (needs a GPU reset)",
        f"gpu 0 ({FIRST_GPU_UUID}): NVML recovery action DRAIN_AND_RESET required",
    )
    assert decision.evidence.reset_required_streak is None


def test_a_failed_row_remap_fails():
    # Arrange
    failed_remap = {"remapped_rows": {"corrected": 1, "uncorrected": 0, "pending": False, "failure": True}}

    # Act
    decision = decide_on_first_card(failed_remap)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.evidence.flags == (f"gpu 0 ({FIRST_GPU_UUID}): row remap failed",)


def test_a_broken_card_is_ok_with_its_flags_when_enforcement_is_off(monkeypatch):
    # Arrange
    monkeypatch.setattr(settings, "GPU_MEMORY_HEALTH_ENFORCEMENT_ENABLED", False)

    # Act
    decision = decide_on_first_card(BROKEN_CARD)

    # Assert
    assert decision.verdict is Verdict.OK
    assert len(decision.evidence.flags) == 3


def test_a_recovery_action_from_correctable_errors_alone_is_ok_with_a_warning():
    # Act
    decision = decide_on_first_card(RESET_ASKED_CARD)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.flags == ()
    assert decision.evidence.warnings == (RESET_ASKED_WARNING,)
    assert decision.next_memory.reset_required_streak_by_card == {FIRST_GPU_UUID: 1}


def test_a_recovery_action_still_required_at_the_streak_limit_fails():
    # Arrange
    memory = None
    for _ in range(RESET_REQUIRED_STREAK_LIMIT - 1):
        earlier_decision = decide_on_first_card(RESET_ASKED_CARD, memory)
        memory = earlier_decision.next_memory

    # Act
    decision = decide_on_first_card(RESET_ASKED_CARD, memory)

    # Assert
    assert earlier_decision.verdict is Verdict.OK
    assert decision.verdict is Verdict.FAILED
    assert decision.reason is GpuMemoryHealthFailure.GPU_RECOVERY_ACTION_STILL_REQUIRED
    assert decision.evidence.flags == (RESET_ASKED_WARNING,)
    assert decision.evidence.reset_required_streak == RESET_REQUIRED_STREAK_LIMIT


def test_a_read_naming_the_card_clean_ends_its_reset_streak():
    # Arrange
    memory = decide_on_first_card(RESET_ASKED_CARD).next_memory

    # Act
    decision = decide_on_first_card(memory=memory)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.next_memory.reset_required_streak_by_card == {}


def test_a_card_whose_recovery_action_is_not_read_keeps_its_reset_streak():
    # Arrange
    memory = decide_on_first_card(RESET_ASKED_CARD).next_memory

    # Act
    decision = decide_on_first_card({"recovery_action": None}, memory)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.next_memory.reset_required_streak_by_card == {FIRST_GPU_UUID: 1}


def test_a_host_whose_nvml_did_not_load_is_unknown_and_keeps_the_memory():
    # Arrange
    memory = decide_on_first_card(RESET_ASKED_CARD, checked_at=CHECKED_AT - 60).next_memory

    # Act
    decision = decide_on_wire(NO_DRIVER_WIRE, memory)

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason is GpuMemoryHealthUnknown.GPU_MEMORY_HEALTH_NOT_READ
    assert decision.evidence.nvml_error.startswith("libnvidia-ml.so")
    assert decision.next_memory.card_health == memory.card_health
    assert decision.next_memory.reset_required_streak_by_card == {FIRST_GPU_UUID: 1}
    assert decision.next_memory.decided_at == CHECKED_AT


def test_a_read_that_lost_a_card_is_unknown():
    # Arrange
    wire = build_gpu_health_wire()
    del wire["gpus"][1]
    wire["nvml"]["error"] = "NVMLError(15)"

    # Act
    decision = decide_on_wire(wire)

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason is GpuMemoryHealthUnknown.GPU_MEMORY_HEALTH_NOT_READ


def test_the_first_read_judges_no_xid_line_and_keeps_the_last_kernel_time():
    # Act
    decision = decide_on_first_card()

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.card_faults == ()
    assert decision.next_memory.card_health.xid_after == 900.5
    assert decision.next_memory.card_health.boot_id == BOOT_ID


def test_a_new_hardware_xid_on_a_card_is_held_without_changing_the_verdict():
    # Arrange
    memory = decide_on_first_card().next_memory

    # Act
    decision = decide_on_first_card(memory=memory, new_xid_lines=(HARDWARE_XID_LINE,))

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.card_faults == (HARDWARE_XID_FAULT,)
    assert decision.next_memory.card_health.held == [HARDWARE_XID_FAULT]
    assert decision.next_memory.card_health.xid_after == HARDWARE_XID_LINE["timestamp_s"]


def test_a_held_card_fault_stays_on_the_next_read_of_the_same_boot():
    # Arrange
    first_memory = decide_on_first_card().next_memory
    held_memory = decide_on_first_card(memory=first_memory, new_xid_lines=(HARDWARE_XID_LINE,)).next_memory

    # Act
    decision = decide_on_first_card(memory=held_memory, new_xid_lines=(HARDWARE_XID_LINE,))

    # Assert
    assert decision.evidence.card_faults == (HARDWARE_XID_FAULT,)


def test_a_held_card_fault_is_over_after_a_host_reboot():
    # Arrange
    first_memory = decide_on_first_card().next_memory
    held_memory = decide_on_first_card(memory=first_memory, new_xid_lines=(HARDWARE_XID_LINE,)).next_memory
    rebooted_wire = build_gpu_health_wire()
    rebooted_wire["kernel"] = {"boot_id": OTHER_BOOT_ID, "xid_lines": [], "error": None}

    # Act
    decision = decide_on_wire(rebooted_wire, held_memory)

    # Assert
    assert decision.evidence.card_faults == ()
    assert decision.next_memory.card_health.held == []
    assert decision.next_memory.card_health.boot_id == OTHER_BOOT_ID


def test_a_kernel_log_that_was_not_read_judges_no_xid_line_and_keeps_the_kernel_time():
    # Arrange
    memory = decide_on_first_card().next_memory
    unread_log_wire = build_gpu_health_wire()
    unread_log_wire["kernel"] = {"boot_id": BOOT_ID, "xid_lines": [], "error": "/dev/kmsg: Permission denied"}

    # Act
    decision = decide_on_wire(unread_log_wire, memory)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.card_faults == ()
    assert decision.next_memory.card_health.xid_after == 900.5


def test_the_card_health_is_forgotten_after_its_ttl():
    # Arrange
    first_memory = decide_on_first_card(checked_at=CHECKED_AT - CARD_HEALTH_TTL_SECONDS).next_memory

    # Act
    decision = decide_on_first_card(memory=first_memory, new_xid_lines=(HARDWARE_XID_LINE,))

    # Assert
    assert decision.evidence.card_faults == ()
    assert decision.next_memory.card_health.xid_after == HARDWARE_XID_LINE["timestamp_s"]


def test_the_memory_read_back_from_the_table_is_the_same():
    # Arrange
    first_memory = decide_on_first_card(RESET_ASKED_CARD).next_memory
    memory = decide_on_first_card(RESET_ASKED_CARD, first_memory, new_xid_lines=(HARDWARE_XID_LINE,)).next_memory
    check = GpuMemoryHealthCheck()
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
    assert memory.card_health.held and memory.card_health.reset_marks and memory.reset_required_streak_by_card
    assert row.memory == memory
