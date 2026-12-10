"""DAH-8032: the gpu_kernel_count rule on the machine specs and the hardware identity readings."""

from scheduler.checks.base import Decision, Verdict
from scheduler.checks.gpu_kernel_count import GpuKernelCountCheck, KernelVerdict
from scheduler.commands.hardware_identity import HardwareIdentityReading, ReadHardwareIdentity
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler_factories import NODE, build_check_input
from test_scheduler_hardware_identity import (
    BUS_IDS,
    GPUS_PATH_TMPFS_MOUNT,
    OTHER_NODE_GPU_UUID,
    RUNTIME_TMPFS_MOUNT,
    build_card_wire,
    build_card_wires,
    build_hardware_identity_reading,
    build_reading_of_a_session_with_its_own_pid_namespace,
)
from test_scheduler_machine_specs import H100_UUIDS, build_machine_specs_reading, build_raw_machine_specs

from core.config import settings

ONE_CARD = build_card_wires(H100_UUIDS[:1])


def decide_on_reading(reading: HardwareIdentityReading) -> Decision:
    # the machine specs report both cards
    readings = {
        ReadMachineSpecs: build_machine_specs_reading(build_raw_machine_specs()),
        ReadHardwareIdentity: reading,
    }
    return GpuKernelCountCheck().decide_verdict(build_check_input(readings))


def test_the_needed_commands_are_the_machine_specs_and_the_hardware_identity():
    # Arrange / Act
    commands = GpuKernelCountCheck().get_needed_commands(NODE)

    # Assert
    assert commands == [ReadMachineSpecs(), ReadHardwareIdentity()]


def test_a_kernel_list_with_every_reported_card_is_ok():
    # Arrange / Act
    decision = decide_on_reading(build_hardware_identity_reading())

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.kernel_verdict is KernelVerdict.MATCH
    assert (decision.evidence.reported_gpu_count, decision.evidence.kernel_gpu_count) == (2, 2)


def test_a_kernel_list_shorter_than_the_reported_count_in_both_views_fails():
    # Arrange / Act
    decision = decide_on_reading(build_hardware_identity_reading(gpu_cards=ONE_CARD, init_gpu_cards=ONE_CARD))

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == KernelVerdict.COUNT_LOWER
    assert (decision.evidence.reported_gpu_count, decision.evidence.kernel_gpu_count) == (2, 1)


def test_a_short_session_list_fails_when_the_init_mount_table_is_the_session_own():
    # Arrange / Act
    decision = decide_on_reading(build_reading_of_a_session_with_its_own_pid_namespace(gpu_cards=ONE_CARD))

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == KernelVerdict.COUNT_LOWER


def test_a_short_session_list_is_ok_when_the_whole_list_under_the_init_root_has_the_reported_cards():
    # Arrange / Act
    decision = decide_on_reading(build_hardware_identity_reading(gpu_cards=ONE_CARD))

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.kernel_verdict is KernelVerdict.MATCH_HOST_VIEW


def test_a_kernel_list_of_the_reported_length_with_another_uuid_is_ok():
    # Arrange
    cards = [build_card_wire(BUS_IDS[0], H100_UUIDS[0], 0), build_card_wire(BUS_IDS[1], OTHER_NODE_GPU_UUID, 1)]

    # Act
    decision = decide_on_reading(build_hardware_identity_reading(gpu_cards=cards, init_gpu_cards=cards))

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.kernel_verdict is KernelVerdict.UUID_MISMATCH


def test_no_kernel_list_in_either_view_decides_nothing():
    # Arrange / Act
    decision = decide_on_reading(build_hardware_identity_reading(gpu_cards=[], init_gpu_cards=[]))

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason == KernelVerdict.NOT_EVALUATED
    assert decision.evidence.kernel_gpu_count is None


def test_a_short_list_under_the_init_root_with_no_session_list_is_ok_while_its_enforcement_is_off():
    # Arrange / Act
    decision = decide_on_reading(build_hardware_identity_reading(gpu_cards=[], init_gpu_cards=ONE_CARD))

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.kernel_verdict is KernelVerdict.COUNT_LOWER_HOST_VIEW


def test_a_short_list_under_the_init_root_with_no_session_list_fails_while_its_enforcement_is_on(monkeypatch):
    # Arrange
    monkeypatch.setattr(settings, "GPU_KERNEL_COUNT_HOST_FALLBACK_ENFORCEMENT_ENABLED", True)

    # Act
    decision = decide_on_reading(build_hardware_identity_reading(gpu_cards=[], init_gpu_cards=ONE_CARD))

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == KernelVerdict.COUNT_LOWER_HOST_VIEW


def test_a_reported_card_the_kernel_lookup_lacks_behind_a_foreign_mount_fails_as_unattachable():
    # Arrange
    reading = build_hardware_identity_reading(
        gpu_mounts=[RUNTIME_TMPFS_MOUNT, GPUS_PATH_TMPFS_MOUNT], init_gpu_cards=ONE_CARD
    )

    # Act
    decision = decide_on_reading(reading)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == KernelVerdict.UNATTACHABLE
    assert decision.evidence.unattachable_uuids == (H100_UUIDS[1],)
    assert decision.evidence.kernel_gpu_foreign_mounts == ("/proc/driver/nvidia/gpus tmpfs",)


def test_a_switched_off_check_is_ok_whatever_the_kernel_lists(monkeypatch):
    # Arrange
    monkeypatch.setattr(settings, "GPU_KERNEL_COUNT_CHECK_ENABLED", False)

    # Act
    decision = decide_on_reading(build_hardware_identity_reading(gpu_cards=ONE_CARD, init_gpu_cards=ONE_CARD))

    # Assert
    assert decision == Decision(Verdict.OK)
