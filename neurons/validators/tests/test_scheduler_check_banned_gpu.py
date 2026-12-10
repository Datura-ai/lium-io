"""DAH-8032: the banned_gpu rule on the machine specs and the hardware identity readings."""

from scheduler.checks.banned_gpu import BannedGpuCheck, BannedGpuEvidence, BannedGpuFailure
from scheduler.checks.base import Decision, Verdict
from scheduler.commands.hardware_identity import HardwareIdentityReading, ReadHardwareIdentity
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler_factories import NODE, build_check_input
from test_scheduler_hardware_identity import (
    BUS_IDS,
    OTHER_NODE_GPU_UUID,
    build_card_wire,
    build_hardware_identity_reading,
)
from test_scheduler_machine_specs import H100_UUIDS, build_machine_specs_reading, build_raw_machine_specs

from protocol.vc_protocol.compute_requests import RentedExecutorsResponse


def decide_on_banned_guids(banned_guids: list[str], reading: HardwareIdentityReading | None = None) -> Decision:
    # the machine specs report both H100 cards; the kernel lists the same two unless the test says otherwise
    readings = {
        ReadMachineSpecs: build_machine_specs_reading(build_raw_machine_specs()),
        ReadHardwareIdentity: reading or build_hardware_identity_reading(),
    }
    backend_data = RentedExecutorsResponse(executors={}, banned_guids=banned_guids)
    return BannedGpuCheck().decide_verdict(build_check_input(readings, backend_data=backend_data))


def test_the_needed_commands_are_the_machine_specs_and_the_hardware_identity():
    # Arrange / Act
    commands = BannedGpuCheck().get_needed_commands(NODE)

    # Assert
    assert commands == [ReadMachineSpecs(), ReadHardwareIdentity()]


def test_a_node_with_no_card_on_the_ban_list_is_ok():
    # Arrange / Act
    decision = decide_on_banned_guids([OTHER_NODE_GPU_UUID])

    # Assert
    assert decision == Decision(Verdict.OK, evidence=BannedGpuEvidence(kernel_view_would_ban=False))


def test_a_reported_card_on_the_ban_list_fails():
    # Arrange / Act
    decision = decide_on_banned_guids([H100_UUIDS[1]])

    # Assert
    assert decision == Decision(
        Verdict.FAILED, reason=BannedGpuFailure.GPU_BANNED, evidence=BannedGpuEvidence(kernel_view_would_ban=True)
    )


def test_a_card_only_the_kernel_lists_on_the_ban_list_fails():
    # Arrange
    cards = [build_card_wire(BUS_IDS[0], H100_UUIDS[0], 0), build_card_wire(BUS_IDS[1], OTHER_NODE_GPU_UUID, 1)]
    reading = build_hardware_identity_reading(gpu_cards=cards, init_gpu_cards=cards)

    # Act
    decision = decide_on_banned_guids([OTHER_NODE_GPU_UUID], reading)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == BannedGpuFailure.GPU_BANNED


def test_a_reported_card_on_the_ban_list_fails_without_a_kernel_list():
    # Arrange
    reading = build_hardware_identity_reading(gpu_cards=[], init_gpu_cards=[])

    # Act
    decision = decide_on_banned_guids([H100_UUIDS[0]], reading)

    # Assert
    assert decision == Decision(
        Verdict.FAILED, reason=BannedGpuFailure.GPU_BANNED, evidence=BannedGpuEvidence(kernel_view_would_ban=False)
    )
