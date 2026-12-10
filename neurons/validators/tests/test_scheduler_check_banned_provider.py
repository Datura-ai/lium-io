"""DAH-8032: the banned_provider rule on the machine specs and the hardware identity readings."""

import dataclasses

from scheduler.checks.banned_provider import BannedProviderCheck, BannedProviderEvidence, BannedProviderFailure
from scheduler.checks.base import Decision, Verdict
from scheduler.commands.hardware_identity import HardwareIdentityReading, ReadHardwareIdentity
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler_factories import NODE, build_check_input
from test_scheduler_hardware_identity import (
    BUS_IDS,
    GPUS_PATH_TMPFS_MOUNT,
    OTHER_NODE_GPU_UUID,
    RUNTIME_TMPFS_MOUNT,
    build_card_wire,
    build_hardware_identity_reading,
)
from test_scheduler_machine_specs import H100_UUIDS, build_machine_specs_reading, build_raw_machine_specs

from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.task.checks.banned_provider import KERNEL_VIEW_SOURCE_CONTAINER, KERNEL_VIEW_SOURCE_HOST

NODE_WITH_COLDKEY = dataclasses.replace(NODE, miner_coldkey="miner-coldkey")


def decide_on_ban_lists(reading: HardwareIdentityReading | None = None, **ban_lists: list[str]) -> Decision:
    # the machine specs report both H100 cards; the kernel lists the same two unless the test says otherwise
    readings = {
        ReadMachineSpecs: build_machine_specs_reading(build_raw_machine_specs()),
        ReadHardwareIdentity: reading or build_hardware_identity_reading(),
    }
    backend_data = RentedExecutorsResponse(executors={}, **ban_lists)
    check_input = build_check_input(readings, target=NODE_WITH_COLDKEY, backend_data=backend_data)
    return BannedProviderCheck().decide_verdict(check_input)


def test_the_needed_commands_are_the_machine_specs_and_the_hardware_identity():
    # Arrange / Act
    commands = BannedProviderCheck().get_needed_commands(NODE)

    # Assert
    assert commands == [ReadMachineSpecs(), ReadHardwareIdentity()]


def test_a_node_on_no_ban_list_is_ok_and_publishes_the_kernel_gpu_uuids():
    # Arrange / Act
    decision = decide_on_ban_lists(
        banned_hotkeys=["other-hotkey"], banned_coldkeys=["other-coldkey"], banned_provider_guids=[OTHER_NODE_GPU_UUID]
    )

    # Assert
    assert decision == Decision(
        Verdict.OK,
        evidence=BannedProviderEvidence(
            kernel_view_source=KERNEL_VIEW_SOURCE_HOST,
            kernel_gpu_foreign_mounts=(),
            reported_uuids_differ_from_kernel=False,
            kernel_view_would_ban=False,
        ),
        spec_values={"kernel_gpu_uuids": list(H100_UUIDS)},
    )


def test_a_banned_hotkey_fails():
    # Arrange / Act
    decision = decide_on_ban_lists(banned_hotkeys=[NODE.miner_hotkey])

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == BannedProviderFailure.PROVIDER_BANNED


def test_a_banned_coldkey_fails():
    # Arrange / Act
    decision = decide_on_ban_lists(banned_coldkeys=["miner-coldkey"])

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == BannedProviderFailure.PROVIDER_BANNED


def test_a_banned_executor_id_fails():
    # Arrange / Act
    decision = decide_on_ban_lists(banned_executor_ids=[NODE.executor_id])

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == BannedProviderFailure.PROVIDER_BANNED


def test_a_card_only_the_kernel_lists_on_the_provider_ban_list_fails():
    # Arrange
    cards = [build_card_wire(BUS_IDS[0], H100_UUIDS[0], 0), build_card_wire(BUS_IDS[1], OTHER_NODE_GPU_UUID, 1)]
    reading = build_hardware_identity_reading(gpu_cards=cards, init_gpu_cards=cards)

    # Act
    decision = decide_on_ban_lists(reading, banned_provider_guids=[OTHER_NODE_GPU_UUID])

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == BannedProviderFailure.PROVIDER_BANNED
    assert decision.evidence.reported_uuids_differ_from_kernel is True
    assert decision.evidence.kernel_view_would_ban is True


def test_a_foreign_mount_on_the_kernel_gpu_list_fails_and_publishes_no_kernel_gpu_uuids():
    # Arrange
    reading = build_hardware_identity_reading(gpu_mounts=[RUNTIME_TMPFS_MOUNT, GPUS_PATH_TMPFS_MOUNT])

    # Act
    decision = decide_on_ban_lists(reading)

    # Assert
    assert decision == Decision(
        Verdict.FAILED,
        reason=BannedProviderFailure.KERNEL_GPU_VIEW_OVERLAID,
        evidence=BannedProviderEvidence(
            kernel_view_source=KERNEL_VIEW_SOURCE_CONTAINER,
            kernel_gpu_foreign_mounts=("/proc/driver/nvidia/gpus tmpfs",),
            reported_uuids_differ_from_kernel=False,
            kernel_view_would_ban=False,
        ),
        spec_values=None,
    )


def test_a_node_without_a_kernel_list_is_ok_and_is_matched_on_the_reported_cards():
    # Arrange
    reading = build_hardware_identity_reading(gpu_cards=[], init_gpu_cards=[])

    # Act
    allowed = decide_on_ban_lists(reading)
    banned = decide_on_ban_lists(reading, banned_provider_guids=[H100_UUIDS[0]])

    # Assert
    assert (allowed.verdict, allowed.spec_values) == (Verdict.OK, None)
    assert banned.verdict is Verdict.FAILED
