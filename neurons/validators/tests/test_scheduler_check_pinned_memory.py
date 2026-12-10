"""DAH-8032: the pinned_memory rule on the pinned memory reading, and the registration of the two GPU probes."""

from unittest.mock import MagicMock

import scheduler.construct as scheduler_construct
from core.config import settings
from scheduler.checks.base import Decision, Family, StartBlocker, TargetKind, Verdict
from scheduler.checks.nvlink_fault import NvlinkFaultCheck
from scheduler.checks.pinned_memory import PinnedMemoryCheck, PinnedMemoryFailure, PinnedMemoryUnknown
from scheduler.commands.pinned_memory import PinnedFaultKind, PinnedProbeStatus, ProbePinnedMemory
from scheduler.construct import construct_scheduler
from scheduler_factories import NODE, build_check_input
from test_scheduler_pinned_memory import (
    NO_DRIVER_WIRE,
    build_device_wire,
    build_faulted_device_wire,
    build_pinned_memory_reading,
    build_pinned_memory_wire,
)

from services.task.checks.pinned_memory_probe import MAX_FAULT_CHARS, MAX_GPUS

HUNG_COPY = build_faulted_device_wire(1, "worker_hung_during_copy", "worker hung during copy")
CORRUPTED_COPY = build_faulted_device_wire(
    2, "data_corrupted", "pinned H2D/D2H round trip: data corrupted; 1 of 64 MB chunks differ"
)
BROKEN_GPU_AT_THE_DEVICE_COUNT_WIRE = {
    **build_pinned_memory_wire([]),
    "status": "fault",
    "faults": ["cuInit -> CUDA_ERROR_UNKNOWN (999)"],
    "cuda_error": {"function": "cuInit", "code": 999, "name": "CUDA_ERROR_UNKNOWN"},
}


def decide_on_wire(wire: dict) -> Decision:
    readings = {ProbePinnedMemory: build_pinned_memory_reading(wire)}
    return PinnedMemoryCheck().decide_verdict(build_check_input(readings))


def decide_on_devices(devices: list[dict]) -> Decision:
    return decide_on_wire(build_pinned_memory_wire(devices))


def test_the_needed_command_is_the_pinned_memory_probe():
    # Act
    commands = PinnedMemoryCheck().get_needed_commands(NODE)

    # Assert
    assert commands == [ProbePinnedMemory()]


def test_the_check_runs_on_idle_nodes_in_the_gpu_family_and_a_busy_card_blocks_its_start():
    # Arrange / Act
    check = PinnedMemoryCheck()

    # Assert
    assert check.family is Family.GPU
    assert check.target_kind is TargetKind.IDLE_NODE
    assert StartBlocker.RENTAL_CONTAINER_PRESENT in check.start_blockers
    assert StartBlocker.GPU_BUSY in check.start_blockers


def test_cards_whose_pattern_survives_are_ok_with_the_cards_as_evidence():
    # Act
    decision = decide_on_devices([build_device_wire(0), build_device_wire(1)])

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.reason is None
    assert [device.copy_ms for device in decision.evidence.devices] == [11.42, 11.42]
    assert decision.evidence.tee.gpu_cc_mode == "CC status: OFF"


def test_a_card_that_returns_wrong_data_fails():
    # Act
    decision = decide_on_devices([build_device_wire(0), CORRUPTED_COPY])

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason is PinnedMemoryFailure.PINNED_COPY_FAULT
    assert decision.evidence.faults == (f"gpu 2: {CORRUPTED_COPY['error']}",)
    assert decision.evidence.devices[1].fault is PinnedFaultKind.DATA_CORRUPTED


def test_cards_whose_only_fault_is_a_copy_that_never_finished_fail_with_their_own_reason():
    # Act
    decision = decide_on_devices([build_device_wire(0), HUNG_COPY])

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason is PinnedMemoryFailure.PINNED_COPY_HUNG


def test_a_hung_copy_beside_another_fault_is_the_plain_fault():
    # Act
    decision = decide_on_devices([HUNG_COPY, CORRUPTED_COPY])

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason is PinnedMemoryFailure.PINNED_COPY_FAULT


def test_a_broken_gpu_named_by_the_device_count_fails_with_no_card_listed():
    # Act
    decision = decide_on_wire(BROKEN_GPU_AT_THE_DEVICE_COUNT_WIRE)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason is PinnedMemoryFailure.PINNED_COPY_FAULT
    assert decision.evidence.devices == ()


def test_a_fault_is_ok_with_its_evidence_when_the_check_is_disabled(monkeypatch):
    # Arrange
    monkeypatch.setattr(settings, "PINNED_MEMORY_PROBE_CHECK_ENABLED", False)

    # Act
    decision = decide_on_devices([CORRUPTED_COPY])

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.status is PinnedProbeStatus.FAULT


def test_a_probe_that_could_not_run_is_unknown():
    # Act
    decision = decide_on_wire(NO_DRIVER_WIRE)

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason is PinnedMemoryUnknown.PINNED_MEMORY_PROBE_ERROR
    assert decision.evidence.error == NO_DRIVER_WIRE["error"]


def test_a_card_that_could_not_be_set_up_beside_healthy_ones_is_unknown():
    # Arrange
    card_stuck_in_setup = build_device_wire(
        1, status="error", name=None, error="worker hung during setup", error_kind="worker_hung"
    )

    # Act
    decision = decide_on_devices([build_device_wire(0), card_stuck_in_setup])

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.evidence.error == "gpu 1: worker hung during setup"


def test_the_node_written_lists_and_texts_are_cut_in_the_evidence():
    # Arrange
    long_error = "x" * (MAX_FAULT_CHARS + 50)
    devices = [build_faulted_device_wire(index, "data_corrupted", long_error) for index in range(MAX_GPUS + 4)]

    # Act
    decision = decide_on_devices(devices)

    # Assert
    assert len(decision.evidence.devices) == MAX_GPUS
    assert len(decision.evidence.devices[0].error) == MAX_FAULT_CHARS
    assert all(len(fault) == MAX_FAULT_CHARS for fault in decision.evidence.faults)


def test_the_constructed_scheduler_runs_both_gpu_probes_only_with_the_gpu_checks_setting_on(monkeypatch):
    # Arrange
    mocks = {name: MagicMock() for name in ("backend_client", "miner_service", "subtensor_client", "keypair")}
    scheduler_without_gpu_checks = construct_scheduler(**mocks)
    monkeypatch.setattr(settings, "SCHEDULER_GPU_CHECKS_ENABLED", True)
    monkeypatch.setattr(scheduler_construct, "ValidationService", MagicMock())
    monkeypatch.setattr(scheduler_construct, "VerifyXValidationService", MagicMock())

    # Act
    scheduler = construct_scheduler(**mocks)

    # Assert
    assert Family.GPU not in {check.family for check in scheduler_without_gpu_checks.checks}
    gpu_check_types = [type(check) for check in scheduler.checks if check.family is Family.GPU]
    assert gpu_check_types[-2:] == [NvlinkFaultCheck, PinnedMemoryCheck]
