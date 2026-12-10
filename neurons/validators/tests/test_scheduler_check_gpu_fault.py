"""DAH-8032: the gpu_fault rule on the GPU fault reading, with the wave's run of answers without a verdict in its memory."""

from unittest.mock import MagicMock

import scheduler.construct as scheduler_construct
from core.config import settings
from scheduler.checks.base import Decision, Family, TargetKind, Verdict
from scheduler.checks.gpu_fault import GpuFaultCheck, GpuFaultFailure, GpuFaultMemory, GpuFaultUnknown
from scheduler.checks.pinned_memory import PinnedMemoryCheck
from scheduler.commands.gpu_fault import ProbeGpuFault
from scheduler.construct import construct_scheduler
from scheduler_factories import NODE, build_check_input
from test_scheduler_gpu_fault import (
    FIRST_CARD_BUS,
    NO_DRIVER_WIRE,
    XID_LINE_WIRE,
    build_card_wire,
    build_device_wire,
    build_gpu_fault_reading,
    build_gpu_fault_wire,
    build_nvml_snapshot_wire,
    build_stopped_device_wire,
    build_unread_nvml_snapshot_wire,
)

from services.task.checks.gpu_fault_probe import MAX_FAULT_CHARS, MAX_NVML_GPUS, PROBE_SECONDS, UNKNOWN_STREAK_LIMIT

WRONG_GATHER = build_stopped_device_wire(
    1, "fault", "gather: 3 of 134217728 elements wrong", fault="gather_mismatch"
)
HUNG_IN_KERNELS = build_stopped_device_wire(
    1, "error", "hung in kernels: no result after 39s", error_kind="worker_hung", elapsed_s=None
)
BUSY_CARD = build_stopped_device_wire(
    0,
    "error",
    "not enough free VRAM: 227 MB free, 1024 MB reserved, the smallest working set is 16 MB",
    error_kind="not_enough_free_vram",
)
OTHER_CARD_BUS = "0000:af:00"
ONE_STEP_BEFORE_THE_LIMIT = GpuFaultMemory(unknown_streak=UNKNOWN_STREAK_LIMIT - 1)


def decide_on_wire(wire: dict, memory: GpuFaultMemory | None = None) -> Decision:
    readings = {ProbeGpuFault: build_gpu_fault_reading(wire)}
    return GpuFaultCheck().decide_verdict(build_check_input(readings, memory=memory))


def decide_on_devices(devices: list[dict], memory: GpuFaultMemory | None = None, **changed_fields) -> Decision:
    return decide_on_wire(build_gpu_fault_wire(devices, **changed_fields), memory)


def build_xid_wire(new_lines: list[dict]) -> dict:
    return {"available": True, "error": None, "count": len(new_lines), "last": new_lines, "new_lines": new_lines}


def test_the_needed_command_is_the_fault_probe_with_the_waves_seconds():
    # Act
    commands = GpuFaultCheck().get_needed_commands(NODE)

    # Assert
    assert commands == [ProbeGpuFault(seconds=PROBE_SECONDS, hang_in_kernels_is_fault=False)]


def test_the_check_runs_on_idle_nodes_in_the_gpu_family_with_the_start_blockers_of_the_pinned_memory_check():
    # Arrange / Act
    check = GpuFaultCheck()

    # Assert
    assert check.family is Family.GPU
    assert check.target_kind is TargetKind.IDLE_NODE
    assert check.memory_type is GpuFaultMemory
    assert check.start_blockers == PinnedMemoryCheck.start_blockers


def test_cards_whose_rounds_all_verify_are_ok_with_the_waves_summary_as_evidence():
    # Act
    decision = decide_on_devices([build_device_wire(0), build_device_wire(1)])

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.reason is None
    assert decision.next_memory == GpuFaultMemory()
    assert decision.evidence.probe["status"] == "ok"
    assert [device["rounds"] for device in decision.evidence.probe["devices"]] == [7, 7]
    assert decision.evidence.probe["nvml_after"]["available"] is True


def test_a_card_that_returns_wrong_data_fails():
    # Act
    decision = decide_on_devices([build_device_wire(0), WRONG_GATHER])

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason is GpuFaultFailure.GPU_FAULT
    assert decision.evidence.error == "gpu 1: gather: 3 of 134217728 elements wrong"
    assert decision.evidence.probe["devices"][1]["status"] == "fault"


def test_a_fault_ends_the_run_of_answers_without_a_verdict():
    # Act
    decision = decide_on_devices([WRONG_GATHER], ONE_STEP_BEFORE_THE_LIMIT)

    # Assert
    assert decision.reason is GpuFaultFailure.GPU_FAULT
    assert decision.next_memory == GpuFaultMemory()


def test_a_new_xid_on_a_probed_card_fails_healthy_rounds_and_quotes_the_line():
    # Act
    decision = decide_on_devices([build_device_wire(0)], xid=build_xid_wire([XID_LINE_WIRE]))

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason is GpuFaultFailure.GPU_FAULT
    assert decision.evidence.error == f"new NVRM Xid on a probed GPU: [2000.250000] {XID_LINE_WIRE['text']}"
    assert decision.evidence.xid["count"] == 1


def test_a_new_xid_on_a_card_this_run_did_not_probe_is_not_this_nodes_fault():
    # Arrange
    text = XID_LINE_WIRE["text"].replace(FIRST_CARD_BUS, OTHER_CARD_BUS)
    xid_line_of_another_card = {**XID_LINE_WIRE, "pci_bus": OTHER_CARD_BUS, "text": text}

    # Act
    decision = decide_on_devices([build_device_wire(0)], xid=build_xid_wire([xid_line_of_another_card]))

    # Assert
    assert decision.verdict is Verdict.OK


def test_uncorrected_memory_errors_that_grew_across_the_run_fail_healthy_rounds():
    # Arrange
    card_after = build_card_wire(0, ecc={**build_card_wire(0)["ecc"], "uncorrected_volatile": 2})

    # Act
    decision = decide_on_devices([build_device_wire(0)], nvml_after=build_nvml_snapshot_wire([card_after]))

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason is GpuFaultFailure.GPU_FAULT
    assert decision.evidence.error == "gpu 0: uncorrected ECC errors 0 -> 2"


def test_a_card_missing_from_nvml_after_the_run_fails():
    # Arrange
    devices = [build_device_wire(0), build_device_wire(1)]

    # Act
    decision = decide_on_devices(devices, nvml_after=build_nvml_snapshot_wire([build_card_wire(0)]))

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert "missing from the NVML snapshot after the run" in decision.evidence.error


def test_nvml_unread_after_healthy_rounds_is_unknown():
    # Arrange
    unread_after = build_unread_nvml_snapshot_wire("GPU health read hung for 10s")

    # Act
    decision = decide_on_devices([build_device_wire(0)], nvml_after=unread_after)

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason is GpuFaultUnknown.GPU_FAULT_PROBE_ERROR
    assert decision.evidence.error == "NVML after the run: GPU health read hung for 10s"
    assert decision.next_memory == GpuFaultMemory(unknown_streak=1)


def test_a_probe_that_could_not_run_is_unknown_and_counted():
    # Act
    decision = decide_on_wire(NO_DRIVER_WIRE)

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason is GpuFaultUnknown.GPU_FAULT_PROBE_ERROR
    assert decision.evidence.error == NO_DRIVER_WIRE["error"]
    assert decision.next_memory == GpuFaultMemory(unknown_streak=1)


def test_a_card_still_in_its_kernels_at_the_nodes_deadline_is_unknown():
    # Act
    decision = decide_on_devices([build_device_wire(0), HUNG_IN_KERNELS])

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.evidence.error == "gpu 1: hung in kernels: no result after 39s"


def test_answers_without_a_verdict_in_a_row_up_to_the_waves_limit_fail_with_their_own_reason():
    # Act
    decision = decide_on_wire(NO_DRIVER_WIRE, ONE_STEP_BEFORE_THE_LIMIT)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason is GpuFaultFailure.GPU_FAULT_PROBE_NO_VERDICT_STREAK
    assert decision.evidence.unknown_streak == UNKNOWN_STREAK_LIMIT
    assert decision.evidence.error.endswith(f"checks in a row: {NO_DRIVER_WIRE['error']}")
    assert decision.next_memory == GpuFaultMemory(unknown_streak=UNKNOWN_STREAK_LIMIT)


def test_the_run_of_answers_without_a_verdict_grows_one_per_check_from_an_empty_memory():
    # Arrange
    memory = None
    verdicts = []

    # Act
    for _ in range(UNKNOWN_STREAK_LIMIT):
        decision = decide_on_wire(NO_DRIVER_WIRE, memory)
        memory = decision.next_memory
        verdicts.append(decision.verdict)

    # Assert
    assert verdicts == [Verdict.UNKNOWN] * (UNKNOWN_STREAK_LIMIT - 1) + [Verdict.FAILED]


def test_healthy_rounds_end_the_run_of_answers_without_a_verdict():
    # Act
    decision = decide_on_devices([build_device_wire(0)], ONE_STEP_BEFORE_THE_LIMIT)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.next_memory == GpuFaultMemory()


def test_a_card_too_busy_to_probe_is_unknown_and_leaves_the_run_as_it_was():
    # Act
    decision = decide_on_devices([BUSY_CARD, build_device_wire(1)], ONE_STEP_BEFORE_THE_LIMIT)

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason is GpuFaultUnknown.GPU_FAULT_PROBE_CARD_BUSY
    assert decision.next_memory == ONE_STEP_BEFORE_THE_LIMIT


def test_a_busy_card_beside_a_silent_one_is_counted():
    # Act
    decision = decide_on_devices([BUSY_CARD, HUNG_IN_KERNELS])

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason is GpuFaultUnknown.GPU_FAULT_PROBE_ERROR
    assert decision.next_memory == GpuFaultMemory(unknown_streak=1)


def test_the_node_written_lists_and_texts_are_cut_in_the_evidence():
    # Arrange
    long_error = "x" * (MAX_FAULT_CHARS + 50)
    devices = [
        build_stopped_device_wire(index, "fault", long_error, fault="chase_mismatch")
        for index in range(MAX_NVML_GPUS + 4)
    ]

    # Act
    decision = decide_on_devices(devices)

    # Assert
    assert len(decision.evidence.probe["devices"]) == MAX_NVML_GPUS
    assert len(decision.evidence.probe["devices"][0]["error"]) == MAX_FAULT_CHARS
    assert all(len(fault) == MAX_FAULT_CHARS for fault in decision.evidence.probe["faults"])


def test_the_constructed_scheduler_runs_the_fault_probe_only_with_the_gpu_checks_setting_on(monkeypatch):
    # Arrange
    mocks = {name: MagicMock() for name in ("backend_client", "miner_service", "subtensor_client", "keypair")}
    scheduler_without_gpu_checks = construct_scheduler(**mocks)
    monkeypatch.setattr(settings, "SCHEDULER_GPU_CHECKS_ENABLED", True)
    monkeypatch.setattr(scheduler_construct, "ValidationService", MagicMock())
    monkeypatch.setattr(scheduler_construct, "VerifyXValidationService", MagicMock())

    # Act
    scheduler = construct_scheduler(**mocks)

    # Assert
    assert GpuFaultCheck not in [type(check) for check in scheduler_without_gpu_checks.checks]
    assert GpuFaultCheck in [type(check) for check in scheduler.checks]
