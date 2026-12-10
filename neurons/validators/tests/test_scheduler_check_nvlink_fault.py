"""DAH-8032: the nvlink_fault rule on the board the specs name and the multicast probe's answer."""

import pytest
from scheduler.checks.base import Decision, Family, StartBlocker, TargetKind, Verdict
from scheduler.checks.nvlink_fault import (
    ADD_DEVICE_FUNCTION,
    CUDA_ERROR_UNKNOWN,
    NvlinkFaultCheck,
    NvlinkFaultEvidence,
    NvlinkFaultFailure,
    NvlinkFaultUnknown,
)
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.commands.nvlink import NvlinkBoardProbe, NvlinkProbeStatus, ProbeNvlinkMulticastOnNvlinkBoard
from scheduler_factories import NODE, build_check_input
from test_nvlink_fault_check import nvlink_board, sxm_board
from test_scheduler_nvlink import (
    NO_DRIVER_WIRE,
    OK_WIRE,
    build_failed_call_wire,
    build_machine_specs,
    build_nvlink_reading,
)

from services.task.checks.nvlink_fault import ADD_DEVICE_UNKNOWN_ERROR, MAX_CHARS

ADD_DEVICE_UNKNOWN_WIRE = build_failed_call_wire("error", ADD_DEVICE_FUNCTION, CUDA_ERROR_UNKNOWN, "CUDA_ERROR_UNKNOWN")
BIND_FAULT_WIRE = build_failed_call_wire("fault", "cuMulticastBindMem", 401, "CUDA_ERROR_ILLEGAL_STATE")
UNSUPPORTED_WIRE = {**OK_WIRE, "status": "unsupported", "gpus": None, "size_mb": None, "error": "1 GPU(s)"}
FOUR_CARD_NVLINK_BOARD = nvlink_board(count=4)


def decide_on_board(specs: dict, probe_wire: dict | None) -> Decision:
    # a board the specs name, with the probe's answer when the probe was sent
    reading = None if probe_wire is None else build_nvlink_reading(probe_wire)
    readings = {
        ReadMachineSpecs: build_machine_specs(specs),
        ProbeNvlinkMulticastOnNvlinkBoard: NvlinkBoardProbe(reading=reading),
    }
    return NvlinkFaultCheck().decide_verdict(build_check_input(readings))


def test_the_needed_commands_are_the_specs_and_the_probe_built_from_them():
    # Act
    commands = NvlinkFaultCheck().get_needed_commands(NODE)

    # Assert
    assert commands == [ReadMachineSpecs(), ProbeNvlinkMulticastOnNvlinkBoard()]


def test_the_check_runs_on_idle_nodes_in_the_gpu_family_and_a_working_card_does_not_block_its_start():
    # Arrange / Act
    check = NvlinkFaultCheck()

    # Assert
    assert check.family is Family.GPU
    assert check.target_kind is TargetKind.IDLE_NODE
    assert StartBlocker.RENTAL_CONTAINER_PRESENT in check.start_blockers
    assert StartBlocker.GPU_BUSY not in check.start_blockers


def test_a_board_that_binds_every_card_is_ok():
    # Act
    decision = decide_on_board(nvlink_board(), OK_WIRE)

    # Assert
    assert decision == Decision(
        Verdict.OK, evidence=NvlinkFaultEvidence(probe_status=NvlinkProbeStatus.OK, gpus=8, size_mb=2)
    )


def test_a_probe_fault_fails_with_the_call_and_its_code_as_evidence():
    # Act
    decision = decide_on_board(FOUR_CARD_NVLINK_BOARD, BIND_FAULT_WIRE)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason is NvlinkFaultFailure.NVLINK_FAULT
    assert decision.evidence.cuda_error.function == "cuMulticastBindMem"
    assert decision.evidence.cuda_error.code == 401


def test_a_board_not_probed_is_ok():
    # Act
    decision = decide_on_board({"interconnect": {"nvlink": False, "pcie_class": "SYS"}}, None)

    # Assert
    assert decision == Decision(Verdict.OK, evidence=NvlinkFaultEvidence())


def test_a_full_sxm_board_without_nvlink_fails_without_a_probe():
    # Act
    decision = decide_on_board(sxm_board(name="NVIDIA H200"), None)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason is NvlinkFaultFailure.NVLINK_MISSING
    assert decision.evidence.missing_nvlink["gpu_name"] == "NVIDIA H200"
    assert decision.evidence.missing_nvlink["gpu_count"] == 8


def test_an_sxm_on_pcie_adapter_build_without_nvlink_is_ok():
    # Act
    decision = decide_on_board(sxm_board(), None)

    # Assert
    assert decision.verdict is Verdict.OK


def test_the_add_device_unknown_error_on_a_full_sxm_board_fails():
    # Act
    decision = decide_on_board(nvlink_board(), ADD_DEVICE_UNKNOWN_WIRE)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason is NvlinkFaultFailure.NVLINK_MULTICAST_FAILED


def test_the_call_and_the_code_are_the_ones_the_wave_matches_as_text():
    # Arrange / Act
    wave_error_line = ADD_DEVICE_UNKNOWN_ERROR

    # Assert
    assert wave_error_line.endswith(f"{ADD_DEVICE_FUNCTION} -> CUresult {CUDA_ERROR_UNKNOWN}")


@pytest.mark.parametrize(
    ("specs", "probe_wire"),
    [
        (FOUR_CARD_NVLINK_BOARD, ADD_DEVICE_UNKNOWN_WIRE),
        (nvlink_board(), build_failed_call_wire("error", "cuMulticastCreate", CUDA_ERROR_UNKNOWN, "CUDA_ERROR_UNKNOWN")),
        (nvlink_board(), build_failed_call_wire("error", ADD_DEVICE_FUNCTION, 2, "CUDA_ERROR_OUT_OF_MEMORY")),
        (nvlink_board(), NO_DRIVER_WIRE),
    ],
)
def test_any_other_probe_error_is_unknown(specs, probe_wire):
    # Act
    decision = decide_on_board(specs, probe_wire)

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason is NvlinkFaultUnknown.NVLINK_PROBE_ERROR
    assert decision.evidence.probe_status is NvlinkProbeStatus.ERROR


def test_a_board_whose_cards_or_driver_have_no_multicast_is_ok():
    # Act
    decision = decide_on_board(nvlink_board(), UNSUPPORTED_WIRE)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.probe_status is NvlinkProbeStatus.UNSUPPORTED
    assert decision.evidence.error == "1 GPU(s)"


def test_the_error_text_of_the_node_is_cut_in_the_evidence():
    # Arrange
    long_error_wire = {**NO_DRIVER_WIRE, "error": "x" * (MAX_CHARS + 50)}

    # Act
    decision = decide_on_board(nvlink_board(), long_error_wire)

    # Assert
    assert len(decision.evidence.error) == MAX_CHARS
