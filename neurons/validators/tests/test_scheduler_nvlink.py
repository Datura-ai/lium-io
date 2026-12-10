"""DAH-8032: the NVLink multicast reading, parsed from what liumd's `probe_nvlink_multicast/1` answers, and when it is sent."""

from pydantic import TypeAdapter
from scheduler.commands.cuda_probe import CudaCallErrorReading, ProbeErrorKind
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.commands.nvlink import (
    NvlinkBoardProbe,
    NvlinkMulticastReading,
    NvlinkProbeStatus,
    ProbeNvlinkMulticast,
    ProbeNvlinkMulticastOnNvlinkBoard,
)

# what liumd answered on a host without the driver library
NO_DRIVER_WIRE = {
    "status": "error",
    "gpus": None,
    "size_mb": None,
    "error": "libcuda.so: libcuda.so: cannot open shared object file: No such file or directory",
    "error_kind": "library_not_loaded",
    "cuda_error": None,
}
OK_WIRE = {"status": "ok", "gpus": 8, "size_mb": 2, "error": None, "error_kind": None, "cuda_error": None}


def build_failed_call_wire(status: str, function: str, code: int, name: str) -> dict:
    # a probe stopped by one CUDA call, as liumd writes it
    return {
        "status": status,
        "gpus": None,
        "size_mb": None,
        "error": f"{function} -> {name} ({code})",
        "error_kind": "cuda_call_failed" if status == "error" else None,
        "cuda_error": {"function": function, "code": code, "name": name},
    }


def build_nvlink_reading(wire: dict) -> NvlinkMulticastReading:
    return TypeAdapter(ProbeNvlinkMulticast.reading_type).validate_python(wire)


def build_machine_specs(specs: dict) -> MachineSpecsReading:
    return MachineSpecsReading.model_construct(specs=specs)


def test_a_bound_board_is_read_with_its_card_count():
    # Act
    reading = build_nvlink_reading(OK_WIRE)

    # Assert
    assert reading == NvlinkMulticastReading(
        status=NvlinkProbeStatus.OK, gpus=8, size_mb=2, error=None, error_kind=None, cuda_error=None
    )


def test_a_failed_call_is_read_with_its_numeric_code():
    # Arrange
    wire = build_failed_call_wire("fault", "cuMulticastBindMem", 401, "CUDA_ERROR_ILLEGAL_STATE")

    # Act
    reading = build_nvlink_reading(wire)

    # Assert
    assert reading.status is NvlinkProbeStatus.FAULT
    assert reading.cuda_error == CudaCallErrorReading(
        function="cuMulticastBindMem", code=401, name="CUDA_ERROR_ILLEGAL_STATE"
    )


def test_a_host_without_the_driver_library_is_read_as_an_error_of_that_kind():
    # Act
    reading = build_nvlink_reading(NO_DRIVER_WIRE)

    # Assert
    assert reading.status is NvlinkProbeStatus.ERROR
    assert reading.error_kind is ProbeErrorKind.LIBRARY_NOT_LOADED
    assert reading.cuda_error is None


def test_the_probe_is_built_from_the_machine_specs():
    # Act
    needed_commands = ProbeNvlinkMulticastOnNvlinkBoard().get_needed_node_commands()

    # Assert
    assert needed_commands == [ReadMachineSpecs()]


def test_the_probe_is_sent_to_a_board_with_nvlink_between_every_card():
    # Arrange
    readings = {ReadMachineSpecs(): build_machine_specs({"interconnect": {"nvlink": True}})}
    node_answer = build_nvlink_reading(OK_WIRE)

    # Act
    open_probe = ProbeNvlinkMulticastOnNvlinkBoard().open_challenge(readings)
    board_probe = open_probe.judge_answer(node_answer, 1.5)

    # Assert
    assert open_probe.node_command == ProbeNvlinkMulticast()
    assert board_probe == NvlinkBoardProbe(reading=node_answer)


def test_nothing_is_sent_to_a_board_without_nvlink_or_without_the_interconnect_read():
    # Arrange
    specs_of_boards = [{"interconnect": {"nvlink": False}}, {"interconnect": {}}, {}]

    # Act
    open_probes = [
        ProbeNvlinkMulticastOnNvlinkBoard().open_challenge({ReadMachineSpecs(): build_machine_specs(specs)})
        for specs in specs_of_boards
    ]

    # Assert
    assert [open_probe.node_command for open_probe in open_probes] == [None, None, None]
    assert open_probes[0].judge_answer(None, 0.0) == NvlinkBoardProbe(reading=None)
