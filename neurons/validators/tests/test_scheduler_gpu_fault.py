"""DAH-8032: the GPU fault reading, parsed from what liumd's `probe_gpu_fault/1` answers."""

from pydantic import TypeAdapter
from scheduler.commands.cuda_probe import CudaCallErrorReading, ProbeErrorKind
from scheduler.commands.gpu_fault import (
    GpuFaultDeviceReading,
    GpuFaultKind,
    GpuFaultProbeStatus,
    GpuFaultReading,
    ProbeGpuFault,
)
from scheduler.liumd_node_command_client import get_command_input
from test_scheduler_gpu_health import build_gpu_health_wire

LIBRARY_NOT_LOADED_ERROR = "libcuda.so: libcuda.so: cannot open shared object file: No such file or directory"
# what liumd answered on a host without the driver library: the device count gave no card list, nothing ran
NO_DRIVER_WIRE = {
    "status": "error",
    "devices": [],
    "faults": [],
    "nvml_before": None,
    "nvml_after": None,
    "xid": None,
    "error": LIBRARY_NOT_LOADED_ERROR,
    "error_kind": "library_not_loaded",
    "cuda_error": None,
    "elapsed_s": 0.01,
}
FIRST_CARD_BUS = "0000:18:00"
XID_LINE_WIRE = {
    "timestamp_s": 2000.25,
    "code": 79,
    "pci_bus": FIRST_CARD_BUS,
    "text": f"NVRM: Xid (PCI:{FIRST_CARD_BUS}): 79, pid=4242, name=python3",
}


def build_device_wire(index: int, **changed_fields) -> dict:
    # one card whose rounds all verified, with the given keys changed
    return {
        "index": index,
        "status": "ok",
        "name": "NVIDIA H100 80GB HBM3",
        "pci_bus_id": f"0000:{0x18 + index:02x}:00.0",
        "vram_free_mb": 80000,
        "elements": 134217728,
        "working_set_mb": 2048,
        "copy_mb": 32,
        "jit_ms": 79,
        "rounds": 7,
        "work_s": 4.55,
        "elapsed_s": 5.2,
        "error": None,
        "error_kind": None,
        "fault": None,
        "cuda_error": None,
        **changed_fields,
    }


def build_stopped_device_wire(index: int, status: str, error: str, **changed_fields) -> dict:
    # a card that faulted or could not be measured: only its index, its time and why
    never_reached = dict.fromkeys(
        ("name", "pci_bus_id", "vram_free_mb", "elements", "working_set_mb", "copy_mb", "jit_ms", "rounds", "work_s")
    )
    return build_device_wire(index, status=status, error=error, **never_reached, **changed_fields)


def build_card_wire(index: int, **changed_fields) -> dict:
    # one card of an NVML snapshot, from liumd's own GPU health sample
    card = build_gpu_health_wire()["gpus"][0]
    return {
        **card,
        "index": index,
        "uuid": f"GPU-{index:08d}-1111-1111-1111-111111111111",
        "pci_bus": f"0000:{0x18 + index:02x}:00.0",
        **changed_fields,
    }


def build_nvml_snapshot_wire(cards: list[dict]) -> dict:
    return {
        "nvml": {"available": True, "version": "12.4.550.90.07", "driver": "550.90.07", "error": None},
        "gpus": cards,
    }


def build_unread_nvml_snapshot_wire(error: str) -> dict:
    return {"nvml": {"available": False, "version": None, "driver": None, "error": error}, "gpus": []}


def build_gpu_fault_wire(devices: list[dict], **changed_fields) -> dict:
    # the probe's answer over the given cards, summed up as liumd does, with NVML and the kernel log unchanged across the run
    faults = [f"gpu {device['index']}: {device['error']}" for device in devices if device["status"] == "fault"]
    errors = [f"gpu {device['index']}: {device['error']}" for device in devices if device["status"] == "error"]
    status = "fault" if faults else "error" if errors else "ok"
    snapshot = build_nvml_snapshot_wire([build_card_wire(device["index"]) for device in devices])
    return {
        "status": status,
        "devices": devices,
        "faults": faults,
        "nvml_before": snapshot,
        "nvml_after": snapshot,
        "xid": {"available": True, "error": None, "count": 0, "last": [], "new_lines": []},
        "error": "; ".join(errors) if status == "error" else None,
        "error_kind": None,
        "cuda_error": None,
        "elapsed_s": 5.34,
        **changed_fields,
    }


def build_gpu_fault_reading(wire: dict) -> GpuFaultReading:
    return TypeAdapter(ProbeGpuFault.reading_type).validate_python(wire)


def test_healthy_cards_are_read_with_their_round_figures_and_both_snapshots():
    # Arrange
    wire = build_gpu_fault_wire([build_device_wire(0), build_device_wire(1)])

    # Act
    reading = build_gpu_fault_reading(wire)

    # Assert
    assert reading.status is GpuFaultProbeStatus.OK
    assert reading.devices[1] == GpuFaultDeviceReading(
        index=1,
        status=GpuFaultProbeStatus.OK,
        name="NVIDIA H100 80GB HBM3",
        pci_bus_id="0000:19:00.0",
        vram_free_mb=80000,
        elements=134217728,
        working_set_mb=2048,
        copy_mb=32,
        jit_ms=79,
        rounds=7,
        work_s=4.55,
        elapsed_s=5.2,
        error=None,
        error_kind=None,
        fault=None,
        cuda_error=None,
    )
    assert [card.pci_bus for card in reading.nvml_before.gpus] == ["0000:18:00.0", "0000:19:00.0"]
    assert reading.nvml_after.nvml.available is True
    assert reading.xid.available is True
    assert reading.xid.new_lines == ()
    assert reading.elapsed_s == 5.34


def test_a_faulted_card_is_read_with_its_fault_kind_and_the_failed_call():
    # Arrange
    failed_launch = build_stopped_device_wire(
        1,
        "fault",
        "cuLaunchKernel -> CUDA_ERROR_ILLEGAL_ADDRESS (700)",
        fault="cuda_call_failed",
        cuda_error={"function": "cuLaunchKernel", "code": 700, "name": "CUDA_ERROR_ILLEGAL_ADDRESS"},
    )
    wire = build_gpu_fault_wire([build_device_wire(0), failed_launch])

    # Act
    reading = build_gpu_fault_reading(wire)

    # Assert
    assert reading.status is GpuFaultProbeStatus.FAULT
    assert reading.devices[1].fault is GpuFaultKind.CUDA_CALL_FAILED
    assert reading.devices[1].cuda_error == CudaCallErrorReading(
        function="cuLaunchKernel", code=700, name="CUDA_ERROR_ILLEGAL_ADDRESS"
    )
    assert reading.faults == ("gpu 1: cuLaunchKernel -> CUDA_ERROR_ILLEGAL_ADDRESS (700)",)


def test_the_new_xid_lines_are_read_with_their_kernel_time():
    # Arrange
    xid = {"available": True, "error": None, "count": 3, "last": [XID_LINE_WIRE], "new_lines": [XID_LINE_WIRE]}
    wire = build_gpu_fault_wire([build_device_wire(0)], xid=xid)

    # Act
    reading = build_gpu_fault_reading(wire)

    # Assert
    assert reading.xid.count == 3
    assert reading.xid.new_lines[0].timestamp_s == 2000.25
    assert reading.xid.new_lines[0].pci_bus == FIRST_CARD_BUS


def test_a_host_without_the_driver_library_is_read_as_an_error_of_that_kind_with_nothing_run():
    # Act
    reading = build_gpu_fault_reading(NO_DRIVER_WIRE)

    # Assert
    assert reading.status is GpuFaultProbeStatus.ERROR
    assert reading.error_kind is ProbeErrorKind.LIBRARY_NOT_LOADED
    assert reading.error == LIBRARY_NOT_LOADED_ERROR
    assert reading.devices == ()
    assert reading.nvml_before is None
    assert reading.nvml_after is None
    assert reading.xid is None


def test_the_command_input_is_what_the_request_can_sign():
    # Act
    command_input = get_command_input(ProbeGpuFault(seconds=4, hang_in_kernels_is_fault=True))

    # Assert
    assert command_input == {"seconds": 4, "hang_in_kernels_is_fault": True}
