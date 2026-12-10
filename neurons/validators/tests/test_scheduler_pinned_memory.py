"""DAH-8032: the pinned memory reading, parsed from what liumd's `probe_pinned_memory/1` answers."""

from pydantic import TypeAdapter
from scheduler.commands.cuda_probe import CudaCallErrorReading, ProbeErrorKind
from scheduler.commands.pinned_memory import (
    PinnedDeviceReading,
    PinnedFaultKind,
    PinnedMemoryReading,
    PinnedProbeStatus,
    ProbePinnedMemory,
    TeeEvidenceReading,
)

LIBRARY_NOT_LOADED_ERROR = "libcuda.so: libcuda.so: cannot open shared object file: No such file or directory"
TEE_WIRE = {
    "dev_tdx_guest": False,
    "cpuinfo_tdx_guest": False,
    "cpuinfo_error": None,
    "gpu_cc_mode": "CC status: OFF",
    "gpu_cc_mode_error": None,
}
# what liumd answered on a host without the driver library and without nvidia-smi
NO_DRIVER_WIRE = {
    "status": "error",
    "devices": [],
    "faults": [],
    "tee": {**TEE_WIRE, "gpu_cc_mode": None, "gpu_cc_mode_error": "entity not found"},
    "error": LIBRARY_NOT_LOADED_ERROR,
    "error_kind": "library_not_loaded",
    "cuda_error": None,
    "elapsed_s": 0.01,
}


def build_device_wire(index: int, **changed_fields) -> dict:
    # one card whose pattern survived the round trip, with the given keys changed
    return {
        "index": index,
        "status": "ok",
        "name": "NVIDIA H200",
        "size_mb": 64,
        "copy_ms": 11.42,
        "error": None,
        "error_kind": None,
        "fault": None,
        "cuda_error": None,
        **changed_fields,
    }


def build_faulted_device_wire(index: int, fault: str, error: str, cuda_error: dict | None = None) -> dict:
    return build_device_wire(
        index, status="fault", name=None, size_mb=None, copy_ms=None, fault=fault, error=error, cuda_error=cuda_error
    )


def build_pinned_memory_wire(devices: list[dict]) -> dict:
    # the probe's answer over the given cards, summed up as liumd does
    faults = [f"gpu {device['index']}: {device['error']}" for device in devices if device["status"] == "fault"]
    errors = [f"gpu {device['index']}: {device['error']}" for device in devices if device["status"] == "error"]
    status = "fault" if faults else "error" if errors else "ok"
    return {
        "status": status,
        "devices": devices,
        "faults": faults,
        "tee": TEE_WIRE,
        "error": "; ".join(errors) if status == "error" else None,
        "error_kind": None,
        "cuda_error": None,
        "elapsed_s": 3.25,
    }


def build_pinned_memory_reading(wire: dict) -> PinnedMemoryReading:
    return TypeAdapter(ProbePinnedMemory.reading_type).validate_python(wire)


def test_healthy_cards_are_read_with_their_copy_figures_and_the_tee_evidence():
    # Arrange
    wire = build_pinned_memory_wire([build_device_wire(0), build_device_wire(1)])

    # Act
    reading = build_pinned_memory_reading(wire)

    # Assert
    assert reading.status is PinnedProbeStatus.OK
    assert reading.devices[1] == PinnedDeviceReading(
        index=1,
        status=PinnedProbeStatus.OK,
        name="NVIDIA H200",
        size_mb=64,
        copy_ms=11.42,
        error=None,
        error_kind=None,
        fault=None,
        cuda_error=None,
    )
    assert reading.tee == TeeEvidenceReading(
        dev_tdx_guest=False,
        cpuinfo_tdx_guest=False,
        cpuinfo_error=None,
        gpu_cc_mode="CC status: OFF",
        gpu_cc_mode_error=None,
    )
    assert reading.faults == ()
    assert reading.elapsed_s == 3.25


def test_a_faulted_card_is_read_with_its_fault_kind_and_the_failed_call():
    # Arrange
    failed_copy = build_faulted_device_wire(
        1,
        "copy_call_failed",
        "cuStreamSynchronize -> CUDA_ERROR_LAUNCH_FAILED (719)",
        {"function": "cuStreamSynchronize", "code": 719, "name": "CUDA_ERROR_LAUNCH_FAILED"},
    )
    wire = build_pinned_memory_wire([build_device_wire(0), failed_copy])

    # Act
    reading = build_pinned_memory_reading(wire)

    # Assert
    assert reading.status is PinnedProbeStatus.FAULT
    assert reading.devices[1].fault is PinnedFaultKind.COPY_CALL_FAILED
    assert reading.devices[1].cuda_error == CudaCallErrorReading(
        function="cuStreamSynchronize", code=719, name="CUDA_ERROR_LAUNCH_FAILED"
    )
    assert reading.faults == ("gpu 1: cuStreamSynchronize -> CUDA_ERROR_LAUNCH_FAILED (719)",)


def test_a_host_without_the_driver_library_is_read_as_an_error_of_that_kind_with_no_cards():
    # Act
    reading = build_pinned_memory_reading(NO_DRIVER_WIRE)

    # Assert
    assert reading.status is PinnedProbeStatus.ERROR
    assert reading.error_kind is ProbeErrorKind.LIBRARY_NOT_LOADED
    assert reading.error == LIBRARY_NOT_LOADED_ERROR
    assert reading.devices == ()
    assert reading.tee.gpu_cc_mode_error == "entity not found"
