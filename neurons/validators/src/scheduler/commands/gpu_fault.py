from dataclasses import dataclass
from enum import StrEnum
from typing import ClassVar

from scheduler.commands.base import NodeCommand
from scheduler.commands.cuda_probe import CudaCallErrorReading, ProbeErrorKind
from scheduler.commands.gpu_health import GpuHealthCardReading, GpuHealthNvmlReading, XidLineReading


class GpuFaultProbeStatus(StrEnum):
    OK = "ok"
    FAULT = "fault"
    ERROR = "error"


class GpuFaultKind(StrEnum):
    CUDA_CALL_FAILED = "cuda_call_failed"    # a driver call failed once the kernels ran
    GATHER_MISMATCH = "gather_mismatch"
    SCATTER_ADD_MISMATCH = "scatter_add_mismatch"
    SCATTER_MISMATCH = "scatter_mismatch"
    PINNED_COPY_MISMATCH = "pinned_copy_mismatch"
    CHASE_MISMATCH = "chase_mismatch"
    WORKER_DIED_IN_KERNELS = "worker_died_in_kernels"
    WORKER_HUNG_IN_KERNELS = "worker_hung_in_kernels"    # only when the command asks for it


@dataclass(frozen=True)
class GpuFaultDeviceReading:
    index: int
    status: GpuFaultProbeStatus
    name: str | None
    pci_bus_id: str | None
    vram_free_mb: int | None
    elements: int | None    # of each of the four device buffers
    working_set_mb: int | None
    copy_mb: int | None
    jit_ms: int | None
    rounds: int | None
    work_s: float | None
    elapsed_s: float | None    # the worker's own time; None when the worker never reported
    error: str | None
    error_kind: ProbeErrorKind | None    # set when the status is error
    fault: GpuFaultKind | None    # set when the status is fault
    cuda_error: CudaCallErrorReading | None


@dataclass(frozen=True)
class NvmlSnapshotReading:
    # one NVML read of every card, before or after the kernel rounds
    nvml: GpuHealthNvmlReading
    gpus: tuple[GpuHealthCardReading, ...]


@dataclass(frozen=True)
class XidAcrossRunReading:
    available: bool    # whether the kernel log was read both before and after the rounds
    error: str | None
    count: int    # Xid lines in the log after the rounds
    last: tuple[XidLineReading, ...]    # the last few of them
    new_lines: tuple[XidLineReading, ...]    # the lines the log gained during the rounds


@dataclass(frozen=True)
class GpuFaultReading:
    # the cards' own outcome; what NVML and the kernel log gained across the rounds is the rule's to judge
    status: GpuFaultProbeStatus
    devices: tuple[GpuFaultDeviceReading, ...]    # empty when the device count itself gave no card list
    faults: tuple[str, ...]    # one line per faulted card
    # the three below are None when the device count gave no card list, so nothing ran
    nvml_before: NvmlSnapshotReading | None
    nvml_after: NvmlSnapshotReading | None
    xid: XidAcrossRunReading | None
    error: str | None
    error_kind: ProbeErrorKind | None    # set when the device count gave no card list
    cuda_error: CudaCallErrorReading | None
    elapsed_s: float


@dataclass(frozen=True)
class ProbeGpuFault(NodeCommand):
    # runs on the node through liumd: indexed memory access and a pinned copy on every card, a child process per card
    name: ClassVar[str] = "probe_gpu_fault/1"
    reading_type: ClassVar[type] = GpuFaultReading
    seconds: int    # kernel work per card
    hang_in_kernels_is_fault: bool    # a card still in its kernels at the node's deadline is a fault, not an error
