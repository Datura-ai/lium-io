from dataclasses import dataclass
from enum import StrEnum
from typing import ClassVar

from scheduler.commands.base import NodeCommand
from scheduler.commands.cuda_probe import CudaCallErrorReading, ProbeErrorKind


class PinnedProbeStatus(StrEnum):
    OK = "ok"
    FAULT = "fault"
    ERROR = "error"


class PinnedFaultKind(StrEnum):
    BROKEN_GPU = "broken_gpu"    # a driver-start call answered with a code that names broken hardware
    COPY_CALL_FAILED = "copy_call_failed"
    HOST_BUFFER_UNTOUCHED = "host_buffer_untouched"
    DEVICE_BUFFER_STILL_SENTINEL = "device_buffer_still_sentinel"
    DATA_CORRUPTED = "data_corrupted"
    WORKER_HUNG_DURING_COPY = "worker_hung_during_copy"
    WORKER_DIED_DURING_COPY = "worker_died_during_copy"


@dataclass(frozen=True)
class PinnedDeviceReading:
    index: int
    status: PinnedProbeStatus
    name: str | None
    size_mb: int | None
    copy_ms: float | None
    error: str | None
    error_kind: ProbeErrorKind | None    # set when the status is error
    fault: PinnedFaultKind | None    # set when the status is fault
    cuda_error: CudaCallErrorReading | None


@dataclass(frozen=True)
class TeeEvidenceReading:
    # what the host says about TDX and GPU confidential computing; no rule reads it
    dev_tdx_guest: bool
    cpuinfo_tdx_guest: bool | None
    cpuinfo_error: str | None
    gpu_cc_mode: str | None
    gpu_cc_mode_error: str | None


@dataclass(frozen=True)
class PinnedMemoryReading:
    status: PinnedProbeStatus
    devices: tuple[PinnedDeviceReading, ...]    # empty when the device count itself gave no card list
    faults: tuple[str, ...]    # one line per fault: a card's, or the device count's
    tee: TeeEvidenceReading
    error: str | None
    error_kind: ProbeErrorKind | None    # set when the device count gave no card list
    cuda_error: CudaCallErrorReading | None
    elapsed_s: float


@dataclass(frozen=True)
class ProbePinnedMemory(NodeCommand):
    # runs on the node through liumd: a pinned host buffer copied through every card and back, a child process per card
    name: ClassVar[str] = "probe_pinned_memory/1"
    reading_type: ClassVar[type] = PinnedMemoryReading
