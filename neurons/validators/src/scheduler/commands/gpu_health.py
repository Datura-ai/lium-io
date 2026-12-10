from dataclasses import dataclass
from typing import Any, ClassVar

from scheduler.commands.base import NodeCommand


@dataclass(frozen=True)
class GpuHealthNvmlReading:
    available: bool    # whether the driver library loaded and initialised
    version: str | None
    driver: str | None
    error: str | None


@dataclass(frozen=True)
class EccHealthReading:
    # every field is None when the driver does not expose it
    mode_current: str | None
    mode_pending: str | None
    corrected_volatile: int | None
    corrected_aggregate: int | None
    uncorrected_volatile: int | None
    uncorrected_aggregate: int | None


@dataclass(frozen=True)
class RemappedRowsReading:
    corrected: int | None
    uncorrected: int | None
    pending: bool | None
    failure: bool | None


@dataclass(frozen=True)
class UsageReading:
    gpu_percent: int | None
    memory_percent: int | None


@dataclass(frozen=True)
class PcieReading:
    link_width: int | None
    link_speed: int | None    # in the driver's own unit (Mbps)


@dataclass(frozen=True)
class GpuHealthCardReading:
    index: int
    uuid: str | None
    model: str | None
    pci_bus: str | None
    ecc: EccHealthReading
    # None when the card does not support row remapping
    remapped_rows: RemappedRowsReading | None
    recovery_action: int | None    # nvmlDeviceGpuRecoveryAction_t; None when the driver does not know the field
    temperature_c: int | None
    clocks_event_reasons: int | None
    power_draw_w: float | None
    power_limit_w: float | None
    utilization: UsageReading
    pcie: PcieReading
    nvlink_active_links: int | None


@dataclass(frozen=True)
class XidLineReading:
    timestamp_s: float | None    # kernel time in seconds since boot
    code: int | None
    pci_bus: str | None
    text: str


@dataclass(frozen=True)
class KernelHealthReading:
    boot_id: str | None
    xid_lines: tuple[XidLineReading, ...]
    error: str | None    # why the kernel log could not be read; the boot id may still be known


@dataclass(frozen=True)
class GpuHealthReading:
    nvml: GpuHealthNvmlReading
    gpus: tuple[GpuHealthCardReading, ...]
    kernel: KernelHealthReading
    raw: dict[str, Any]    # the same read in document shape; no rule reads it


@dataclass(frozen=True)
class ReadGpuHealth(NodeCommand):
    # runs on the node through liumd: one NVML read and the kernel log, no CUDA
    active_worker_seconds = 0
    name: ClassVar[str] = "read_gpu_health/1"
    reading_type: ClassVar[type] = GpuHealthReading
