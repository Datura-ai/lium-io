from dataclasses import dataclass
from typing import ClassVar

from scheduler.commands.base import NodeCommand


@dataclass(frozen=True)
class GpuTelemetryReading:
    index: int
    uuid: str
    # None when the driver did not report the figure
    utilization_percent: int | None
    memory_used_mib: int | None
    memory_total_mib: int | None
    temperature_celsius: int | None
    power_draw_watts: float | None
    power_limit_watts: float | None


@dataclass(frozen=True)
class NodeTelemetryReading:
    boot_id: str
    uptime_seconds: int
    load_average_1m: float
    memory_total_kb: int
    memory_available_kb: int
    gpus: tuple[GpuTelemetryReading, ...]


@dataclass(frozen=True)
class ReadNodeTelemetry(NodeCommand):
    # runs on the node through liumd; raw figures only
    name: ClassVar[str] = "read_node_telemetry/1"
    reading_type: ClassVar[type] = NodeTelemetryReading
