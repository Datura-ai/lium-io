from dataclasses import dataclass
from datetime import datetime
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
class FilesystemSpaceReading:
    total_bytes: int
    free_bytes: int
    total_inodes: int
    free_inodes: int


@dataclass(frozen=True)
class ContainerReading:
    name: str
    image: str | None
    state: str
    created_at: datetime | None
    # None for a container never started
    started_at: datetime | None


@dataclass(frozen=True)
class NodeTelemetryReading:
    boot_id: str
    uptime_seconds: int
    load_average_1m: float
    memory_total_kb: int
    memory_available_kb: int
    gpus: tuple[GpuTelemetryReading, ...]
    # the fields below are None when the node's daemon is too old to send them
    memory_dirty_bytes: int | None = None
    memory_writeback_bytes: int | None = None
    root_filesystem: FilesystemSpaceReading | None = None
    # None also when docker did not name its data root
    docker_data_root_filesystem: FilesystemSpaceReading | None = None
    # None also when docker did not answer; empty when docker has no container
    containers: tuple[ContainerReading, ...] | None = None
    docker_error: str | None = None


@dataclass(frozen=True)
class ReadNodeTelemetry(NodeCommand):
    # runs on the node through liumd; raw figures only
    active_worker_seconds = 0
    name: ClassVar[str] = "read_node_telemetry/1"
    reading_type: ClassVar[type] = NodeTelemetryReading
