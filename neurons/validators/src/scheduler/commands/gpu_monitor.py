from dataclasses import dataclass
from typing import ClassVar

from pydantic import BaseModel, Field

from scheduler.commands.base import NodeCommand


class MonitorProcessReading(BaseModel):
    recorded_pid: int = Field(gt=0, strict=True)
    current_pid: int = Field(gt=0, strict=True)
    recorded_start_ticks: int = Field(ge=0, strict=True)
    current_start_ticks: int = Field(ge=0, strict=True)
    same_mount_namespace: bool = Field(strict=True)
    files_sha256: dict[str, str]


class GpuMonitorReading(BaseModel):
    legacy_process_present: bool = Field(strict=True)
    monitors: list[MonitorProcessReading]


@dataclass(frozen=True)
class ReadGpuMonitor(NodeCommand):
    name: ClassVar[str] = "read_gpu_monitor/1"
    reading_type: ClassVar[type] = GpuMonitorReading
    active_worker_seconds = 0
