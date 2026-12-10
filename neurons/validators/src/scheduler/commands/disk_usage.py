from dataclasses import dataclass
from typing import ClassVar

from scheduler.commands.base import NodeCommand


@dataclass(frozen=True)
class DiskUsageReading:
    total_kb: int
    free_kb: int
    used_percent: float
    # the blocks each docker volume takes on the host, never its declared size
    kb_by_volume_name: dict[str, int]


@dataclass(frozen=True)
class ReadDiskUsage(NodeCommand):
    # runs on the node through liumd; raw figures only, the thresholds stay in the validator
    active_worker_seconds = 0
    name: ClassVar[str] = "read_disk_usage/1"
    reading_type: ClassVar[type] = DiskUsageReading
