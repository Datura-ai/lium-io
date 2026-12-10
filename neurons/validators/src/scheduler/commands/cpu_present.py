from dataclasses import dataclass
from typing import ClassVar

from scheduler.commands.base import NodeCommand


@dataclass(frozen=True)
class CpuPresentReading:
    # the trimmed content of /sys/devices/system/cpu/present, e.g. "0-63"
    present: str


@dataclass(frozen=True)
class ReadCpuPresent(NodeCommand):
    # runs on the node through liumd; the kernel's own CPU population, not what lscpu prints
    active_worker_seconds = 0
    name: ClassVar[str] = "read_cpu_present/1"
    reading_type: ClassVar[type] = CpuPresentReading
