from dataclasses import dataclass
from typing import ClassVar

from scheduler.commands.base import NodeCommand


@dataclass(frozen=True)
class DiskPressureReading:
    # None when the sync did not finish within the wait
    sync_seconds: float | None
    dirty_kb: int
    writeback_kb: int


@dataclass(frozen=True)
class ReadDiskPressure(NodeCommand):
    # runs on the node through liumd: times a sync of the Docker root and reads the host's dirty and writeback pages
    name: ClassVar[str] = "read_disk_pressure/1"
    reading_type: ClassVar[type] = DiskPressureReading
    sync_wait_seconds: int    # whole seconds: the signed request carries no fractions
