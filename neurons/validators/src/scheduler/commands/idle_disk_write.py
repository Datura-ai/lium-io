from dataclasses import dataclass
from typing import ClassVar, Literal

from pydantic import BaseModel, Field

from scheduler.commands.base import NodeCommand


class IdleDiskWriteReading(BaseModel):
    status: Literal["measured", "not_run"]
    output: str = Field(max_length=4096)


@dataclass(frozen=True)
class ProbeIdleDiskWrite(NodeCommand):
    name: ClassVar[str] = "probe_idle_disk_write/1"
    reading_type: ClassVar[type] = IdleDiskWriteReading
