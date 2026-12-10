from dataclasses import dataclass
from typing import ClassVar

from pydantic import BaseModel, Field, FiniteFloat

from scheduler.commands.base import NodeCommand


class ContainerLoad(BaseModel):
    container_id: str = Field(min_length=1)
    cpu_percent: FiniteFloat = Field(ge=0)
    net_rx_bytes: int = Field(ge=0, strict=True)
    net_tx_bytes: int = Field(ge=0, strict=True)


class MachineLoadReading(BaseModel):
    boot_id: str = Field(min_length=1)
    cpu_utilization: FiniteFloat = Field(ge=0, le=100)
    host_cpu_percent: FiniteFloat = Field(ge=0, le=100)
    containers: list[ContainerLoad]


@dataclass(frozen=True)
class ReadMachineLoad(NodeCommand):
    active_worker_seconds = 0
    name: ClassVar[str] = "read_machine_load/1"
    reading_type: ClassVar[type] = MachineLoadReading
