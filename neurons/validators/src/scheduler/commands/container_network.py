from dataclasses import dataclass
from typing import ClassVar

from pydantic import BaseModel, Field

from scheduler.commands.base import NodeCommand


class ContainerNetworkReading(BaseModel):
    completed: bool = Field(strict=True)
    output: str = Field(max_length=16384)


@dataclass(frozen=True)
class ProbeContainerOutbound(NodeCommand):
    name: ClassVar[str] = "probe_container_outbound/1"
    reading_type: ClassVar[type] = ContainerNetworkReading


@dataclass(frozen=True)
class ProbeContainerDownloadSpeed(NodeCommand):
    name: ClassVar[str] = "probe_container_download_speed/1"
    reading_type: ClassVar[type] = ContainerNetworkReading
