from dataclasses import dataclass
from typing import ClassVar, Literal

from pydantic import BaseModel, Field

from scheduler.commands.base import NodeCommand


class UnrepliedPort(BaseModel):
    port: str
    flows: int = Field(ge=0)


class PodNetworkSummary(BaseModel):
    flows: int = Field(ge=0)
    unreplied_flows: int = Field(ge=0)
    destinations: int = Field(ge=0)
    unreplied_destinations: int = Field(ge=0)
    top_unreplied_ports: list[UnrepliedPort]
    raw_sockets: int | None = Field(default=None, ge=0)


class RentedPodNetworkReading(BaseModel):
    container_name: str
    container_id: str | None
    source: Literal["conntrack", "sockets"] | None
    summary: PodNetworkSummary | None
    truncated: bool


@dataclass(frozen=True)
class ReadRentedPodNetwork(NodeCommand):
    active_worker_seconds = 0
    name: ClassVar[str] = "read_rented_pod_network/1"
    reading_type: ClassVar[type] = RentedPodNetworkReading
    container_name: str
