from dataclasses import dataclass
from typing import ClassVar, Literal

from pydantic import BaseModel

from scheduler.commands.base import NodeCommand


class RentalEgressReading(BaseModel):
    status: Literal["read", "no_network", "unreadable"]
    bridge: str | None = None
    legacy_bridges: list[str] | None = None
    missing: list[str] | None = None
    boot: list[str] | None = None


@dataclass(frozen=True)
class ReadRentalEgress(NodeCommand):
    name: ClassVar[str] = "read_rental_egress/1"
    reading_type: ClassVar[type] = RentalEgressReading
    active_worker_seconds = 0
