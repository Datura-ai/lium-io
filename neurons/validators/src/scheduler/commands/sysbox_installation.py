from dataclasses import dataclass
from typing import ClassVar

from pydantic import BaseModel, Field

from scheduler.commands.base import NodeCommand


class SysboxInstallationReading(BaseModel):
    sysbox_version: str | None = None
    layer_reset_version: int | None = Field(ge=0, strict=True)
    layer_reset_sha256: str | None = Field(pattern=r"^[0-9a-f]{64}$")
    runtime_wrapper_version: int | None = Field(ge=0, strict=True)


@dataclass(frozen=True)
class ReadSysboxInstallation(NodeCommand):
    active_worker_seconds = 0
    name: ClassVar[str] = "read_sysbox_installation/1"
    reading_type: ClassVar[type] = SysboxInstallationReading
