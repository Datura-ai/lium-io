from dataclasses import dataclass
from typing import ClassVar

from pydantic import BaseModel, Field

from scheduler.commands.base import NodeCommand
from services.task.checks.sshd_auth_log import MAX_LOGINS_PER_CYCLE


class AuthLogLine(BaseModel):
    end_offset: int = Field(gt=0, strict=True)
    nonblank: bool = Field(strict=True)


class AuthLogSnapshot(BaseModel):
    boot_id: str = Field(min_length=1)
    inode: int = Field(gt=0, strict=True)
    start_offset: int = Field(ge=0, strict=True)
    lines: list[AuthLogLine] = Field(max_length=MAX_LOGINS_PER_CYCLE)


@dataclass(frozen=True)
class ReadSshdAuthLog(NodeCommand):
    active_worker_seconds = 0
    name: ClassVar[str] = "read_sshd_auth_log/1"
    reading_type: ClassVar[type] = AuthLogSnapshot
