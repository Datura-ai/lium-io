from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class StepStatus(StrEnum):
    OK = "ok"
    FAILED = "failed"
    TIMEOUT = "timeout"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class StepResultReading:
    """What one `liumd run` step came to, as the node reports it; the node judges nothing."""

    status: StepStatus
    ms: int = 0    # the node's own clock
    exit_status: int | None = None
    stdout: str | None = None
    stderr_tail: str | None = None
    stdout_sha256: str | None = None
    error: str | None = None
    data: dict[str, Any] | None = None    # the step's typed extras, `lib_sha256` for VerifyX
