from dataclasses import dataclass
from enum import StrEnum
from typing import ClassVar

from scheduler.commands.base import NodeCommand


class NeedrestartGuardState(StrEnum):
    # the states the machine scrape publishes as `needrestart_guard`
    PRESENT = "present"
    PARTIAL = "partial"
    MISSING = "missing"
    NO_NEEDRESTART = "no_needrestart"


@dataclass(frozen=True)
class NeedrestartGuardReading:
    state_before: NeedrestartGuardState
    is_repaired: bool    # this run wrote the guard file
    state_after: NeedrestartGuardState
    unguarded_services_after: tuple[str, ...]
    unproven_reason_after: str | None    # why a partial guard could not be proven
    repair_error: str | None    # why the guard file could not be written


@dataclass(frozen=True)
class EnsureNeedrestartGuard(NodeCommand):
    # runs on the node through liumd: writes the setup script's guard file where the host has needrestart and no guard
    name: ClassVar[str] = "ensure_needrestart_guard/1"
    reading_type: ClassVar[type] = NeedrestartGuardReading
