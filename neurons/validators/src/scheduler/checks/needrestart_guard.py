from enum import StrEnum

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.needrestart_guard import (
    EnsureNeedrestartGuard,
    NeedrestartGuardReading,
    NeedrestartGuardState,
)
from scheduler.targets import Node

GUARDED_STATES: tuple[NeedrestartGuardState, ...] = (
    NeedrestartGuardState.PRESENT,
    NeedrestartGuardState.NO_NEEDRESTART,
)


class NeedrestartGuardReason(StrEnum):
    MISSING = "missing"


class NeedrestartGuardCheck(Check):
    name = "needrestart_guard"
    family = Family.HOST_UPKEEP
    # idle and rented alike, as the wave writes the guard before its rented halt
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [EnsureNeedrestartGuard()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # the host's needrestart guard as it reads after the node wrote it where it was not present
        needrestart_guard: NeedrestartGuardReading = check_input.readings[EnsureNeedrestartGuard]
        # the whole reading is the evidence: both states, whether the file was written and why a write failed
        if needrestart_guard.state_after in GUARDED_STATES:
            return Decision(Verdict.OK, evidence=needrestart_guard)
        return Decision(Verdict.FAILED, reason=NeedrestartGuardReason.MISSING, evidence=needrestart_guard)
