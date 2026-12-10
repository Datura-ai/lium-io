from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.targets import Node


class ProviderMaintenanceFailure(StrEnum):
    IN_WINDOW = "in_window"


@dataclass(frozen=True)
class ProviderMaintenanceEvidence:
    starting_at: datetime
    expiring_at: datetime


class ProviderMaintenanceCheck(Check):
    name = "provider_maintenance"
    # no node command; the reads family has the period a window that opens and closes needs
    family = Family.READS
    target_kind = TargetKind.IDLE_NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return []

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        window = check_input.backend_data.running_maintenance_window
        if window is None:
            return Decision(Verdict.OK)
        return Decision(
            Verdict.FAILED,
            reason=ProviderMaintenanceFailure.IN_WINDOW,
            evidence=ProviderMaintenanceEvidence(starting_at=window.starting_at, expiring_at=window.expiring_at),
        )
