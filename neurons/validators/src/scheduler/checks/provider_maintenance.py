from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from protocol.vc_protocol.compute_requests import MaintenanceWindow, RentedExecutorsResponse

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.targets import Node


class ProviderMaintenanceFailure(StrEnum):
    IN_WINDOW = "in_window"


@dataclass(frozen=True)
class ProviderMaintenanceEvidence:
    starting_at: datetime
    expiring_at: datetime


def get_running_maintenance_window(executor_id: str, backend_data: RentedExecutorsResponse) -> MaintenanceWindow | None:
    # the window of a node the backend lists as in maintenance now; its ids are matched case-insensitively
    lowercase_id = executor_id.lower()
    is_in_maintenance = any(listed_id.lower() == lowercase_id for listed_id in backend_data.maintenance_executor_ids)
    if not is_in_maintenance:
        return None
    for window_executor_id, window in backend_data.maintenance_windows_by_executor.items():
        if window_executor_id.lower() == lowercase_id:
            return window
    return None


class ProviderMaintenanceCheck(Check):
    name = "provider_maintenance"
    # no node command; the reads family has the period a window that opens and closes needs
    family = Family.READS
    target_kind = TargetKind.IDLE_NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return []

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        window = get_running_maintenance_window(check_input.target.executor_id, check_input.backend_data)
        if window is None:
            return Decision(Verdict.OK)
        return Decision(
            Verdict.FAILED,
            reason=ProviderMaintenanceFailure.IN_WINDOW,
            evidence=ProviderMaintenanceEvidence(starting_at=window.starting_at, expiring_at=window.expiring_at),
        )
