from dataclasses import dataclass
from enum import StrEnum

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.checks.disk_pressure import DiskPressureCheck
from scheduler.checks.disk_space import DiskSpaceCheck
from scheduler.commands.base import Command
from scheduler.commands.host_capabilities import HostCapabilitiesReading, ProbeHostCapabilities
from scheduler.targets import Node

ERROR_TEXT_MAX_CHARS = 300


class StorageLimitFailure(StrEnum):
    NOT_SUPPORTED = "not_supported"


@dataclass(frozen=True)
class StorageLimitEvidence:
    storage_limit_scrape_error: str | None


class StorageLimitCheck(Check):
    name = "storage_limit"
    family = Family.HOST_CONFIG
    target_kind = TargetKind.IDLE_NODE
    # the probe starts containers: not on a host whose disk is full or stalled
    blocked_by = (DiskSpaceCheck, DiskPressureCheck)

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ProbeHostCapabilities()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # whether the node's Docker can cap one container's disk
        host_capabilities: HostCapabilitiesReading = check_input.readings[ProbeHostCapabilities]
        if host_capabilities.storage_limit_supported:
            return Decision(Verdict.OK, evidence=StorageLimitEvidence(storage_limit_scrape_error=None))
        error_text = (host_capabilities.storage_limit_scrape_error or "")[:ERROR_TEXT_MAX_CHARS] or None
        return Decision(
            Verdict.FAILED,
            reason=StorageLimitFailure.NOT_SUPPORTED,
            evidence=StorageLimitEvidence(storage_limit_scrape_error=error_text),
        )
