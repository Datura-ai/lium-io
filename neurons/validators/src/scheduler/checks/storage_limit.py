from dataclasses import dataclass
from enum import StrEnum

from scheduler.checks.base import CONTAINER_PROBE_START_BLOCKERS, Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.host_capabilities import HostCapabilitiesReading, ProbeHostCapabilities
from scheduler.targets import Node

ERROR_TEXT_MAX_CHARS = 300


class StorageLimitFailure(StrEnum):
    NOT_REPORTED = "not_reported"
    NOT_SUPPORTED = "not_supported"


@dataclass(frozen=True)
class StorageLimitEvidence:
    storage_limit_scrape_error: str | None


class StorageLimitCheck(Check):
    name = "storage_limit"
    family = Family.HOST_CONFIG
    period_seconds = 24 * 60 * 60    # a probe that runs containers: far rarer than the family's reads
    target_kind = TargetKind.IDLE_NODE
    # the probe starts containers: not on a host whose disk is full or stalled
    start_blockers = CONTAINER_PROBE_START_BLOCKERS

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ProbeHostCapabilities()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # whether the node's Docker can cap one container's disk
        host_capabilities: HostCapabilitiesReading = check_input.readings[ProbeHostCapabilities]
        if host_capabilities.storage_limit_supported is None:
            return Decision(Verdict.UNKNOWN, reason=StorageLimitFailure.NOT_REPORTED)
        if host_capabilities.storage_limit_supported:
            return Decision(Verdict.OK, evidence=StorageLimitEvidence(storage_limit_scrape_error=None))
        error_text = (host_capabilities.storage_limit_scrape_error or "")[:ERROR_TEXT_MAX_CHARS] or None
        return Decision(
            Verdict.FAILED,
            reason=StorageLimitFailure.NOT_SUPPORTED,
            evidence=StorageLimitEvidence(storage_limit_scrape_error=error_text),
        )
