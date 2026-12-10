from dataclasses import dataclass
from enum import StrEnum

from core.config import settings
from scheduler.checks.base import CONTAINER_PROBE_START_BLOCKERS, Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.host_capabilities import HostCapabilitiesReading, ProbeHostCapabilities
from scheduler.targets import Node
from services.task.checks.port_connectivity import SYSBOX_TEST_TIMED_OUT
from services.task.checks.sysbox_required import sysbox_version_below_minimum


class SysboxRuntimeReason(StrEnum):
    NOT_REPORTED = "not_reported"
    NOT_WORKING = "not_working"
    OUTDATED = "outdated"
    TEST_TIMED_OUT = "test_timed_out"


@dataclass(frozen=True)
class SysboxRuntimeEvidence:
    sysbox_runtime_scrape_error: str | None
    sysbox_version: str | None


class SysboxRuntimeCheck(Check):
    name = "sysbox_runtime"
    family = Family.HOST_CONFIG
    period_seconds = 24 * 60 * 60    # a probe that runs containers: far rarer than the family's reads
    target_kind = TargetKind.IDLE_NODE
    # the probe starts containers: not on a host whose disk is full or stalled
    start_blockers = CONTAINER_PROBE_START_BLOCKERS

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ProbeHostCapabilities()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # whether a GPU container starts under the sysbox runtime on the node
        host_capabilities: HostCapabilitiesReading = check_input.readings[ProbeHostCapabilities]
        evidence = SysboxRuntimeEvidence(
            sysbox_runtime_scrape_error=host_capabilities.sysbox_runtime_scrape_error,
            sysbox_version=host_capabilities.sysbox_version,
        )
        if host_capabilities.sysbox_runtime is None:
            return Decision(Verdict.UNKNOWN, reason=SysboxRuntimeReason.NOT_REPORTED)
        if host_capabilities.sysbox_runtime:
            if settings.SYSBOX_MIN_VERSION_ENFORCE == "on" and sysbox_version_below_minimum(host_capabilities.sysbox_version):
                return Decision(Verdict.FAILED, reason=SysboxRuntimeReason.OUTDATED, evidence=evidence)
            return Decision(Verdict.OK, evidence=evidence)
        # a test that timed out measured nothing, as in the wave
        if host_capabilities.sysbox_runtime_scrape_error == SYSBOX_TEST_TIMED_OUT:
            return Decision(Verdict.UNKNOWN, reason=SysboxRuntimeReason.TEST_TIMED_OUT, evidence=evidence)
        return Decision(Verdict.FAILED, reason=SysboxRuntimeReason.NOT_WORKING, evidence=evidence)
