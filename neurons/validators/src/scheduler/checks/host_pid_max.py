from dataclasses import dataclass
from enum import StrEnum

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.host_config import HostConfigReading, ReadHostConfig
from scheduler.targets import Node
from services.host_pid_max import parse_host_pid_max, pid_max_refused

# `parse_host_pid_max` wants the exit status of the read; a reading is a read the node answered
ANSWERED_READ_EXIT_STATUS = 0


class HostPidMaxFailure(StrEnum):
    UNUSABLE = "unusable"


@dataclass(frozen=True)
class HostPidMaxEvidence:
    host_pid_max: int | None
    parse_error: str | None


class HostPidMaxCheck(Check):
    name = "host_pid_max"
    family = Family.HOST_CONFIG
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadHostConfig()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # the host's kernel.pid_max, judged by the rule the rental create refuses on
        host_config: HostConfigReading = check_input.readings[ReadHostConfig]
        host_pid_max, parse_error = parse_host_pid_max(ANSWERED_READ_EXIT_STATUS, host_config.kernel_pid_max)
        evidence = HostPidMaxEvidence(host_pid_max=host_pid_max, parse_error=parse_error or None)
        if pid_max_refused(host_pid_max):
            return Decision(Verdict.FAILED, reason=HostPidMaxFailure.UNUSABLE, evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)
