from dataclasses import dataclass
from enum import StrEnum

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.targets import Node

HOST_PID_MODE = "host"


class PidHostRequiredReason(StrEnum):
    NOT_HOST_PID_MODE = "not_host_pid_mode"
    PID_MODE_UNREAD = "pid_mode_unread"


@dataclass(frozen=True)
class PidHostRequiredEvidence:
    executor_pid_mode: str | None


class PidHostRequiredCheck(Check):
    name = "pid_host_required"
    # judges the scrape the reads family already takes, so it costs the node nothing more
    family = Family.READS
    target_kind = TargetKind.IDLE_NODE

    uses_machine_and_initial_registration = True

    def __init__(self, *, include_rented: bool = False) -> None:
        self.target_kind = TargetKind.NODE if include_rented else TargetKind.IDLE_NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # the PID mode docker reports for the executor's own container
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        executor_pid_mode = machine_specs.specs.get("executor_pid_mode")
        if not isinstance(executor_pid_mode, str):
            return Decision(
                Verdict.UNKNOWN,
                reason=PidHostRequiredReason.PID_MODE_UNREAD,
                evidence=PidHostRequiredEvidence(executor_pid_mode=None),
            )
        evidence = PidHostRequiredEvidence(executor_pid_mode=executor_pid_mode)
        if executor_pid_mode != HOST_PID_MODE:
            return Decision(Verdict.FAILED, reason=PidHostRequiredReason.NOT_HOST_PID_MODE, evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)
