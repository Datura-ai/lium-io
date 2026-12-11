from dataclasses import dataclass
from enum import StrEnum

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.targets import Node
from services.task.checks.spec_floor import spec_floor_findings


class SpecFloorFailure(StrEnum):
    BELOW_FLOOR = "below_floor"


@dataclass(frozen=True)
class SpecFloorEvidence:
    findings: tuple[str, ...]


class SpecFloorCheck(Check):
    name = "spec_floor"
    uses_machine_and_initial_registration = True
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        evidence = SpecFloorEvidence(findings=tuple(spec_floor_findings(machine_specs.specs)))
        if evidence.findings:
            return Decision(Verdict.FAILED, reason=SpecFloorFailure.BELOW_FLOOR, evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)
