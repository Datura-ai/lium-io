from dataclasses import dataclass
from enum import StrEnum

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.cpu_present import CpuPresentReading, ReadCpuPresent
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.targets import Node
from services.task.checks.cpu_truth import (
    CPU_TRUTH_MARGIN_CORES,
    _count_cpu_list,
    advertised_cpu_count_in_specs,
)


class CpuTruthFailure(StrEnum):
    CPU_MISMATCH = "cpu_mismatch"


class CpuTruthUnknown(StrEnum):
    ADVERTISED_COUNT_MISSING = "advertised_count_missing"
    PRESENT_UNREADABLE = "present_unreadable"


@dataclass(frozen=True)
class CpuTruthEvidence:
    advertised_cpu_count: int | None
    present: str
    present_cpu_count: int | None


class CpuTruthCheck(Check[None]):
    name = "cpu_truth"
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs(), ReadCpuPresent()]

    def decide_verdict(self, check_input: CheckInput[None]) -> Decision[None, CpuTruthEvidence]:
        # the advertised core count against the kernel-present CPU population
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        cpu_present: CpuPresentReading = check_input.readings[ReadCpuPresent]
        evidence = CpuTruthEvidence(
            advertised_cpu_count=advertised_cpu_count_in_specs(machine_specs.specs),
            present=cpu_present.present,
            present_cpu_count=_count_cpu_list(cpu_present.present),
        )
        if evidence.advertised_cpu_count is None:
            return Decision(Verdict.UNKNOWN, reason=CpuTruthUnknown.ADVERTISED_COUNT_MISSING, evidence=evidence)
        if evidence.present_cpu_count is None:
            return Decision(Verdict.UNKNOWN, reason=CpuTruthUnknown.PRESENT_UNREADABLE, evidence=evidence)
        if evidence.advertised_cpu_count - evidence.present_cpu_count > CPU_TRUTH_MARGIN_CORES:
            return Decision(Verdict.FAILED, reason=CpuTruthFailure.CPU_MISMATCH, evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)
