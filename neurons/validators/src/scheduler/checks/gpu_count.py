from dataclasses import dataclass
from enum import StrEnum

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.targets import Node
from services.const import MAX_GPU_COUNT


class GpuCountFailure(StrEnum):
    EXCEEDS_MAX = "exceeds_max"


@dataclass(frozen=True)
class GpuCountEvidence:
    gpu_count: int
    max_gpu_count: int


class GpuCountCheck(Check[None]):
    name = "gpu_count"
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs()]

    def decide_verdict(self, check_input: CheckInput[None]) -> Decision[None, GpuCountEvidence]:
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        evidence = GpuCountEvidence(gpu_count=machine_specs.gpu_count, max_gpu_count=MAX_GPU_COUNT)
        if machine_specs.gpu_count > MAX_GPU_COUNT:
            return Decision(Verdict.FAILED, reason=GpuCountFailure.EXCEEDS_MAX, evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)
