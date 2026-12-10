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


class GpuCountCheck(Check):
    name = "gpu_count"
    uses_only_registered_machine_document = True
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        gpu = machine_specs.specs.get("gpu")
        count = gpu.get("count") if isinstance(gpu, dict) else None
        if not machine_specs.gpu_details and (type(count) is not int or count < 0):
            return Decision(Verdict.UNKNOWN, reason="gpu_count_not_reported")
        count = machine_specs.gpu_count
        evidence = GpuCountEvidence(gpu_count=count, max_gpu_count=MAX_GPU_COUNT)
        if count > MAX_GPU_COUNT:
            return Decision(Verdict.FAILED, reason=GpuCountFailure.EXCEEDS_MAX, evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)
