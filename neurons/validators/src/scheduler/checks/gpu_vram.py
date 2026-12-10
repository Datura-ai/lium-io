from dataclasses import dataclass
from enum import StrEnum

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.targets import Node
from services.gpu_precheck import GpuPrecheckError, precheck_gpu_spec


class GpuVramFailure(StrEnum):
    VRAM_MISMATCH = "vram_mismatch"


class GpuVramUnknown(StrEnum):
    NO_GPU_READ = "no_gpu_read"


@dataclass(frozen=True)
class GpuVramEvidence:
    gpu_model: str | None
    gpu_capacity_mb: int


class GpuVramCheck(Check[None]):
    name = "gpu_vram"
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs()]

    def decide_verdict(self, check_input: CheckInput[None]) -> Decision[None, GpuVramEvidence]:
        # the first card's model against its reported VRAM, as the wave's precheck judges it
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        capacity_mb = int(machine_specs.gpu_details[0].get("capacity", 0) or 0) if machine_specs.gpu_details else 0
        evidence = GpuVramEvidence(gpu_model=machine_specs.gpu_model, gpu_capacity_mb=capacity_mb)
        if machine_specs.gpu_model is None:
            # no card was read, so there is no model and VRAM pair to judge
            return Decision(Verdict.UNKNOWN, reason=GpuVramUnknown.NO_GPU_READ, evidence=evidence)
        try:
            precheck_gpu_spec(gpu_model=machine_specs.gpu_model, gpu_capacity_mb=capacity_mb)
        except GpuPrecheckError:
            return Decision(Verdict.FAILED, reason=GpuVramFailure.VRAM_MISMATCH, evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)
