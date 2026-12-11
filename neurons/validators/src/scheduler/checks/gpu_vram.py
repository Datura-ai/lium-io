from dataclasses import dataclass
from enum import StrEnum

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.targets import Node
from services.task.checks.gpu_vram_precheck import vram_message
from services.task.messages import GpuVramMessages


class GpuVramFailure(StrEnum):
    VRAM_MISMATCH = "vram_mismatch"


@dataclass(frozen=True)
class GpuVramEvidence:
    gpu_model: str | None
    gpu_capacity_mb: int | float
    error: str | None = None


class GpuVramCheck(Check):
    name = "gpu_vram"
    uses_machine_and_initial_registration = True
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # the first card's model against its reported VRAM, as the wave's precheck judges it
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        capacity_mb = (machine_specs.gpu_details[0].get("capacity", 0) or 0) if machine_specs.gpu_details else 0
        template, what = vram_message(machine_specs.gpu_model, capacity_mb)
        evidence = GpuVramEvidence(machine_specs.gpu_model, capacity_mb, what.get("error"))
        if template == GpuVramMessages.VRAM_REJECTED:
            return Decision(Verdict.FAILED, reason=GpuVramFailure.VRAM_MISMATCH, evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)
