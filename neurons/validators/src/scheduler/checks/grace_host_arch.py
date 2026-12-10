from dataclasses import dataclass
from enum import StrEnum

from incentive.config import BASE_GPU_MAP

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.targets import Node
from services.task.checks.grace_host_arch import GRACE_MODULE_GPU_FAMILIES

GRACE_HOST_ARCH = "aarch64"


class GraceHostArchFailure(StrEnum):
    HOST_NOT_AARCH64 = "host_not_aarch64"


@dataclass(frozen=True)
class GraceHostArchEvidence:
    gpu_model: str | None
    machine_arch: str | None


class GraceHostArchCheck(Check[None]):
    name = "grace_host_arch"
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs()]

    def decide_verdict(self, check_input: CheckInput[None]) -> Decision[None, GraceHostArchEvidence]:
        # a Grace module GPU sits on an aarch64 host
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        machine_arch = machine_specs.specs.get("machine_arch")
        evidence = GraceHostArchEvidence(gpu_model=machine_specs.gpu_model, machine_arch=machine_arch)
        if BASE_GPU_MAP.get(machine_specs.gpu_model) in GRACE_MODULE_GPU_FAMILIES and machine_arch != GRACE_HOST_ARCH:
            return Decision(Verdict.FAILED, reason=GraceHostArchFailure.HOST_NOT_AARCH64, evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)
