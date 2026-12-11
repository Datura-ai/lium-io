from dataclasses import dataclass
from enum import StrEnum

from core.config import settings
from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.targets import Node
from services.task.checks.grace_host_arch import grace_host_arch_message
from services.task.messages import GraceHostArchMessages


class GraceHostArchFailure(StrEnum):
    HOST_NOT_AARCH64 = "host_not_aarch64"


@dataclass(frozen=True)
class GraceHostArchEvidence:
    gpu_model: str | None
    machine_arch: str | None


class GraceHostArchCheck(Check):
    name = "grace_host_arch"
    uses_machine_and_initial_registration = True
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # a Grace module GPU sits on an aarch64 host
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        machine_arch = machine_specs.specs.get("machine_arch")
        evidence = GraceHostArchEvidence(gpu_model=machine_specs.gpu_model, machine_arch=machine_arch)
        node = check_input.target
        owned_rental = settings.VALIDATION_COMPARISON_ENABLED and node.is_rented and bool(node.rental_pod_ids) and not node.rental_registration_conflict
        template = grace_host_arch_message(machine_specs.gpu_model, machine_arch, owned_rental)
        if template == GraceHostArchMessages.REJECTED_WHILE_RENTED:
            return Decision(Verdict.OK, reason=template.reason, evidence=evidence)
        if template == GraceHostArchMessages.REJECTED:
            return Decision(Verdict.FAILED, reason=GraceHostArchFailure.HOST_NOT_AARCH64, evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)
