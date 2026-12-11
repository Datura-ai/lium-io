from dataclasses import dataclass

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.targets import Node
from services.task.checks.tdx_host import TdxHostCheck as WaveTdxHostCheck


@dataclass(frozen=True)
class TdxHostEvidence:
    cpu_model: str


class TdxHostCheck(Check):
    name = "tdx_host"
    uses_machine_and_initial_registration = True
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # the scraped CPU model; never fails a node, its answer is a value of the published specs
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        cpu_model: str = (machine_specs.specs.get("cpu") or {}).get("model") or ""
        return Decision(
            Verdict.OK,
            evidence=TdxHostEvidence(cpu_model=cpu_model),
            spec_values={"tdx_host_supported": WaveTdxHostCheck.is_tdx_capable(cpu_model)},
        )
