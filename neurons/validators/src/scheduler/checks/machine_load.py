from typing import Any

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.machine_load import MachineLoadReading, ReadMachineLoad
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.targets import Node


def sampled_machine_fields(specs: dict, load: MachineLoadReading) -> dict[str, Any] | None:
    # Only enrich the machine document whose boot and complete container roster match the load sample.
    cpu, docker = specs.get("cpu"), specs.get("docker")
    if load.boot_id != specs.get("boot_id") or not isinstance(cpu, dict) or not isinstance(docker, dict):
        return None
    containers = docker.get("containers")
    if not isinstance(containers, list) or any(
        not isinstance(row, dict) or not isinstance(row.get("container_id"), str) for row in containers
    ):
        return None
    by_id = {sample.container_id: sample for sample in load.containers}
    if (len(by_id) != len(load.containers) or len(containers) != len(by_id)
            or {row["container_id"] for row in containers} != by_id.keys()):
        return None
    return {
        "cpu": {**cpu, "utilization": load.cpu_utilization},
        "docker": {**docker, "host_cpu_percent": load.host_cpu_percent, "containers": [
            {**row, **by_id[row["container_id"]].model_dump()} for row in containers
        ]},
    }


class MachineLoadCheck(Check):
    name = "machine_load"
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs(), ReadMachineLoad()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        fields = sampled_machine_fields(check_input.readings[ReadMachineSpecs].specs, check_input.readings[ReadMachineLoad])
        if fields is None:
            return Decision(Verdict.UNKNOWN, reason="machine_inventory_changed_or_incomplete")
        return Decision(Verdict.OK)
