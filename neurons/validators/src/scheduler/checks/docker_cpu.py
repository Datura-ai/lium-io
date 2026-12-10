from dataclasses import dataclass
from enum import StrEnum

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.host_config import HostConfigReading, ReadHostConfig
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.targets import Node
from services.task.checks.cpu_truth import advertised_cpu_count_in_specs


class DockerCpuFailure(StrEnum):
    DOCKER_CPU_MISMATCH = "docker_cpu_mismatch"


class DockerCpuUnknown(StrEnum):
    ADVERTISED_COUNT_MISSING = "advertised_count_missing"
    DOCKER_COUNT_UNREAD = "docker_count_unread"


@dataclass(frozen=True)
class DockerCpuEvidence:
    advertised_cpu_count: int | None
    docker_cpu_count: int | None


class DockerCpuCheck(Check):
    name = "docker_cpu"
    family = Family.HOST_CONFIG
    target_kind = TargetKind.IDLE_NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs(), ReadHostConfig()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # the advertised core count against the CPUs the node's docker daemon counts
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        host_config: HostConfigReading = check_input.readings[ReadHostConfig]
        evidence = DockerCpuEvidence(
            advertised_cpu_count=advertised_cpu_count_in_specs(machine_specs.specs),
            docker_cpu_count=host_config.docker_cpu_count,
        )
        if evidence.advertised_cpu_count is None:
            return Decision(Verdict.UNKNOWN, reason=DockerCpuUnknown.ADVERTISED_COUNT_MISSING, evidence=evidence)
        if evidence.docker_cpu_count is None or evidence.docker_cpu_count <= 0:
            return Decision(Verdict.UNKNOWN, reason=DockerCpuUnknown.DOCKER_COUNT_UNREAD, evidence=evidence)
        if evidence.docker_cpu_count < evidence.advertised_cpu_count:
            return Decision(Verdict.FAILED, reason=DockerCpuFailure.DOCKER_CPU_MISMATCH, evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)
