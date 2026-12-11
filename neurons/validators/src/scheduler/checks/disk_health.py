from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.targets import Node

WRITE_PROBE_FAILED = "failed"


class DiskHealthFailure(StrEnum):
    NOT_WRITABLE = "not_writable"


class DiskHealthUnknown(StrEnum):
    NOT_READ = "not_read"


@dataclass(frozen=True)
class DiskHealthEvidence:
    docker_root_dir: str | None
    read_only_mounts: list[str]
    write_probe: str | None
    write_probe_error: str | None
    scrape_error: Any | None


class DiskHealthCheck(Check):
    name = "disk_health"
    uses_only_registered_machine_document = True
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # whether the disk that holds the containers still takes writes
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        disk_health = machine_specs.specs.get("disk_health")
        is_read = isinstance(disk_health, dict)
        disk_health = disk_health if is_read else {}
        read_only_mounts = disk_health.get("read_only_mounts") or []
        evidence = DiskHealthEvidence(
            docker_root_dir=disk_health.get("docker_root_dir"),
            read_only_mounts=read_only_mounts,
            write_probe=disk_health.get("write_probe"),
            write_probe_error=disk_health.get("write_probe_error"),
            scrape_error=machine_specs.specs.get("disk_health_scrape_error"),
        )
        if not is_read:
            return Decision(Verdict.UNKNOWN, reason=DiskHealthUnknown.NOT_READ, evidence=evidence)
        if read_only_mounts or disk_health.get("write_probe") == WRITE_PROBE_FAILED:
            return Decision(Verdict.FAILED, reason=DiskHealthFailure.NOT_WRITABLE, evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)
