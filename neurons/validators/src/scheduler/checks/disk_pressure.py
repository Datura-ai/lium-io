from dataclasses import dataclass
from enum import StrEnum

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.disk_pressure import DiskPressureReading, ReadDiskPressure
from scheduler.targets import Node
from services.task.host_disk import DISK_PRESSURE_SYNCFS_SECONDS, SYNCFS_POLL_SECONDS


class DiskPressureFailure(StrEnum):
    SYNC_NOT_FINISHED = "sync_not_finished"
    SYNC_TOO_SLOW = "sync_too_slow"


@dataclass(frozen=True)
class DiskPressureEvidence:
    sync_seconds: float | None
    dirty_kb: int
    writeback_kb: int


class DiskPressureCheck(Check):
    name = "disk_pressure"
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadDiskPressure(sync_wait_seconds=SYNCFS_POLL_SECONDS)]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # the time a sync of the node's Docker root takes, judged as the wave judges it
        disk_pressure: DiskPressureReading = check_input.readings[ReadDiskPressure]
        evidence = DiskPressureEvidence(
            sync_seconds=disk_pressure.sync_seconds,
            dirty_kb=disk_pressure.dirty_kb,
            writeback_kb=disk_pressure.writeback_kb,
        )
        if disk_pressure.sync_seconds is None:
            return Decision(Verdict.FAILED, reason=DiskPressureFailure.SYNC_NOT_FINISHED, evidence=evidence)
        if disk_pressure.sync_seconds >= DISK_PRESSURE_SYNCFS_SECONDS:
            return Decision(Verdict.FAILED, reason=DiskPressureFailure.SYNC_TOO_SLOW, evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)


class IdleDiskPressureCheck(DiskPressureCheck):
    # The comparison uses the sync measurement only as a prerequisite for idle host probes.
    target_kind = TargetKind.IDLE_NODE
