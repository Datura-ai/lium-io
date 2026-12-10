from dataclasses import dataclass
from enum import StrEnum

from core.config import settings
from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.disk_usage import DiskUsageReading, ReadDiskUsage
from scheduler.targets import Node
from services.const import MAX_DISK_UTILIZATION_PERCENT
from services.task.checks.disk_space import KB_PER_GB


class DiskSpaceFailure(StrEnum):
    TOO_FULL = "too_full"
    FREE_TOO_LOW = "free_too_low"


@dataclass(frozen=True)
class DiskSpaceEvidence:
    used_percent_without_kept_volumes: float
    free_gb: float


class DiskSpaceCheck(Check[None]):
    name = "disk_space"
    family = Family.READS
    target_kind = TargetKind.IDLE_NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadDiskUsage()]

    def decide_verdict(self, check_input: CheckInput[None]) -> Decision[None, DiskSpaceEvidence]:
        # an idle node's disk; a volume kept after a balance stop is the stopped renter's, so it is not "used"
        disk_usage: DiskUsageReading = check_input.readings[ReadDiskUsage]
        kept_volume_pod_ids: list[str] = check_input.backend_data.retained_volume_pod_ids
        kept_volumes_kb: int = sum(
            disk_usage.kb_by_volume_name.get(f"volume_{pod_id}", 0) for pod_id in kept_volume_pod_ids
        )
        kept_volumes_percent: float = (
            kept_volumes_kb / disk_usage.total_kb * 100 if disk_usage.total_kb > 0 else 0
        )
        used_percent_without_kept_volumes: float = max(disk_usage.used_percent - kept_volumes_percent, 0)

        evidence = DiskSpaceEvidence(
            used_percent_without_kept_volumes=used_percent_without_kept_volumes,
            free_gb=round(disk_usage.free_kb / KB_PER_GB, 1),
        )
        if used_percent_without_kept_volumes > MAX_DISK_UTILIZATION_PERCENT:
            return Decision(Verdict.FAILED, reason=DiskSpaceFailure.TOO_FULL, evidence=evidence)
        # the free floor stays on real free disk: a new rental never gets the kept volume's room
        if disk_usage.free_kb < settings.MIN_FREE_DISK_GB * KB_PER_GB:
            return Decision(Verdict.FAILED, reason=DiskSpaceFailure.FREE_TOO_LOW, evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)
