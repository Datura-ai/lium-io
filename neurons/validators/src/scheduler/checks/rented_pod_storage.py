from dataclasses import dataclass
from enum import StrEnum

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.checks.rented_pod_init_process import RentedPodUnread, get_running_pod_or_unread
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.commands.rented_pod import ReadRentedPod, RentedPodReading
from scheduler.targets import RentedPod
from services.docker_service import _parse_volume_size_to_bytes
from services.task.checks.rented_pod_storage import MAX_ROOT_TO_LIMIT_RATIO


class RentedPodStorageReason(StrEnum):
    LIMIT_NOT_APPLIED = "limit_not_applied"
    NO_RECORDED_LIMIT = "no_recorded_limit"
    ROOT_SIZE_NOT_READ = "root_size_not_read"


@dataclass(frozen=True)
class RentedPodStorageEvidence:
    storage_opt_size: str | None
    limit_bytes: int | None
    root_filesystem_total_bytes: int | None


class RentedPodStorageCheck(Check):
    name = "rented_pod_storage"
    # reads only, and the machine specs it needs are already read by this family
    family = Family.READS
    target_kind = TargetKind.RENTED_POD

    def get_needed_commands(self, target: RentedPod) -> list[Command]:
        return [ReadRentedPod(container_name=target.container_name), ReadMachineSpecs()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # the root filesystem one running pod sees against the disk limit docker recorded for it
        rented_pod: RentedPodReading = check_input.readings[ReadRentedPod]
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        running_pod = get_running_pod_or_unread(rented_pod, machine_specs)
        if isinstance(running_pod, RentedPodUnread):
            return Decision(Verdict.UNKNOWN, reason=running_pod)
        storage_opt_size = running_pod.container.storage_opt_size
        limit_bytes = _parse_volume_size_to_bytes(storage_opt_size)
        root_filesystem_total_bytes = running_pod.init_process.root_filesystem_total_bytes
        evidence = RentedPodStorageEvidence(storage_opt_size, limit_bytes, root_filesystem_total_bytes)
        if not limit_bytes:
            return Decision(Verdict.UNKNOWN, reason=RentedPodStorageReason.NO_RECORDED_LIMIT, evidence=evidence)
        if root_filesystem_total_bytes is None:
            return Decision(Verdict.UNKNOWN, reason=RentedPodStorageReason.ROOT_SIZE_NOT_READ, evidence=evidence)
        if root_filesystem_total_bytes > MAX_ROOT_TO_LIMIT_RATIO * limit_bytes:
            return Decision(Verdict.FAILED, reason=RentedPodStorageReason.LIMIT_NOT_APPLIED, evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)
