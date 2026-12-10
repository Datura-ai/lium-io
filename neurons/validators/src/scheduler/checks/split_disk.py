from dataclasses import dataclass

from core.config import settings
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.checks.storage_limit import StorageLimitCheck
from scheduler.commands.base import Command
from scheduler.commands.disk_usage import DiskUsageReading, ReadDiskUsage
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.targets import Node
from services.task.checks.disk_space import KB_PER_GB


@dataclass(frozen=True)
class SplitDiskEvidence:
    free_gb: float
    gpu_count: int
    rented_gpu_count: int
    gpu_splitting_min_count: int


def get_rented_gpu_count_when_every_pod_reports_it(
    executor_id: str, backend_data: RentedExecutorsResponse
) -> int | None:
    # None for a node without a pod, and when a pod does not say how many GPUs it holds
    for listed_executor_id, rented_executor in backend_data.executors.items():
        # the backend's ids are matched case-insensitively, as the node source does
        if listed_executor_id.lower() != executor_id.lower():
            continue
        rented_gpu_count = 0
        for pod in rented_executor.pods:
            if pod.gpu_count is None or pod.gpu_count <= 0:
                return None
            rented_gpu_count += pod.gpu_count
        return rented_gpu_count or None
    return None


class SplitDiskCheck(Check):
    name = "split_disk"
    family = Family.READS
    target_kind = TargetKind.NODE
    needed_checks = (StorageLimitCheck,)

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs(), ReadDiskUsage()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # the free splits of a partly rented split node; never fails a node, its answer is a value of the published specs
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        disk_usage: DiskUsageReading = check_input.readings[ReadDiskUsage]
        executor_id: str = check_input.target.executor_id
        gpu_splitting_min_count = check_input.backend_data.gpu_splitting_config.get(executor_id)
        rented_gpu_count = get_rented_gpu_count_when_every_pod_reports_it(executor_id, check_input.backend_data)
        if not gpu_splitting_min_count or rented_gpu_count is None:
            return Decision(Verdict.OK)
        free_gpu_count: int = machine_specs.gpu_count - rented_gpu_count
        free_split_count: int = free_gpu_count // gpu_splitting_min_count
        if free_split_count <= 0:
            return Decision(Verdict.OK)

        storage_limit_verdict = check_input.known_verdicts.get(StorageLimitCheck)
        # of any age: the storage-limit probe does not run under a rental, so here its verdict cannot be renewed
        if storage_limit_verdict is None:
            return Decision(Verdict.UNKNOWN)
        # a node whose Docker cannot cap one container's disk is not rented by the split
        if storage_limit_verdict.verdict is not Verdict.OK:
            return Decision(Verdict.OK)

        # the free GPUs are listed only while the host keeps the whole-host free-disk floor of an idle node
        keeps_free_disk_floor: bool = disk_usage.free_kb >= settings.MIN_FREE_DISK_GB * KB_PER_GB
        return Decision(
            Verdict.OK,
            evidence=SplitDiskEvidence(
                free_gb=round(disk_usage.free_kb / KB_PER_GB, 1),
                gpu_count=machine_specs.gpu_count,
                rented_gpu_count=rented_gpu_count,
                gpu_splitting_min_count=gpu_splitting_min_count,
            ),
            spec_values={
                "split_disk": {
                    "free_split_count": free_split_count,
                    "listable_split_count": free_split_count if keeps_free_disk_floor else 0,
                    # scoring pays this count
                    "listable_gpu_count": free_gpu_count if keeps_free_disk_floor else 0,
                }
            },
        )
