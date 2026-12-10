from dataclasses import dataclass
from enum import StrEnum

from core.config import settings
from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.hardware_identity import HardwareIdentityReading, ReadHardwareIdentity
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.kernel_gpu_views import (
    get_attachable_gpu_uuids,
    get_host_kernel_gpu_views,
    get_kernel_gpu_views,
    get_reported_gpu_uuids,
)
from scheduler.targets import Node
from services.task.checks.banned_provider import KERNEL_VIEW_SOURCE_HOST
from services.task.checks.gpu_kernel_count import evaluate_kernel_view, judge_host_list


class KernelVerdict(StrEnum):
    # the wave's `kernel_verdict` words
    NOT_EVALUATED = "not_evaluated"
    MATCH = "match"
    UUID_MISMATCH = "uuid_mismatch"
    MATCH_HOST_VIEW = "match_host_view"
    COUNT_LOWER = "count_lower"
    COUNT_LOWER_HOST_VIEW = "count_lower_host_view"
    UNATTACHABLE = "unattachable"


@dataclass(frozen=True)
class JudgedKernelView:
    kernel_verdict: KernelVerdict
    unattachable_uuids: tuple[str, ...] = ()


@dataclass(frozen=True)
class GpuKernelCountEvidence:
    reported_gpu_count: int
    kernel_gpu_count: int | None
    kernel_verdict: KernelVerdict
    kernel_view_source: str
    kernel_gpu_foreign_mounts: tuple[str, ...]
    unattachable_uuids: tuple[str, ...]


def get_unattachable_gpu_uuids(reported_uuids: list[str], reading: HardwareIdentityReading) -> tuple[str, ...]:
    # empty also when the lookup lists no card: not evaluated, as in the wave
    attachable_uuids = get_attachable_gpu_uuids(reading)
    if not attachable_uuids:
        return ()
    return tuple(gpu_uuid for gpu_uuid in reported_uuids if gpu_uuid not in attachable_uuids)


def judge_kernel_view(
    reported_count: int, reported_uuids: list[str], reading: HardwareIdentityReading
) -> JudgedKernelView:
    # the wave's `GpuKernelCountCheck._evaluate`; its second reads of the host's list are the same reading here
    views = get_kernel_gpu_views(reading)
    whole_host_view = get_host_kernel_gpu_views(reading).every_card
    is_host_list = views.source == KERNEL_VIEW_SOURCE_HOST
    first_verdict = KernelVerdict(
        evaluate_kernel_view(
            reported_count=reported_count, reported_uuids=reported_uuids, kernel_uuids=views.view.uuids
        ).kernel_verdict
    )
    if first_verdict is KernelVerdict.COUNT_LOWER and is_host_list:
        judged_same_read_host_list = judge_host_list(
            views.host_all_uuids, [], reported_count=reported_count, reported_uuids=reported_uuids
        )
        if judged_same_read_host_list.kernel_verdict is not None:
            return JudgedKernelView(KernelVerdict(judged_same_read_host_list.kernel_verdict))
        if views.container.uuids is None and views.container.foreign_mounts:
            unattachable_uuids = get_unattachable_gpu_uuids(reported_uuids, reading)
            if unattachable_uuids:
                return JudgedKernelView(KernelVerdict.UNATTACHABLE, unattachable_uuids)
        container_verdict = evaluate_kernel_view(
            reported_count=reported_count, reported_uuids=reported_uuids, kernel_uuids=views.container.uuids
        ).kernel_verdict
        is_container_list_short = container_verdict == KernelVerdict.COUNT_LOWER
        return JudgedKernelView(
            KernelVerdict.COUNT_LOWER if is_container_list_short else KernelVerdict.COUNT_LOWER_HOST_VIEW
        )
    if first_verdict not in (KernelVerdict.COUNT_LOWER, KernelVerdict.NOT_EVALUATED):
        return JudgedKernelView(first_verdict)
    if first_verdict is KernelVerdict.NOT_EVALUATED and views.view.foreign_mounts:
        unattachable_uuids = get_unattachable_gpu_uuids(reported_uuids, reading)
        if unattachable_uuids:
            return JudgedKernelView(KernelVerdict.UNATTACHABLE, unattachable_uuids)
    judged_whole_host_list = judge_host_list(
        whole_host_view.uuids,
        whole_host_view.foreign_mounts,
        reported_count=reported_count,
        reported_uuids=reported_uuids,
    )
    if judged_whole_host_list.kernel_verdict is not None:
        return JudgedKernelView(KernelVerdict(judged_whole_host_list.kernel_verdict))
    is_host_list_short = judged_whole_host_list.host_kernel_gpu_count is not None
    if first_verdict is KernelVerdict.NOT_EVALUATED and is_host_list_short:
        return JudgedKernelView(KernelVerdict.COUNT_LOWER_HOST_VIEW)
    return JudgedKernelView(first_verdict)


class GpuKernelCountCheck(Check):
    name = "gpu_kernel_count"
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs(), ReadHardwareIdentity()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # the reported GPU list against the kernel's view of the cards
        if not settings.GPU_KERNEL_COUNT_CHECK_ENABLED:
            return Decision(Verdict.OK)
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        reading: HardwareIdentityReading = check_input.readings[ReadHardwareIdentity]
        reported_uuids = get_reported_gpu_uuids(machine_specs)
        reported_count = max(machine_specs.gpu_count, len(reported_uuids))
        views = get_kernel_gpu_views(reading)
        judged = judge_kernel_view(reported_count, reported_uuids, reading)
        kernel_verdict = judged.kernel_verdict
        evidence = GpuKernelCountEvidence(
            reported_gpu_count=reported_count,
            kernel_gpu_count=len(set(views.view.uuids)) if views.view.uuids else None,
            kernel_verdict=kernel_verdict,
            kernel_view_source=views.source,
            kernel_gpu_foreign_mounts=tuple(views.view.foreign_mounts),
            unattachable_uuids=judged.unattachable_uuids,
        )
        if kernel_verdict is KernelVerdict.NOT_EVALUATED:
            return Decision(Verdict.UNKNOWN, reason=kernel_verdict, evidence=evidence)
        is_enforced_host_view_failure: bool = (
            kernel_verdict is KernelVerdict.COUNT_LOWER_HOST_VIEW
            and settings.GPU_KERNEL_COUNT_HOST_FALLBACK_ENFORCEMENT_ENABLED
        )
        if kernel_verdict in (KernelVerdict.COUNT_LOWER, KernelVerdict.UNATTACHABLE) or is_enforced_host_view_failure:
            return Decision(Verdict.FAILED, reason=kernel_verdict, evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)
