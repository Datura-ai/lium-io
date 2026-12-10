from dataclasses import dataclass
from enum import StrEnum
from typing import cast

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.hardware_identity import HardwareIdentityReading, ReadHardwareIdentity
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.kernel_gpu_views import get_kernel_gpu_views, get_reported_gpu_uuids
from scheduler.targets import Node
from services.task.checks.banned_provider import uuids_to_match_bans_against


class BannedProviderFailure(StrEnum):
    PROVIDER_BANNED = "provider_banned"
    KERNEL_GPU_VIEW_OVERLAID = "kernel_gpu_view_overlaid"


@dataclass(frozen=True)
class BannedProviderEvidence:
    kernel_view_source: str
    kernel_gpu_foreign_mounts: tuple[str, ...]
    reported_uuids_differ_from_kernel: bool
    kernel_view_would_ban: bool


class BannedProviderCheck(Check):
    name = "banned_provider"
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs(), ReadHardwareIdentity()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # the node's hotkey, coldkey, id and GPU UUIDs against the backend's provider ban lists
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        reading: HardwareIdentityReading = check_input.readings[ReadHardwareIdentity]
        node = cast(Node, check_input.target)
        backend_data = check_input.backend_data
        reported_uuids = get_reported_gpu_uuids(machine_specs)
        views = get_kernel_gpu_views(reading)
        kernel_uuids = views.view.uuids
        evidence = BannedProviderEvidence(
            kernel_view_source=views.source,
            kernel_gpu_foreign_mounts=tuple(views.view.foreign_mounts),
            reported_uuids_differ_from_kernel=bool(kernel_uuids) and set(reported_uuids) != set(kernel_uuids),
            kernel_view_would_ban=any(
                gpu_uuid in backend_data.banned_provider_guids for gpu_uuid in kernel_uuids or []
            ),
        )
        spec_values = {"kernel_gpu_uuids": kernel_uuids} if kernel_uuids is not None else None
        is_banned: bool = backend_data.is_provider_banned(
            miner_hotkey=node.miner_hotkey,
            miner_coldkey=node.miner_coldkey,
            gpu_uuids=uuids_to_match_bans_against(reported_uuids, kernel_uuids),
            executor_uuid=node.executor_id,
        )
        if is_banned:
            return Decision(
                Verdict.FAILED,
                reason=BannedProviderFailure.PROVIDER_BANNED,
                evidence=evidence,
                spec_values=spec_values,
            )
        if views.view.foreign_mounts:
            return Decision(
                Verdict.FAILED,
                reason=BannedProviderFailure.KERNEL_GPU_VIEW_OVERLAID,
                evidence=evidence,
                spec_values=spec_values,
            )
        return Decision(Verdict.OK, evidence=evidence, spec_values=spec_values)
