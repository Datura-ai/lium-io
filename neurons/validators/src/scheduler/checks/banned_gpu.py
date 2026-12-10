from dataclasses import dataclass
from enum import StrEnum

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.hardware_identity import HardwareIdentityReading, ReadHardwareIdentity
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.kernel_gpu_views import get_kernel_gpu_views, get_reported_gpu_uuids
from scheduler.targets import Node
from services.task.checks.banned_provider import uuids_to_match_bans_against


class BannedGpuFailure(StrEnum):
    GPU_BANNED = "gpu_banned"


@dataclass(frozen=True)
class BannedGpuEvidence:
    kernel_view_would_ban: bool


class BannedGpuCheck(Check):
    name = "banned_gpu"
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs(), ReadHardwareIdentity()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # the reported and the kernel's GPU UUIDs against the backend's GPU ban list
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        reading: HardwareIdentityReading = check_input.readings[ReadHardwareIdentity]
        banned_guids = check_input.backend_data.banned_gpu_uuids
        kernel_uuids = get_kernel_gpu_views(reading).view.uuids
        matched_uuids = uuids_to_match_bans_against(get_reported_gpu_uuids(machine_specs), kernel_uuids)
        evidence = BannedGpuEvidence(
            kernel_view_would_ban=any(gpu_uuid in banned_guids for gpu_uuid in kernel_uuids or [])
        )
        if any(gpu_uuid in banned_guids for gpu_uuid in matched_uuids):
            return Decision(Verdict.FAILED, reason=BannedGpuFailure.GPU_BANNED, evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)
