from dataclasses import dataclass
from enum import StrEnum

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.hardware_identity import HardwareIdentityReading, ReadHardwareIdentity, get_stat_rows
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.kernel_gpu_views import get_host_kernel_gpu_views, get_kernel_gpu_views, get_reported_gpu_uuids
from scheduler.targets import Node
from services.task.checks.banned_provider import KERNEL_VIEW_SOURCE_HOST
from services.task.checks.hardware_identity import (
    BOOT_HISTORY_MAX,
    DMI_HISTORY_MAX,
    HW_ID_BOOT_FS_SEPARATOR,
    HW_ID_BOOT_VALUE_SEPARATOR,
    HW_ID_TTL_SECONDS,
    digest,
    dmi_overlay_findings,
    gpu_sources_disagree,
    trusted_boot_id,
)


class HardwareIdentityFinding(StrEnum):
    DMI_OVERLAID = "dmi_overlaid"
    GPU_SOURCES_DISAGREE = "gpu_sources_disagree"
    DMI_CHANGED_UNDER_SAME_GPUS = "dmi_changed_under_same_gpus"
    MACHINES_ALTERNATE_BEHIND_NODE = "machines_alternate_behind_node"


@dataclass(frozen=True)
class IdentityRecord:
    # what the node was last seen with; forgotten HW_ID_TTL_SECONDS after it was last written
    gpu_uuids: tuple[str, ...]
    dmi_identity_hash: str
    boot_ids: tuple[str, ...]               # at most BOOT_HISTORY_MAX, the oldest go first
    dmi_identity_hashes: tuple[str, ...]    # at most DMI_HISTORY_MAX, the oldest go first
    recorded_at: float


@dataclass(frozen=True)
class AlternationHold:
    # stands for HW_ID_TTL_SECONDS from `held_since`, whatever the checks in between read
    held_since: float
    dmi_identity_hashes: tuple[str, ...]


@dataclass(frozen=True)
class HardwareIdentityMemory:
    record: IdentityRecord | None = None
    hold: AlternationHold | None = None


@dataclass(frozen=True)
class HardwareIdentityEvidence:
    gpu_fingerprint: str | None
    dmi_identity_hash: str | None
    previous_dmi_identity_hash: str | None
    kernel_view_source: str
    dmi_overlays: tuple[str, ...]
    findings: tuple[HardwareIdentityFinding, ...]
    alternation_held_since: float | None


def get_dmi_identity_hash(reading: HardwareIdentityReading) -> str | None:
    # None when neither identity file was readable: no identity is never compared
    if not reading.dmi_product_uuid and not reading.dmi_board_serial:
        return None
    return digest([f"{reading.dmi_product_uuid}|{reading.dmi_board_serial}|".strip()])


def get_trusted_boot_id(reading: HardwareIdentityReading) -> str:
    # the reading laid out as the text the wave's `trusted_boot_id` judges; "" when the boot id is not trusted
    boot_section_lines = [
        *reading.boot_id_mounts,
        HW_ID_BOOT_FS_SEPARATOR,
        reading.boot_id_file.filesystem or "",
        reading.boot_id_file.kind or "",
        HW_ID_BOOT_VALUE_SEPARATOR,
        reading.boot_id,
    ]
    return trusted_boot_id("\n".join(boot_section_lines))


def has_dmi_identity_drifted(
    record: IdentityRecord | None, gpu_uuids: tuple[str, ...], dmi_identity_hash: str | None, boot_id: str
) -> bool:
    # the wave's `dmi_identity_drifted` on the remembered record
    if record is None or dmi_identity_hash is None:
        return False
    has_restarted = bool(boot_id and record.boot_ids and boot_id not in record.boot_ids)
    return record.gpu_uuids == gpu_uuids and record.dmi_identity_hash != dmi_identity_hash and not has_restarted


class HardwareIdentityCheck(Check):
    name = "hardware_identity"
    family = Family.READS
    target_kind = TargetKind.NODE
    memory_type = HardwareIdentityMemory

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs(), ReadHardwareIdentity()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # the node's DMI identity and GPU lists against each other and against what this check last saw
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        reading: HardwareIdentityReading = check_input.readings[ReadHardwareIdentity]
        memory: HardwareIdentityMemory = check_input.memory or HardwareIdentityMemory()
        checked_at: float = check_input.checked_at
        oldest_remembered_at = checked_at - HW_ID_TTL_SECONDS
        previous_record = memory.record
        if previous_record is not None and previous_record.recorded_at <= oldest_remembered_at:
            previous_record = None
        hold = memory.hold
        if hold is not None and hold.held_since <= oldest_remembered_at:
            hold = None

        reported_uuids = sorted(set(get_reported_gpu_uuids(machine_specs)))
        views = get_kernel_gpu_views(reading)
        kernel_uuids = sorted(set(views.view.uuids)) if views.view.uuids is not None else None
        gpu_uuids = tuple(kernel_uuids or reported_uuids)
        dmi_overlays = dmi_overlay_findings(
            "\n".join(reading.dmi_mounts), "\n".join(get_stat_rows(list(reading.dmi_files)))
        )
        dmi_identity_hash = get_dmi_identity_hash(reading)
        boot_id = get_trusted_boot_id(reading)
        has_drifted = has_dmi_identity_drifted(previous_record, gpu_uuids, dmi_identity_hash, boot_id)

        record = previous_record
        if gpu_uuids and dmi_identity_hash and not dmi_overlays:
            boot_ids = previous_record.boot_ids if previous_record else ()
            if boot_id and boot_id not in boot_ids:
                boot_ids = (*boot_ids, boot_id)[-BOOT_HISTORY_MAX:]
            seen_dmi_identity_hashes = previous_record.dmi_identity_hashes if previous_record else ()
            if has_drifted and dmi_identity_hash in seen_dmi_identity_hashes and hold is None:
                hold = AlternationHold(
                    held_since=checked_at, dmi_identity_hashes=(seen_dmi_identity_hashes[-1], dmi_identity_hash)
                )
            if dmi_identity_hash not in seen_dmi_identity_hashes:
                seen_dmi_identity_hashes = (*seen_dmi_identity_hashes, dmi_identity_hash)[-DMI_HISTORY_MAX:]
            record = IdentityRecord(
                gpu_uuids=gpu_uuids,
                dmi_identity_hash=dmi_identity_hash,
                boot_ids=boot_ids,
                dmi_identity_hashes=seen_dmi_identity_hashes,
                recorded_at=checked_at,
            )

        whole_host_kernel_uuids = None
        if gpu_sources_disagree(reported_uuids, kernel_uuids):
            # a session handed some of the host's cards lists only those; the host's own list is the full one
            is_host_list = views.source == KERNEL_VIEW_SOURCE_HOST
            host_uuids = views.host_all_uuids if is_host_list else get_host_kernel_gpu_views(reading).every_card.uuids
            whole_host_kernel_uuids = sorted(set(host_uuids)) if host_uuids else None

        findings: list[HardwareIdentityFinding] = []
        if dmi_overlays:
            findings.append(HardwareIdentityFinding.DMI_OVERLAID)
        if gpu_sources_disagree(reported_uuids, whole_host_kernel_uuids or kernel_uuids):
            findings.append(HardwareIdentityFinding.GPU_SOURCES_DISAGREE)
        if has_drifted:
            findings.append(HardwareIdentityFinding.DMI_CHANGED_UNDER_SAME_GPUS)
        if hold is not None:
            findings.append(HardwareIdentityFinding.MACHINES_ALTERNATE_BEHIND_NODE)

        next_memory = HardwareIdentityMemory(record=record, hold=hold)
        evidence = HardwareIdentityEvidence(
            gpu_fingerprint=digest(list(gpu_uuids)) if gpu_uuids else None,
            dmi_identity_hash=dmi_identity_hash,
            previous_dmi_identity_hash=previous_record.dmi_identity_hash if previous_record else None,
            kernel_view_source=views.source,
            dmi_overlays=tuple(dmi_overlays),
            findings=tuple(findings),
            alternation_held_since=hold.held_since if hold else None,
        )
        if findings:
            return Decision(Verdict.FAILED, reason=findings[0], next_memory=next_memory, evidence=evidence)
        return Decision(Verdict.OK, next_memory=next_memory, evidence=evidence)
