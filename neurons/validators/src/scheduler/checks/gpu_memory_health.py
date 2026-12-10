from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any

from core.config import settings
from miner_jobs.gpu_fault_probe import card_xid_faults, nvml_health, xid_after_for_this_boot
from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.gpu_health import GpuHealthCardReading, GpuHealthReading, ReadGpuHealth, XidLineReading
from scheduler.targets import Node
from services.task.checks.gpu_fault_probe import _cap
from services.task.checks.gpu_memory_health import (
    CARD_HEALTH_TTL_SECONDS,
    RESET_REQUIRED_STREAK_LIMIT,
    CardHealthState,
    _boot_id,
    _card_uuid,
    _held_fault_proof,
    _reset_marks,
    _reset_required_by_card,
)


class GpuMemoryHealthFailure(StrEnum):
    GPU_MEMORY_REPORTED_BROKEN = "gpu_memory_reported_broken"
    GPU_RECOVERY_ACTION_STILL_REQUIRED = "gpu_recovery_action_still_required"


class GpuMemoryHealthUnknown(StrEnum):
    GPU_MEMORY_HEALTH_NOT_READ = "gpu_memory_health_not_read"


@dataclass(frozen=True)
class GpuMemoryHealthMemory:
    # what the wave keeps in Redis and in its process between cycles
    card_health: CardHealthState = field(default_factory=CardHealthState)
    reset_required_streak_by_card: dict[str, int] = field(default_factory=dict)
    decided_at: float | None = None    # unix time; the card health is forgotten CARD_HEALTH_TTL_SECONDS after it


@dataclass(frozen=True)
class GpuMemoryHealthEvidence:
    flags: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    card_faults: tuple[str, ...] = ()    # hardware Xid faults held on a card; they do not change this verdict
    reset_required_streak: int | None = None    # set when the streak alone fails the node
    nvml_error: str | None = None


def convert_card_to_nvml_row(card: GpuHealthCardReading) -> dict[str, Any]:
    # one card as a row of the NVML snapshot the wave's probe takes
    rows = card.remapped_rows
    return {
        "index": card.index,
        "uuid": card.uuid,
        "pci_bus_id": card.pci_bus,
        "ecc_uncorrected": card.ecc.uncorrected_volatile,
        "remapped_rows": None
        if rows is None
        else [rows.corrected or 0, rows.uncorrected or 0, int(bool(rows.pending)), int(bool(rows.failure))],
        "recovery_action": card.recovery_action,
    }


def get_dmesg_line(xid_line: XidLineReading) -> str:
    # as `dmesg` prints it: the wave's Xid judges read the kernel time from the brackets
    if xid_line.timestamp_s is None:
        return xid_line.text
    return f"[{xid_line.timestamp_s:.6f}] {xid_line.text}"


def build_nvml_only_report(reading: GpuHealthReading, card_health_before: CardHealthState) -> dict[str, Any]:
    # a read NVML laid out as the report the wave's `--nvml-only` probe prints, judged by the probe's own functions
    nvml_snapshot = {"available": True, "gpus": [convert_card_to_nvml_row(card) for card in reading.gpus]}
    xid_lines = reading.kernel.xid_lines
    xid = {
        "available": reading.kernel.error is None,
        "lines": [get_dmesg_line(xid_line) for xid_line in xid_lines],
        "last_ts": xid_lines[-1].timestamp_s if xid_lines else 0.0,
    }
    xid_after = xid_after_for_this_boot(
        card_health_before.xid_after, card_health_before.boot_id, reading.kernel.boot_id
    )
    flags, warnings = nvml_health(nvml_snapshot)
    return {
        "status": "flagged" if flags else "ok",
        "flags": flags,
        "warnings": warnings,
        "nvml": nvml_snapshot,
        "xid_faults": card_xid_faults(nvml_snapshot, xid, xid_after),
        "xid": xid,
        "boot_id": reading.kernel.boot_id,
    }


def judge_card_faults(report: dict[str, Any], before: CardHealthState) -> CardHealthState:
    # the wave's `_judge_card_faults` on a read NVML, without its storage: `held` of the answer is this read's card faults
    xid = report["xid"]
    boot_id = _boot_id(report["boot_id"])
    rebooted = before.boot_id is not None and boot_id is not None and boot_id != before.boot_id
    listed = report["nvml"]["gpus"]
    gpus = {gpu["uuid"]: gpu for gpu in listed if isinstance(gpu["uuid"], str)}
    every_card_named = bool(listed) and len(gpus) == len(listed)
    every_card_tied = every_card_named and all(isinstance(gpu["pci_bus_id"], str) for gpu in listed)
    log_seen: bool = xid["available"]
    if log_seen and (every_card_tied or before.xid_after is None or rebooted):
        xid_after = xid["last_ts"]
    else:
        # an old boot's time would skip this boot's early lines
        xid_after = 0.0 if rebooted else before.xid_after
    held = [
        fault
        for fault in before.held
        if _held_fault_proof(fault, gpus, every_card_named, rebooted, before, log_seen) is None
    ]
    # one fault per card, this read's first: a card repeating an Xid must not grow the memory
    fault_by_card: dict[str, str] = {}
    for fault in report["xid_faults"] + held:
        uuid = _card_uuid(fault)
        if uuid is not None:
            fault_by_card.setdefault(uuid, fault)
    # a card this read did not name keeps its marks: its next read still proves a reset
    reset_marks = {u: m for u, m in (before.reset_marks or {}).items() if u not in gpus and not rebooted}
    kept = {} if rebooted else before.reset_marks or {}
    reset_marks.update({u: m for u, gpu in gpus.items() if (m := _reset_marks(gpu, kept.get(u, []), log_seen))})
    return CardHealthState(
        xid_after=xid_after,
        boot_id=boot_id or before.boot_id,
        held=list(fault_by_card.values()),
        reset_marks=reset_marks,
    )


class GpuMemoryHealthCheck(Check):
    name = "gpu_memory_health"
    family = Family.READS
    target_kind = TargetKind.NODE
    memory_type = GpuMemoryHealthMemory

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadGpuHealth()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # each card's standing memory faults in one NVML read, with the reset streak and the card health carried between reads
        reading: GpuHealthReading = check_input.readings[ReadGpuHealth]
        memory: GpuMemoryHealthMemory = check_input.memory or GpuMemoryHealthMemory()
        checked_at = check_input.checked_at
        # a card dropped from a partly failed read is not read as healthy: the wave's probe reads all cards or none
        if not reading.nvml.available or reading.nvml.error is not None:
            return Decision(
                Verdict.UNKNOWN,
                reason=GpuMemoryHealthUnknown.GPU_MEMORY_HEALTH_NOT_READ,
                next_memory=replace(memory, decided_at=checked_at),
                evidence=GpuMemoryHealthEvidence(nvml_error=_cap(reading.nvml.error)),
            )

        is_card_health_remembered = (
            memory.decided_at is not None and checked_at - memory.decided_at < CARD_HEALTH_TTL_SECONDS
        )
        card_health_before = memory.card_health if is_card_health_remembered else CardHealthState()
        report = build_nvml_only_report(reading, card_health_before)
        card_health = judge_card_faults(report, card_health_before)

        warnings_by_card = _reset_required_by_card(report)
        streak_before = memory.reset_required_streak_by_card
        streak_by_card = {card: streak_before.get(card, 0) + 1 for card in warnings_by_card}
        unread_gpu_uuids = {gpu["uuid"] for gpu in report["nvml"]["gpus"] if gpu["recovery_action"] is None}
        # a read ends the run of every card it does not name and did read; an unread card keeps its run
        unread_streak_by_card = {
            card: streak
            for card, streak in streak_before.items()
            if card in unread_gpu_uuids and card not in warnings_by_card
        }
        next_memory = GpuMemoryHealthMemory(
            card_health=card_health,
            reset_required_streak_by_card={**unread_streak_by_card, **streak_by_card},
            decided_at=checked_at,
        )

        is_flagged = report["status"] == "flagged"
        failing_cards = [card for card, streak in streak_by_card.items() if streak >= RESET_REQUIRED_STREAK_LIMIT]
        flags = report["flags"] if is_flagged else [w for card in failing_cards for w in warnings_by_card[card]]
        evidence = GpuMemoryHealthEvidence(
            flags=tuple(_cap(flags)),
            warnings=tuple(_cap(report["warnings"])),
            card_faults=tuple(_cap(card_health.held)),
            reset_required_streak=None if is_flagged or not failing_cards else max(map(streak_by_card.get, failing_cards)),
        )
        if (is_flagged or failing_cards) and settings.GPU_MEMORY_HEALTH_ENFORCEMENT_ENABLED:
            reason = (
                GpuMemoryHealthFailure.GPU_MEMORY_REPORTED_BROKEN
                if is_flagged
                else GpuMemoryHealthFailure.GPU_RECOVERY_ACTION_STILL_REQUIRED
            )
            return Decision(Verdict.FAILED, reason=reason, next_memory=next_memory, evidence=evidence)
        return Decision(Verdict.OK, next_memory=next_memory, evidence=evidence)
