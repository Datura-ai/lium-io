from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from miner_jobs.gpu_fault_probe import nvml_faults, pci_key, xid_faults
from scheduler.checks.base import Check, CheckInput, Decision, Family, StartBlocker, TargetKind, Verdict
from scheduler.checks.gpu_memory_health import convert_card_to_nvml_row, get_dmesg_line
from scheduler.commands.base import Command
from scheduler.commands.cuda_probe import ProbeErrorKind
from scheduler.commands.gpu_fault import (
    GpuFaultDeviceReading,
    GpuFaultProbeStatus,
    GpuFaultReading,
    NvmlSnapshotReading,
    ProbeGpuFault,
)
from scheduler.targets import Node
from services.task.checks.gpu_fault_probe import (
    MAX_FAULT_CHARS,
    MAX_FAULT_LINES,
    PROBE_SECONDS,
    UNKNOWN_STREAK_LIMIT,
    _cap,
    _capped_xid,
    _summary,
)

# the device figures the wave's summary keeps
WAVE_DEVICE_FIELDS = ("name", "pci_bus_id", "error", "rounds", "work_s", "elapsed_s", "working_set_mb", "jit_ms")


class GpuFaultFailure(StrEnum):
    GPU_FAULT = "gpu_fault"
    GPU_FAULT_PROBE_NO_VERDICT_STREAK = "gpu_fault_probe_no_verdict_streak"


class GpuFaultUnknown(StrEnum):
    GPU_FAULT_PROBE_ERROR = "gpu_fault_probe_error"
    GPU_FAULT_PROBE_CARD_BUSY = "gpu_fault_probe_card_busy"    # the probe never started on a card whose memory is taken


@dataclass(frozen=True)
class GpuFaultMemory:
    # what the wave keeps in its process between cycles
    unknown_streak: int = 0


@dataclass(frozen=True)
class GpuFaultEvidence:
    probe: dict[str, Any]    # the wave's summary of the report
    error: str | None = None
    xid: dict[str, Any] | None = None    # set with a fault
    unknown_streak: int | None = None    # set when the streak alone fails the node


def convert_device_to_wave_row(device: GpuFaultDeviceReading) -> dict[str, Any]:
    # one card as a row of the wave's report: a figure the card did not reach is absent
    row: dict[str, Any] = {"index": device.index, "status": device.status.value}
    for field_name in WAVE_DEVICE_FIELDS:
        value = getattr(device, field_name)
        if value is not None:
            row[field_name] = value
    return row


def build_wave_nvml_snapshot(snapshot: NvmlSnapshotReading) -> dict[str, Any]:
    # a read NVML as the snapshot the wave's probe takes; a partly failed read names no card, as the wave's does
    if snapshot.nvml.available and snapshot.nvml.error is None:
        return {"available": True, "gpus": [convert_card_to_nvml_row(card) for card in snapshot.gpus]}
    if snapshot.nvml.error is None:
        return {"available": False}
    return {"available": False, "error": snapshot.nvml.error}


def build_wave_report(reading: GpuFaultReading) -> dict[str, Any]:
    # the reading laid out as the report the wave's probe prints, its NVML and Xid changes judged by the probe's own functions
    report: dict[str, Any] = {
        "status": reading.status.value,
        "devices": [convert_device_to_wave_row(device) for device in reading.devices],
        "faults": list(reading.faults),
        "elapsed_s": reading.elapsed_s,
        "error": reading.error,
    }
    if reading.nvml_before is None or reading.nvml_after is None or reading.xid is None:
        return report

    nvml_before = build_wave_nvml_snapshot(reading.nvml_before)
    nvml_after = build_wave_nvml_snapshot(reading.nvml_after)
    # the cards this run speaks for: the workers' own PCI ids and NVML's
    probed_bus_ids = {pci_key(device.pci_bus_id) for device in reading.devices}
    probed_bus_ids |= {pci_key(gpu["pci_bus_id"]) for gpu in nvml_before.get("gpus") or []}
    xid = reading.xid
    xid_before = {"available": xid.available, "lines": []}
    xid_after = {"available": xid.available, "lines": [get_dmesg_line(xid_line) for xid_line in xid.new_lines]}
    xid_fault_lines, other_new_xid_lines = xid_faults(xid_before, xid_after, probed_bus_ids - {None})

    report["nvml_before"] = nvml_before
    report["nvml_after"] = nvml_after
    report["xid"] = {
        "available": xid.available,
        "count": xid.count,
        "last": [get_dmesg_line(xid_line) for xid_line in xid.last],
        "error": xid.error,
        "other_new": other_new_xid_lines,
    }
    report["faults"] = [*xid_fault_lines, *nvml_faults(nvml_before, nvml_after), *reading.faults]
    if report["faults"] or reading.status is GpuFaultProbeStatus.FAULT:
        report["status"] = "fault"
    elif reading.status is GpuFaultProbeStatus.OK and nvml_before["available"] and not nvml_after["available"]:
        # the counters after the run were never read: no verdict
        report["status"] = "error"
        report["error"] = f"NVML after the run: {nvml_after.get('error', 'unavailable')}"
    return report


def has_only_busy_cards(reading: GpuFaultReading) -> bool:
    # the wave's `_only_busy_vram` on the typed error kind
    cards_without_verdict = [device for device in reading.devices if device.status is not GpuFaultProbeStatus.OK]
    return bool(cards_without_verdict) and all(
        device.status is GpuFaultProbeStatus.ERROR and device.error_kind is ProbeErrorKind.NOT_ENOUGH_FREE_VRAM
        for device in cards_without_verdict
    )


class GpuFaultCheck(Check):
    name = "gpu_fault"
    family = Family.GPU
    target_kind = TargetKind.IDLE_NODE
    memory_type = GpuFaultMemory
    start_blockers = (
        StartBlocker.NO_TELEMETRY,
        StartBlocker.DOCKER_NOT_ANSWERING,
        StartBlocker.CONTAINER_JUST_STARTED,
        StartBlocker.PROBE_CONTAINER_RUNNING,
        StartBlocker.RENTAL_CONTAINER_PRESENT,
        StartBlocker.GPU_BUSY,
    )

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ProbeGpuFault(seconds=PROBE_SECONDS, hang_in_kernels_is_fault=False)]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # each card's kernel rounds on an idle node, with the run of answers without a verdict carried between checks
        reading: GpuFaultReading = check_input.readings[ProbeGpuFault]
        memory: GpuFaultMemory = check_input.memory or GpuFaultMemory()
        report = build_wave_report(reading)
        probe_summary = _summary(report)
        status = report["status"]
        if status == "ok":
            return Decision(Verdict.OK, next_memory=GpuFaultMemory(), evidence=GpuFaultEvidence(probe=probe_summary))
        if status == "fault":
            fault_lines = "; ".join(str(fault) for fault in _cap(report["faults"]) if fault is not None)
            evidence = GpuFaultEvidence(
                probe=probe_summary,
                error=(fault_lines or "fault")[: MAX_FAULT_LINES * MAX_FAULT_CHARS],
                xid=_capped_xid(report.get("xid")),
            )
            return Decision(
                Verdict.FAILED, reason=GpuFaultFailure.GPU_FAULT, next_memory=GpuFaultMemory(), evidence=evidence
            )

        error = _cap(report["error"])
        if has_only_busy_cards(reading):
            # a busy card is not a silent one: the run is left as it was
            return Decision(
                Verdict.UNKNOWN,
                reason=GpuFaultUnknown.GPU_FAULT_PROBE_CARD_BUSY,
                next_memory=memory,
                evidence=GpuFaultEvidence(probe=probe_summary, error=error),
            )
        unknown_streak = memory.unknown_streak + 1
        next_memory = GpuFaultMemory(unknown_streak=unknown_streak)
        if unknown_streak >= UNKNOWN_STREAK_LIMIT:
            evidence = GpuFaultEvidence(
                probe=probe_summary,
                error=f"probe gave no verdict {unknown_streak} checks in a row: {error}",
                unknown_streak=unknown_streak,
            )
            return Decision(
                Verdict.FAILED,
                reason=GpuFaultFailure.GPU_FAULT_PROBE_NO_VERDICT_STREAK,
                next_memory=next_memory,
                evidence=evidence,
            )
        return Decision(
            Verdict.UNKNOWN,
            reason=GpuFaultUnknown.GPU_FAULT_PROBE_ERROR,
            next_memory=next_memory,
            evidence=GpuFaultEvidence(probe=probe_summary, error=error),
        )
