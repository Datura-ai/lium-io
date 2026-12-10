from dataclasses import dataclass, replace
from enum import StrEnum

from core.config import settings
from scheduler.checks.base import Check, CheckInput, Decision, Family, StartBlocker, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.pinned_memory import (
    PinnedDeviceReading,
    PinnedFaultKind,
    PinnedMemoryReading,
    PinnedProbeStatus,
    ProbePinnedMemory,
    TeeEvidenceReading,
)
from scheduler.targets import Node
from services.task.checks.pinned_memory_probe import MAX_GPUS, _cap


class PinnedMemoryFailure(StrEnum):
    PINNED_COPY_FAULT = "pinned_copy_fault"
    PINNED_COPY_HUNG = "pinned_copy_hung"    # every faulted card only never finished its copy


class PinnedMemoryUnknown(StrEnum):
    PINNED_MEMORY_PROBE_ERROR = "pinned_memory_probe_error"


@dataclass(frozen=True)
class PinnedMemoryEvidence:
    status: PinnedProbeStatus
    elapsed_s: float
    devices: tuple[PinnedDeviceReading, ...]
    faults: tuple[str, ...]
    tee: TeeEvidenceReading
    error: str | None


def has_only_hung_copies(reading: PinnedMemoryReading) -> bool:
    faulted_devices = [device for device in reading.devices if device.status is PinnedProbeStatus.FAULT]
    return bool(faulted_devices) and all(
        device.fault is PinnedFaultKind.WORKER_HUNG_DURING_COPY for device in faulted_devices
    )


def build_evidence(reading: PinnedMemoryReading) -> PinnedMemoryEvidence:
    # the node wrote the reading: its lists and texts are cut by the wave's own caps
    tee = reading.tee
    return PinnedMemoryEvidence(
        status=reading.status,
        elapsed_s=reading.elapsed_s,
        devices=tuple(
            replace(device, name=_cap(device.name), error=_cap(device.error)) for device in reading.devices[:MAX_GPUS]
        ),
        faults=tuple(_cap(list(reading.faults))),
        tee=replace(
            tee,
            cpuinfo_error=_cap(tee.cpuinfo_error),
            gpu_cc_mode=_cap(tee.gpu_cc_mode),
            gpu_cc_mode_error=_cap(tee.gpu_cc_mode_error),
        ),
        error=_cap(reading.error),
    )


class PinnedMemoryCheck(Check):
    name = "pinned_memory"
    family = Family.GPU
    target_kind = TargetKind.IDLE_NODE
    start_blockers = (
        StartBlocker.NO_TELEMETRY,
        StartBlocker.DOCKER_NOT_ANSWERING,
        StartBlocker.CONTAINER_JUST_STARTED,
        StartBlocker.PROBE_CONTAINER_RUNNING,
        StartBlocker.RENTAL_CONTAINER_PRESENT,
        StartBlocker.GPU_BUSY,
    )

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ProbePinnedMemory()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # each card's round trip of a pinned host buffer on an idle node
        reading: PinnedMemoryReading = check_input.readings[ProbePinnedMemory]
        evidence = build_evidence(reading)
        if reading.status is PinnedProbeStatus.ERROR:
            return Decision(Verdict.UNKNOWN, reason=PinnedMemoryUnknown.PINNED_MEMORY_PROBE_ERROR, evidence=evidence)
        if reading.status is PinnedProbeStatus.FAULT and settings.PINNED_MEMORY_PROBE_CHECK_ENABLED:
            reason = (
                PinnedMemoryFailure.PINNED_COPY_HUNG
                if has_only_hung_copies(reading)
                else PinnedMemoryFailure.PINNED_COPY_FAULT
            )
            return Decision(Verdict.FAILED, reason=reason, evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)
