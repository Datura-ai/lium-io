from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.targets import Node
from services.task.checks.gpu_thermal_throttle import (
    BRAKE_SEEN_SECONDS,
    THERMAL_HOLD_SECONDS,
    _clears_hold,
    judge_gpu,
)


class GpuThermalThrottleFailure(StrEnum):
    GPU_THERMAL_COLLAPSE = "gpu_thermal_collapse"


class GpuThermalThrottleUnknown(StrEnum):
    # the wave proves a held card under its own GPU load, which this check does not run
    HELD_CARD_NEEDS_LOAD_READING = "held_card_needs_load_reading"


@dataclass(frozen=True)
class GpuThrottleFinding:
    # judge_gpu's finding for one card, field for field
    uuid: str | None
    name: str | None
    utilization_pct: float
    temperature_c: float | None
    graphics_clock_mhz: float | None
    max_graphics_clock_mhz: float | None
    clock_ratio: float | None
    clocks_event_reasons: str | None
    reasons: tuple[str, ...]
    causes: tuple[str, ...]
    power_brake: bool
    brake_confirmable: bool
    collapsed: bool


@dataclass(frozen=True)
class BrakeSighting:
    gpu_uuid: str
    first_seen_at: float    # unix time


@dataclass(frozen=True)
class GpuThermalThrottleMemory:
    brake_sightings: tuple[BrakeSighting, ...] = ()
    held_gpu_uuids: tuple[str, ...] = ()
    hold_renewed_at: float | None = None    # unix time


@dataclass(frozen=True)
class GpuThermalThrottleEvidence:
    findings: tuple[GpuThrottleFinding, ...]
    held_gpu_uuids: tuple[str, ...]


def convert_judged_gpu_to_finding(judged_gpu: dict[str, Any]) -> GpuThrottleFinding:
    return GpuThrottleFinding(**{**judged_gpu, "reasons": tuple(judged_gpu["reasons"]), "causes": tuple(judged_gpu["causes"])})


class GpuThermalThrottleCheck(Check[GpuThermalThrottleMemory]):
    name = "gpu_thermal_throttle"
    family = Family.READS
    target_kind = TargetKind.NODE
    memory_type = GpuThermalThrottleMemory

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs()]

    def decide_verdict(
        self, check_input: CheckInput[GpuThermalThrottleMemory]
    ) -> Decision[GpuThermalThrottleMemory, GpuThermalThrottleEvidence]:
        # each busy card's clock and slowdown bits, with the brake sightings and the hold carried between readings
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        memory: GpuThermalThrottleMemory = check_input.memory or GpuThermalThrottleMemory()
        now = check_input.checked_at
        gpu_details = [detail for detail in machine_specs.gpu_details if isinstance(detail, dict)]
        findings = [convert_judged_gpu_to_finding(judged) for judged in map(judge_gpu, gpu_details) if judged]
        proven_gpu_uuids = {detail.get("uuid") for detail in gpu_details if _clears_hold(detail)}

        earlier_sightings = {
            sighting.gpu_uuid: sighting.first_seen_at
            for sighting in memory.brake_sightings
            if now - sighting.first_seen_at < BRAKE_SEEN_SECONDS
        }
        braked_gpu_uuids = {
            finding.uuid for finding in findings if finding.brake_confirmable and isinstance(finding.uuid, str)
        }
        next_sightings = {
            gpu_uuid: first_seen_at
            for gpu_uuid, first_seen_at in earlier_sightings.items()
            if gpu_uuid not in proven_gpu_uuids
        }
        next_sightings.update({gpu_uuid: now for gpu_uuid in braked_gpu_uuids if gpu_uuid not in next_sightings})
        findings = [
            replace(finding, collapsed=True) if finding.uuid in braked_gpu_uuids & earlier_sightings.keys() else finding
            for finding in findings
        ]

        collapsed_findings = [finding for finding in findings if finding.collapsed]
        collapsed_gpu_uuids = {finding.uuid for finding in collapsed_findings if isinstance(finding.uuid, str)}
        is_hold_live = memory.hold_renewed_at is not None and now - memory.hold_renewed_at < THERMAL_HOLD_SECONDS
        marked_gpu_uuids = set(memory.held_gpu_uuids) if is_hold_live else set()
        listed_gpu_uuids = [detail.get("uuid") for detail in gpu_details]
        # a marked card the reading no longer lists was replaced; a row without a uuid could be any marked card
        if listed_gpu_uuids and all(isinstance(gpu_uuid, str) and gpu_uuid for gpu_uuid in listed_gpu_uuids):
            still_listed_gpu_uuids = marked_gpu_uuids & set(listed_gpu_uuids)
        else:
            still_listed_gpu_uuids = marked_gpu_uuids
        held_gpu_uuids = (still_listed_gpu_uuids - (proven_gpu_uuids - collapsed_gpu_uuids)) | collapsed_gpu_uuids
        is_hold_renewed = bool(collapsed_gpu_uuids) or held_gpu_uuids != marked_gpu_uuids

        next_memory = GpuThermalThrottleMemory(
            brake_sightings=tuple(
                BrakeSighting(gpu_uuid=gpu_uuid, first_seen_at=first_seen_at)
                for gpu_uuid, first_seen_at in sorted(next_sightings.items())
            ),
            held_gpu_uuids=tuple(sorted(held_gpu_uuids)),
            hold_renewed_at=now if is_hold_renewed else memory.hold_renewed_at,
        )
        evidence = GpuThermalThrottleEvidence(findings=tuple(findings), held_gpu_uuids=next_memory.held_gpu_uuids)
        if collapsed_findings:
            return Decision(
                Verdict.FAILED,
                reason=GpuThermalThrottleFailure.GPU_THERMAL_COLLAPSE,
                next_memory=next_memory,
                evidence=evidence,
            )
        if held_gpu_uuids:
            return Decision(
                Verdict.UNKNOWN,
                reason=GpuThermalThrottleUnknown.HELD_CARD_NEEDS_LOAD_READING,
                next_memory=next_memory,
                evidence=evidence,
            )
        return Decision(Verdict.OK, next_memory=next_memory, evidence=evidence)
