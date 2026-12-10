from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from scheduler.checks.base import Check, CheckInput, Decision, Family, StartBlocker, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.cuda_probe import CudaCallErrorReading
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.commands.nvlink import (
    NvlinkBoardProbe,
    NvlinkMulticastReading,
    NvlinkProbeStatus,
    ProbeNvlinkMulticastOnNvlinkBoard,
)
from scheduler.targets import Node
from services.task.checks.nvlink_fault import MAX_CHARS, _full_sxm_board_gpu, _missing_nvlink_on_sxm_board

# the wave's ADD_DEVICE_UNKNOWN_ERROR as the call and the code it answered
ADD_DEVICE_FUNCTION = "cuMulticastAddDevice"
CUDA_ERROR_UNKNOWN = 999


class NvlinkFaultFailure(StrEnum):
    NVLINK_MISSING = "nvlink_missing"
    NVLINK_FAULT = "nvlink_fault"
    NVLINK_MULTICAST_FAILED = "nvlink_multicast_failed"


class NvlinkFaultUnknown(StrEnum):
    NVLINK_PROBE_ERROR = "nvlink_probe_error"


@dataclass(frozen=True)
class NvlinkFaultEvidence:
    probe_status: NvlinkProbeStatus | None = None    # None: the board was not probed
    gpus: int | None = None
    size_mb: int | None = None
    error: str | None = None
    cuda_error: CudaCallErrorReading | None = None
    missing_nvlink: dict[str, Any] | None = None    # the board that should have NVLink and reports none


def is_add_device_unknown_error(cuda_error: CudaCallErrorReading | None) -> bool:
    return (
        cuda_error is not None and cuda_error.function == ADD_DEVICE_FUNCTION and cuda_error.code == CUDA_ERROR_UNKNOWN
    )


def build_probe_evidence(reading: NvlinkMulticastReading) -> NvlinkFaultEvidence:
    # the node wrote the reading: its text is cut
    return NvlinkFaultEvidence(
        probe_status=reading.status,
        gpus=reading.gpus,
        size_mb=reading.size_mb,
        error=None if reading.error is None else reading.error[:MAX_CHARS],
        cuda_error=reading.cuda_error,
    )


class NvlinkFaultCheck(Check):
    name = "nvlink_fault"
    family = Family.GPU
    target_kind = TargetKind.IDLE_NODE
    start_blockers = (
        StartBlocker.NO_TELEMETRY,
        StartBlocker.DOCKER_NOT_ANSWERING,
        StartBlocker.CONTAINER_JUST_STARTED,
        StartBlocker.PROBE_CONTAINER_RUNNING,
        StartBlocker.RENTAL_CONTAINER_PRESENT,
    )

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs(), ProbeNvlinkMulticastOnNvlinkBoard()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # the board the specs name and, on a board with NVLink between every card, the multicast probe's answer
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        board_probe: NvlinkBoardProbe = check_input.readings[ProbeNvlinkMulticastOnNvlinkBoard]
        specs = machine_specs.specs
        reading = board_probe.reading
        if reading is None:
            missing_nvlink = _missing_nvlink_on_sxm_board(specs, specs.get("interconnect"))
            if missing_nvlink is not None:
                return Decision(
                    Verdict.FAILED,
                    reason=NvlinkFaultFailure.NVLINK_MISSING,
                    evidence=NvlinkFaultEvidence(missing_nvlink=missing_nvlink),
                )
            return Decision(Verdict.OK, evidence=NvlinkFaultEvidence())
        evidence = build_probe_evidence(reading)
        if reading.status is NvlinkProbeStatus.FAULT:
            return Decision(Verdict.FAILED, reason=NvlinkFaultFailure.NVLINK_FAULT, evidence=evidence)
        if reading.status is NvlinkProbeStatus.ERROR:
            if is_add_device_unknown_error(reading.cuda_error) and _full_sxm_board_gpu(specs) is not None:
                return Decision(Verdict.FAILED, reason=NvlinkFaultFailure.NVLINK_MULTICAST_FAILED, evidence=evidence)
            return Decision(Verdict.UNKNOWN, reason=NvlinkFaultUnknown.NVLINK_PROBE_ERROR, evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)
