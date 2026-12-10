from dataclasses import dataclass
from enum import StrEnum
from typing import Any, ClassVar

from scheduler.commands.base import ChallengeCommand, Command, NodeCommand, OpenChallenge
from scheduler.commands.cuda_probe import CudaCallErrorReading, ProbeErrorKind
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs


class NvlinkProbeStatus(StrEnum):
    OK = "ok"
    UNSUPPORTED = "unsupported"    # a card or the driver has no multicast: nothing to bind
    FAULT = "fault"
    ERROR = "error"


@dataclass(frozen=True)
class NvlinkMulticastReading:
    status: NvlinkProbeStatus
    gpus: int | None    # the cards bound to the one multicast object; set when ok
    size_mb: int | None
    error: str | None
    error_kind: ProbeErrorKind | None
    cuda_error: CudaCallErrorReading | None    # the call behind a fault, or behind an error the driver gave a code for


@dataclass(frozen=True)
class ProbeNvlinkMulticast(NodeCommand):
    # runs on the node through liumd: one NVLink multicast object bound across every card, in a child process
    name: ClassVar[str] = "probe_nvlink_multicast/1"
    reading_type: ClassVar[type] = NvlinkMulticastReading


@dataclass(frozen=True)
class NvlinkBoardProbe:
    reading: NvlinkMulticastReading | None    # None: the specs do not name NVLink between every card, nothing was sent


def has_nvlink_between_every_card(specs: dict[str, Any]) -> bool:
    interconnect = specs.get("interconnect")
    return isinstance(interconnect, dict) and interconnect.get("nvlink") is True


class OpenNvlinkBoardProbe(OpenChallenge):
    def __init__(self, *, is_nvlink_board: bool) -> None:
        self.node_command = ProbeNvlinkMulticast() if is_nvlink_board else None

    def judge_answer(self, node_answer: NvlinkMulticastReading | None, seconds_waited: float) -> NvlinkBoardProbe:
        return NvlinkBoardProbe(reading=node_answer)

    def close(self) -> None:
        pass


@dataclass(frozen=True)
class ProbeNvlinkMulticastOnNvlinkBoard(ChallengeCommand):
    """The multicast probe, sent only to a board whose specs name NVLink between every card."""

    def get_needed_node_commands(self) -> list[NodeCommand]:
        return [ReadMachineSpecs()]

    def open_challenge(self, readings_by_command: dict[Command, Any]) -> OpenNvlinkBoardProbe:
        machine_specs: MachineSpecsReading = readings_by_command[ReadMachineSpecs()]
        return OpenNvlinkBoardProbe(is_nvlink_board=has_nvlink_between_every_card(machine_specs.specs))
