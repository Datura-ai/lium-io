"""What a check is: its family, its target kind, the one input of its rule and the decision it returns."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, ClassVar, Generic, TypeVar

from protocol.vc_protocol.compute_requests import RentedExecutorsResponse

from scheduler.commands.base import Command
from scheduler.targets import Target

Memory = TypeVar("Memory")
Evidence = TypeVar("Evidence")


class Family(StrEnum):
    # one family = one task per node; a StrEnum so the table stores the plain word
    TELEMETRY = "telemetry"
    POD_WATCH = "pod_watch"
    READS = "reads"
    PORTS = "ports"
    GPU = "gpu"
    NETWORK = "network"
    RENTAL_PROBE = "rental_probe"
    HOST_CONFIG = "host_config"    # probes that start containers; rare
    HOST_UPKEEP = "host_upkeep"


class TargetKind(StrEnum):
    NODE = "node"    # rented or not
    IDLE_NODE = "idle_node"
    RENTED_POD = "rented_pod"


class Verdict(StrEnum):
    OK = "ok"
    FAILED = "failed"
    UNKNOWN = "unknown"    # changes nothing: the previous verdict stands


@dataclass(frozen=True)
class Decision(Generic[Memory, Evidence]):
    # what every check returns; the scheduler saves it without knowing the check
    verdict: Verdict
    reason: str | None = None              # short code of why it failed
    next_memory: Memory | None = None      # handed back to the same check next time
    evidence: Evidence | None = None       # the figures behind the verdict, saved and published with it
    recheck_after_minutes: float | None = None    # sooner than the family period


@dataclass(frozen=True)
class CheckInput(Generic[Memory]):
    # the one input of every rule
    target: Target
    readings: dict[type[Command], Any]     # what this check's own commands returned
    backend_data: RentedExecutorsResponse
    memory: Memory | None
    checked_at: float    # unix time of this decision; a rule never reads the clock itself


class Check(Generic[Memory]):
    name: ClassVar[str]
    family: ClassVar[Family]
    target_kind: ClassVar[TargetKind]
    memory_type: ClassVar[type | None] = None    # how the table reads the saved memory back
    # checks of the node itself; while one of them stands failed this check is not started
    blocked_by: ClassVar[tuple[type["Check"], ...]] = ()
    # False: only a changed verdict is published; True for a check whose evidence is the news each time
    is_every_decision_published: ClassVar[bool] = False

    def get_needed_commands(self, target: Any) -> list[Command]:
        raise NotImplementedError

    def decide_verdict(self, check_input: CheckInput[Memory]) -> Decision[Memory, Any]:
        raise NotImplementedError
