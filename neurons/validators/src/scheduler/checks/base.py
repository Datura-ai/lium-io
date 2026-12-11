"""What a check is: its family, its target kind, the one input of its rule and the decision it returns."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, ClassVar

from scheduler.commands.base import Command
from scheduler.storage import NodeBackendData
from scheduler.targets import Target

class Family(StrEnum):
    # one family = one task per node; a StrEnum so the table stores the plain word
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


class StartBlocker(StrEnum):
    # why a due check is not started now; the next pass asks again
    NO_TELEMETRY = "no_telemetry"            # the node did not answer the cheap read of this pass
    DISK_NOT_HEALTHY = "disk_not_healthy"    # the disk checks do not stand ok
    DOCKER_NOT_ANSWERING = "docker_not_answering"            # the daemon gave no container list in time
    CONTAINER_JUST_STARTED = "container_just_started"        # a rental or another probe is coming up
    PROBE_CONTAINER_RUNNING = "probe_container_running"      # an earlier probe is still at work
    RENTAL_CONTAINER_PRESENT = "rental_container_present"    # a rental is starting or ending on a node listed idle
    GPU_BUSY = "gpu_busy"                    # a card is at work or holds memory: a filler, or a job the backend does not list


# for a check that runs containers on the node
CONTAINER_PROBE_START_BLOCKERS: tuple[StartBlocker, ...] = (
    StartBlocker.NO_TELEMETRY,
    StartBlocker.DISK_NOT_HEALTHY,
    StartBlocker.DOCKER_NOT_ANSWERING,
    StartBlocker.CONTAINER_JUST_STARTED,
    StartBlocker.PROBE_CONTAINER_RUNNING,
    StartBlocker.RENTAL_CONTAINER_PRESENT,
)


class Verdict(StrEnum):
    OK = "ok"
    FAILED = "failed"
    UNKNOWN = "unknown"    # changes nothing: the previous verdict stands


@dataclass(frozen=True)
class Decision:
    # what every check returns; the scheduler saves it without knowing the check
    verdict: Verdict
    reason: str | None = None              # short code of why it failed
    next_memory: Any | None = None         # handed back to the same check next time
    evidence: Any | None = None            # the figures behind the verdict, saved and published with it
    spec_values: dict[str, Any] | None = None    # keys of the node's published specs this check owns
    recheck_after_minutes: float | None = None    # sooner than the family period


@dataclass(frozen=True)
class KnownVerdict:
    # the last verdict of another check on the same node, as the table had it when the pass began
    verdict: Verdict
    verdict_at: float    # unix time it was last decided: the rule judges whether that is fresh enough


@dataclass(frozen=True)
class CheckInput:
    # the one input of every rule
    target: Target
    readings: dict[type[Command], Any]     # what this check's own commands returned
    backend_data: NodeBackendData
    memory: Any | None                     # what the rule returned as next_memory last time
    checked_at: float    # unix time of this decision; a rule never reads the clock itself
    # of the checks named in `needed_checks`; a check never decided on this node is absent
    known_verdicts: dict[type["Check"], KnownVerdict] = field(default_factory=dict)


class Check:
    name: ClassVar[str]
    family: ClassVar[Family]
    target_kind: ClassVar[TargetKind]
    uses_machine_and_initial_registration: ClassVar[bool] = False
    memory_type: ClassVar[type | None] = None    # how the table reads the saved memory back
    period_seconds: ClassVar[float | None] = None    # the check's own period; None runs at the family's period
    # what must not hold on the node when this check starts; judged in `start_conditions.py` before every start
    start_blockers: ClassVar[tuple[StartBlocker, ...]] = ()
    # checks on the same node whose last verdict this rule reads
    needed_checks: ClassVar[tuple[type["Check"], ...]] = ()

    def get_needed_commands(self, target: Any) -> list[Command]:
        raise NotImplementedError

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        raise NotImplementedError
