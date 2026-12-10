from dataclasses import dataclass
from enum import StrEnum

from core.config import settings
from scheduler.checks.base import CONTAINER_PROBE_START_BLOCKERS, Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.commands.port_probe import (
    OutsideReading,
    PortProbeReading,
    PortProbeVerification,
    StartPortProbe,
    VerifyPortProbe,
)
from scheduler.targets import Node
from services.const import BATCH_PORT_VERIFICATION_SIZE, MIN_PORT_COUNT, PORT_VERIFY_FIRST_MISS_TTL_SECONDS

PORT_PROBE_LIFETIME_SECONDS = 30


class PortsReason(StrEnum):
    INSUFFICIENT_PORTS = "insufficient_ports"
    INSUFFICIENT_PORTS_FOR_SPLITS = "insufficient_ports_for_splits"
    DOCKER_REFUSED_PROBE = "docker_refused_probe"
    PROBE_EXPIRED = "probe_expired"


@dataclass(frozen=True)
class PortsMemory:
    port_miss_at: float | None = None       # unix time of the last probe that left a published port unanswered
    outside_miss_at: float | None = None    # unix time the outside prober last reached none; None once it reached one


@dataclass(frozen=True)
class PortsEvidence:
    declared_port_count: int
    published_port_count: int
    answered_port_count: int
    filler_port_count: int    # held by the node's fillers and counted without a fetch
    required_port_count: int
    outside_reading: OutsideReading
    is_outside_miss_repeated: bool


@dataclass(frozen=True)
class RefusedPortProbeEvidence:
    docker_error: str


def get_required_port_count(gpu_count: int, gpu_splitting_min_count: int | None) -> int:
    # the floor, and for a node offered as GPU splits the floor for each split, as the wave's `split_port_requirement`
    if not gpu_splitting_min_count or gpu_splitting_min_count <= 0:
        return MIN_PORT_COUNT
    split_count: int = gpu_count // gpu_splitting_min_count
    return max(split_count * MIN_PORT_COUNT, MIN_PORT_COUNT)


def is_within_miss_window(miss_at: float | None, checked_at: float) -> bool:
    return miss_at is not None and checked_at - miss_at <= PORT_VERIFY_FIRST_MISS_TTL_SECONDS


class PortsCheck(Check):
    name = "ports"
    family = Family.PORTS
    target_kind = TargetKind.IDLE_NODE
    memory_type = PortsMemory
    start_blockers = CONTAINER_PROBE_START_BLOCKERS

    def get_needed_commands(self, target: Node) -> list[Command]:
        # no port hold: rental creation removes running `port_test_` containers before it binds the pod's ports
        start_port_probe = StartPortProbe(
            max_port_count=BATCH_PORT_VERIFICATION_SIZE, lifetime_seconds=PORT_PROBE_LIFETIME_SECONDS
        )
        # the specs are read first, so the listeners' lifetime is not spent on them
        return [
            ReadMachineSpecs(),
            start_port_probe,
            VerifyPortProbe(public_address=target.public_address, start_port_probe=start_port_probe),
        ]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # the renting ports of an idle node that answer from the validator, with its fillers' ports, against the floor
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        port_probe: PortProbeReading = check_input.readings[StartPortProbe]
        verification: PortProbeVerification = check_input.readings[VerifyPortProbe]
        memory: PortsMemory = check_input.memory or PortsMemory()
        checked_at: float = check_input.checked_at
        # a probe that measured nothing publishes nothing: the ports of the last measurement stand
        if port_probe.docker_error is not None:
            return Decision(
                Verdict.UNKNOWN,
                reason=PortsReason.DOCKER_REFUSED_PROBE,
                next_memory=memory,
                evidence=RefusedPortProbeEvidence(port_probe.docker_error),
            )
        if verification.is_probe_expired:
            return Decision(Verdict.UNKNOWN, reason=PortsReason.PROBE_EXPIRED, next_memory=memory)

        # one outside reading is no verdict, as in the wave: only the second in a row inside the window counts
        has_outside_reached_none: bool = verification.outside_reading is OutsideReading.REACHED_NONE
        is_outside_miss_repeated: bool = has_outside_reached_none and is_within_miss_window(
            memory.outside_miss_at, checked_at
        )
        is_unreachable_for_renters: bool = is_outside_miss_repeated and settings.EXTERNAL_PORT_PROBE_ENFORCE
        answered_ports: list[int] = []
        filler_ports: list[int] = []
        if not is_unreachable_for_renters:
            answered_ports = [port.external for port in verification.answered_ports]
            # a rental removes the filler and frees its ports, so they count without a fetch
            backend_filler_ports = check_input.backend_data.get_filler_ports(check_input.target.executor_id)
            filler_ports = sorted(set(backend_filler_ports) - set(answered_ports))
        verified_ports: list[int] = answered_ports + filler_ports
        required_port_count: int = get_required_port_count(
            machine_specs.gpu_count, check_input.backend_data.gpu_splitting_config.get(check_input.target.executor_id)
        )

        # the first miss inside the window is marked for the scoring, as in the wave; a pass never clears the record
        is_port_miss: bool = len(answered_ports) < len(port_probe.published_ports) or not answered_ports
        is_first_port_miss: bool = is_port_miss and not is_within_miss_window(memory.port_miss_at, checked_at)
        outside_miss_at: float | None = memory.outside_miss_at
        if has_outside_reached_none:
            outside_miss_at = checked_at
        if verification.outside_reading is OutsideReading.REACHED:
            outside_miss_at = None
        next_memory = PortsMemory(
            port_miss_at=checked_at if is_port_miss else memory.port_miss_at, outside_miss_at=outside_miss_at
        )
        evidence = PortsEvidence(
            declared_port_count=port_probe.declared_port_count,
            published_port_count=len(port_probe.published_ports),
            answered_port_count=len(verification.answered_ports),
            filler_port_count=len(filler_ports),
            required_port_count=required_port_count,
            outside_reading=verification.outside_reading,
            is_outside_miss_repeated=is_outside_miss_repeated,
        )
        spec_values = {
            "verified_ports": verified_ports,
            "available_port_count": len(verified_ports),
            "port_range": port_probe.port_range,
            "port_mappings": port_probe.port_mappings,
            "port_verify_first_miss": is_first_port_miss,
        }
        if len(verified_ports) >= required_port_count:
            return Decision(Verdict.OK, next_memory=next_memory, evidence=evidence, spec_values=spec_values)
        has_the_floor: bool = len(verified_ports) >= MIN_PORT_COUNT
        return Decision(
            Verdict.FAILED,
            reason=PortsReason.INSUFFICIENT_PORTS_FOR_SPLITS if has_the_floor else PortsReason.INSUFFICIENT_PORTS,
            next_memory=next_memory,
            evidence=evidence,
            spec_values=spec_values,
        )
