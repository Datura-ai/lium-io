import asyncio
import random
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, ClassVar

from scheduler.commands.base import Command, FollowUpCommand, NodeCommand
from services.executor_connectivity.external_probe import external_port_probe
from services.executor_connectivity.models import PortPair
from services.executor_connectivity.port_tester import PortTester
from services.executor_connectivity.port_verifiers import EXTERNAL_PROBE_SAMPLE
from services.node_host import node_session

PORT_FETCH_CONCURRENCY = 150
# a listener may bind a moment after its container starts
PORT_FETCH_ATTEMPTS = 2
PORT_FETCH_RETRY_PAUSE_SECONDS: float = 1.0
# the fetches end this long before the listeners do, so none is read against a container already gone
PROBE_STOP_MARGIN_SECONDS = 3


@dataclass(frozen=True)
class PortProbeReading:
    port_range: str | None       # the node's renting-port settings as liumd holds them
    port_mappings: str | None
    declared_port_count: int
    published_ports: tuple[PortPair, ...]    # empty when no declared port is free or docker refused the run
    token: str    # each published port answers `GET /` with `<token>:<internal port>`
    seconds_until_stop: int    # how long the listeners stay up from the answer on, at least
    docker_error: str | None    # what docker answered when it refused the run


@dataclass(frozen=True)
class StartPortProbe(NodeCommand):
    # runs on the node through liumd: one container publishes the node's free renting ports and ends by itself
    name: ClassVar[str] = "start_port_probe/1"
    reading_type: ClassVar[type] = PortProbeReading
    max_port_count: int
    lifetime_seconds: int


class OutsideReading(StrEnum):
    # what the prober outside the validator's network reached of the ports it was handed
    REACHED = "reached"
    REACHED_NONE = "reached_none"
    NOT_READ = "not_read"


@dataclass(frozen=True)
class PortProbeVerification:
    answered_ports: tuple[PortPair, ...]    # in the order the node published them
    is_probe_expired: bool    # the listeners were due to stop before every port was fetched
    outside_reading: OutsideReading


async def fetch_ports_until_answered_or_out_of_attempts(
    public_address: str, ports: tuple[PortPair, ...], token: str
) -> list[PortPair]:
    # the ports whose listener answered its own token at the node's address, in the order given
    port_tester = PortTester()
    answered_ports: set[PortPair] = set()
    unanswered_ports = list(ports)
    async with node_session(connector_kwargs={"limit": PORT_FETCH_CONCURRENCY}) as session:
        for attempt_index in range(PORT_FETCH_ATTEMPTS):
            if not unanswered_ports:
                break
            if attempt_index > 0:
                await asyncio.sleep(PORT_FETCH_RETRY_PAUSE_SECONDS)
            newly_answered_ports, unanswered_ports = await port_tester.test_many(
                session, public_address, unanswered_ports, token
            )
            answered_ports.update(newly_answered_ports)
    return [port for port in ports if port in answered_ports]


async def read_sampled_ports_from_outside(
    public_address: str, answered_ports: list[PortPair], token: str
) -> OutsideReading:
    # a few of the answered ports, fetched by the prober outside the validator's network
    outside_probe = external_port_probe()
    if outside_probe is None or not answered_ports:
        return OutsideReading.NOT_READ
    sampled_ports = random.sample(answered_ports, min(EXTERNAL_PROBE_SAMPLE, len(answered_ports)))
    reached_ports = await outside_probe.reached(public_address, sampled_ports, token)
    if reached_ports is None:
        return OutsideReading.NOT_READ
    return OutsideReading.REACHED if reached_ports else OutsideReading.REACHED_NONE


async def verify_published_ports(public_address: str, port_probe: PortProbeReading) -> PortProbeVerification:
    answered_ports = await fetch_ports_until_answered_or_out_of_attempts(
        public_address, port_probe.published_ports, port_probe.token
    )
    outside_reading = await read_sampled_ports_from_outside(public_address, answered_ports, port_probe.token)
    return PortProbeVerification(
        answered_ports=tuple(answered_ports), is_probe_expired=False, outside_reading=outside_reading
    )


@dataclass(frozen=True)
class VerifyPortProbe(FollowUpCommand):
    public_address: str
    start_port_probe: StartPortProbe

    def get_needed_node_commands(self) -> list[NodeCommand]:
        return [self.start_port_probe]

    async def run_after_node_readings(self, readings_by_command: dict[Command, Any]) -> PortProbeVerification:
        # every port the node published, fetched from here while its listener is still up
        port_probe: PortProbeReading = readings_by_command[self.start_port_probe]
        if not port_probe.published_ports:
            return PortProbeVerification(
                answered_ports=(), is_probe_expired=False, outside_reading=OutsideReading.NOT_READ
            )
        try:
            return await asyncio.wait_for(
                verify_published_ports(self.public_address, port_probe),
                timeout=port_probe.seconds_until_stop - PROBE_STOP_MARGIN_SECONDS,
            )
        except TimeoutError:
            return PortProbeVerification(
                answered_ports=(), is_probe_expired=True, outside_reading=OutsideReading.NOT_READ
            )
