"""DAH-8032: the port probe reading, built from the document liumd sends, and the fetch of the ports it published."""

import asyncio
from contextlib import asynccontextmanager

import pytest
from pydantic import TypeAdapter
from scheduler.commands import port_probe
from scheduler.commands.port_probe import (
    PORT_FETCH_ATTEMPTS,
    PORT_FETCH_CONCURRENCY,
    OutsideReading,
    PortProbeReading,
    PortProbeVerification,
    StartPortProbe,
    VerifyPortProbe,
)
from scheduler.liumd_node_command_client import get_command_input

from services.executor_connectivity.models import PortPair

PUBLIC_ADDRESS = "203.0.113.7"
TOKEN = "0a1b2c3d4e5f60718293a4b5c6d7e8f9"
START_PORT_PROBE = StartPortProbe(max_port_count=300, lifetime_seconds=30)
VERIFY_PORT_PROBE = VerifyPortProbe(public_address=PUBLIC_ADDRESS, start_port_probe=START_PORT_PROBE)
PUBLISHED_PORTS = (PortPair(9001, 40001), PortPair(9002, 40002), PortPair(9003, 40003), PortPair(9004, 40004))
PORT_PROBE_WIRE = {
    "port_range": None,
    "port_mappings": "[[9001, 40001], [9002, 40002]]",
    "declared_port_count": 2,
    "published_ports": [{"internal": 9001, "external": 40001}, {"internal": 9002, "external": 40002}],
    "token": TOKEN,
    "seconds_until_stop": 24,
    "docker_error": None,
}


def build_port_probe_reading(
    published_ports: tuple[PortPair, ...] = PUBLISHED_PORTS,
    *,
    seconds_until_stop: int = 24,
    docker_error: str | None = None,
    port_range: str | None = "40001-40004",
    port_mappings: str | None = None,
) -> PortProbeReading:
    return PortProbeReading(
        port_range=port_range,
        port_mappings=port_mappings,
        declared_port_count=len(published_ports),
        published_ports=published_ports,
        token=TOKEN,
        seconds_until_stop=seconds_until_stop,
        docker_error=docker_error,
    )


class FakeNode:
    """What stands for the node and the outside prober: which ports answer, and from which fetch on."""

    def __init__(
        self,
        *,
        answering_external_ports: set[int],
        answering_from_attempt_by_external_port: dict[int, int] | None = None,
        ports_reached_from_outside: list[PortPair] | None = None,
        has_outside_prober: bool = True,
        seconds_per_fetch: float = 0.0,
    ) -> None:
        self.answering_external_ports = answering_external_ports
        self.answering_from_attempt_by_external_port = answering_from_attempt_by_external_port or {}
        self.ports_reached_from_outside = ports_reached_from_outside
        self.has_outside_prober = has_outside_prober
        self.seconds_per_fetch = seconds_per_fetch
        self.fetch_count_by_external_port: dict[int, int] = {}
        self.fetched_addresses: set[str] = set()
        self.session_connector_limits: list[int] = []
        self.ports_handed_to_outside_prober: list[PortPair] | None = None

    async def test_one(self, session, host: str, port: PortPair, token: str) -> bool:
        await asyncio.sleep(self.seconds_per_fetch)
        self.fetched_addresses.add(host)
        fetch_count = self.fetch_count_by_external_port.get(port.external, 0) + 1
        self.fetch_count_by_external_port[port.external] = fetch_count
        answers_from_attempt = self.answering_from_attempt_by_external_port.get(port.external, 1)
        return token == TOKEN and port.external in self.answering_external_ports and fetch_count >= answers_from_attempt

    @asynccontextmanager
    async def node_session(self, connector_kwargs: dict):
        self.session_connector_limits.append(connector_kwargs["limit"])
        yield None

    async def reached(self, host: str, ports: list[PortPair], token: str) -> list[PortPair] | None:
        self.ports_handed_to_outside_prober = ports
        if self.ports_reached_from_outside is None:
            return None
        return [port for port in ports if port in self.ports_reached_from_outside]

    def get_outside_prober(self) -> "FakeNode | None":
        return self if self.has_outside_prober else None


async def verify_port_probe_against(
    fake_node: FakeNode, port_probe_reading: PortProbeReading, monkeypatch: pytest.MonkeyPatch
) -> PortProbeVerification:
    monkeypatch.setattr(port_probe.PortTester, "test_one", fake_node.test_one)
    monkeypatch.setattr(port_probe, "node_session", fake_node.node_session)
    monkeypatch.setattr(port_probe, "external_port_probe", fake_node.get_outside_prober)
    monkeypatch.setattr(port_probe, "PORT_FETCH_RETRY_PAUSE_SECONDS", 0.0)
    return await VERIFY_PORT_PROBE.run_after_node_readings({START_PORT_PROBE: port_probe_reading})


def test_the_port_probe_reading_is_built_from_the_document_liumd_sends():
    # Act
    reading = TypeAdapter(StartPortProbe.reading_type).validate_python(PORT_PROBE_WIRE)

    # Assert
    assert reading == PortProbeReading(
        port_range=None,
        port_mappings="[[9001, 40001], [9002, 40002]]",
        declared_port_count=2,
        published_ports=(PortPair(9001, 40001), PortPair(9002, 40002)),
        token=TOKEN,
        seconds_until_stop=24,
        docker_error=None,
    )


def test_the_port_probe_request_carries_the_port_cap_and_the_lifetime():
    # Act
    command_input = get_command_input(START_PORT_PROBE)

    # Assert
    assert StartPortProbe.name == "start_port_probe/1"
    assert command_input == {"max_port_count": 300, "lifetime_seconds": 30}


def test_the_verification_is_built_from_the_answer_of_its_own_port_probe():
    # Act
    needed_node_commands = VERIFY_PORT_PROBE.get_needed_node_commands()

    # Assert
    assert needed_node_commands == [START_PORT_PROBE]


@pytest.mark.asyncio
async def test_every_published_port_is_fetched_at_the_nodes_address_and_the_answering_ones_are_kept_in_order(
    monkeypatch: pytest.MonkeyPatch,
):
    # Arrange
    fake_node = FakeNode(answering_external_ports={40004, 40001, 40003}, has_outside_prober=False)

    # Act
    verification = await verify_port_probe_against(fake_node, build_port_probe_reading(), monkeypatch)

    # Assert
    assert verification == PortProbeVerification(
        answered_ports=(PortPair(9001, 40001), PortPair(9003, 40003), PortPair(9004, 40004)),
        is_probe_expired=False,
        outside_reading=OutsideReading.NOT_READ,
    )
    assert fake_node.fetched_addresses == {PUBLIC_ADDRESS}
    assert fake_node.session_connector_limits == [PORT_FETCH_CONCURRENCY]


@pytest.mark.asyncio
async def test_a_port_that_did_not_answer_is_fetched_again_and_an_answered_one_is_not(
    monkeypatch: pytest.MonkeyPatch,
):
    # Arrange
    fake_node = FakeNode(
        answering_external_ports={40001, 40002, 40003},
        answering_from_attempt_by_external_port={40002: 2},
        has_outside_prober=False,
    )

    # Act
    verification = await verify_port_probe_against(fake_node, build_port_probe_reading(), monkeypatch)

    # Assert
    assert verification.answered_ports == (PortPair(9001, 40001), PortPair(9002, 40002), PortPair(9003, 40003))
    assert fake_node.fetch_count_by_external_port == {40001: 1, 40002: 2, 40003: 1, 40004: PORT_FETCH_ATTEMPTS}


@pytest.mark.asyncio
async def test_at_most_three_answered_ports_are_handed_to_the_outside_prober(monkeypatch: pytest.MonkeyPatch):
    # Arrange
    fake_node = FakeNode(
        answering_external_ports={40001, 40002, 40003, 40004}, ports_reached_from_outside=list(PUBLISHED_PORTS)
    )

    # Act
    verification = await verify_port_probe_against(fake_node, build_port_probe_reading(), monkeypatch)

    # Assert
    assert verification.outside_reading is OutsideReading.REACHED
    assert len(fake_node.ports_handed_to_outside_prober) == 3
    assert set(fake_node.ports_handed_to_outside_prober) <= set(PUBLISHED_PORTS)


@pytest.mark.asyncio
async def test_a_port_that_did_not_answer_is_not_handed_to_the_outside_prober(monkeypatch: pytest.MonkeyPatch):
    # Arrange
    fake_node = FakeNode(answering_external_ports={40002}, ports_reached_from_outside=[])

    # Act
    verification = await verify_port_probe_against(fake_node, build_port_probe_reading(), monkeypatch)

    # Assert
    assert fake_node.ports_handed_to_outside_prober == [PortPair(9002, 40002)]
    assert verification.outside_reading is OutsideReading.REACHED_NONE


@pytest.mark.asyncio
async def test_an_outside_prober_that_gave_no_reading_is_not_read(monkeypatch: pytest.MonkeyPatch):
    # Arrange
    fake_node = FakeNode(answering_external_ports={40001}, ports_reached_from_outside=None)

    # Act
    verification = await verify_port_probe_against(fake_node, build_port_probe_reading(), monkeypatch)

    # Assert
    assert verification.outside_reading is OutsideReading.NOT_READ
    assert verification.answered_ports == (PortPair(9001, 40001),)


@pytest.mark.asyncio
async def test_no_answered_port_means_the_outside_prober_is_not_asked(monkeypatch: pytest.MonkeyPatch):
    # Arrange
    fake_node = FakeNode(answering_external_ports=set(), ports_reached_from_outside=[])

    # Act
    verification = await verify_port_probe_against(fake_node, build_port_probe_reading(), monkeypatch)

    # Assert
    assert fake_node.ports_handed_to_outside_prober is None
    assert verification == PortProbeVerification(
        answered_ports=(), is_probe_expired=False, outside_reading=OutsideReading.NOT_READ
    )


@pytest.mark.asyncio
async def test_a_probe_that_published_no_port_is_not_fetched_and_is_not_expired(monkeypatch: pytest.MonkeyPatch):
    # Arrange
    fake_node = FakeNode(answering_external_ports={40001})
    port_probe_reading = build_port_probe_reading((), seconds_until_stop=0)

    # Act
    verification = await verify_port_probe_against(fake_node, port_probe_reading, monkeypatch)

    # Assert
    assert fake_node.fetch_count_by_external_port == {}
    assert verification == PortProbeVerification(
        answered_ports=(), is_probe_expired=False, outside_reading=OutsideReading.NOT_READ
    )


@pytest.mark.asyncio
async def test_a_probe_about_to_stop_when_its_answer_arrives_is_expired_and_keeps_no_port(
    monkeypatch: pytest.MonkeyPatch,
):
    # Arrange
    fake_node = FakeNode(answering_external_ports={40001, 40002, 40003, 40004})
    port_probe_reading = build_port_probe_reading(seconds_until_stop=2)

    # Act
    verification = await verify_port_probe_against(fake_node, port_probe_reading, monkeypatch)

    # Assert
    assert verification == PortProbeVerification(
        answered_ports=(), is_probe_expired=True, outside_reading=OutsideReading.NOT_READ
    )


@pytest.mark.asyncio
async def test_fetches_still_running_when_the_probe_is_due_to_stop_make_it_expired(monkeypatch: pytest.MonkeyPatch):
    # Arrange
    fake_node = FakeNode(answering_external_ports={40001, 40002, 40003, 40004}, seconds_per_fetch=5.0)
    port_probe_reading = build_port_probe_reading(seconds_until_stop=3)
    monkeypatch.setattr(port_probe, "PROBE_STOP_MARGIN_SECONDS", 2.95)

    # Act
    verification = await verify_port_probe_against(fake_node, port_probe_reading, monkeypatch)

    # Assert
    assert verification.is_probe_expired is True
    assert verification.answered_ports == ()
