"""DAH-8032: the scheduler's storage (src/scheduler/refreshed_storage.py) driven by fake sources, runner and publisher."""

import asyncio
import dataclasses
from dataclasses import dataclass
from typing import Any
from unittest.mock import AsyncMock

import pytest
from scheduler.commands.base import Command
from scheduler.commands.node_telemetry import NodeTelemetryReading, ReadNodeTelemetry
from scheduler.refreshed_storage import TELEMETRY_MAX_AGE_SECONDS, RefreshedStorage
from scheduler.storage import StoredTelemetry
from scheduler.targets import Node
from scheduler_factories import CHECKED_AT, TELEMETRY_READING

from protocol.vc_protocol.compute_requests import RentedExecutorsResponse

BACKEND_DATA = RentedExecutorsResponse(executors={}, banned_hotkeys=["miner-hotkey"], banned_guids=["gpu-banned"])
IDLE_NODE = Node(
    executor_id="executor-idle",
    miner_hotkey="miner-hotkey",
    public_address="203.0.113.7",
    is_rented=False,
    rented_pods=(),
)
OTHER_IDLE_NODE = Node(
    executor_id="executor-other",
    miner_hotkey="miner-hotkey",
    public_address="203.0.113.8",
    is_rented=False,
    rented_pods=(),
)


class FakeClock:
    def __init__(self) -> None:
        self.now = CHECKED_AT

    def get_now(self) -> float:
        return self.now


@pytest.fixture(autouse=True)
def clock(monkeypatch) -> FakeClock:
    fake_clock = FakeClock()
    monkeypatch.setattr("scheduler.refreshed_storage.time.time", fake_clock.get_now)
    return fake_clock


class FakeNodeSource:
    def __init__(self, nodes: list[Node]) -> None:
        self.nodes = nodes

    async def get_nodes(self) -> list[Node]:
        return self.nodes


class FakeBackendDataSource:
    async def get_backend_data(self) -> RentedExecutorsResponse:
        return BACKEND_DATA


class FakeTelemetryRunner:
    def __init__(self) -> None:
        self.read_executor_ids: list[str] = []
        self.silent_executor_ids: tuple[str, ...] = ()
        # a held node does not answer until the test releases it
        self.held_executor_ids: tuple[str, ...] = ()
        self.release_held_reads = asyncio.Event()
        self.held_read_started = asyncio.Event()

    async def do_many(self, node: Node, commands: list[Command], *, one_at_a_time: bool) -> dict[Command, Any]:
        self.read_executor_ids.append(node.executor_id)
        if node.executor_id in self.held_executor_ids:
            self.held_read_started.set()
            await self.release_held_reads.wait()
        if node.executor_id in self.silent_executor_ids:
            return {}
        return {ReadNodeTelemetry(): TELEMETRY_READING}


@dataclass(frozen=True)
class PublishedTelemetry:
    node: Node
    telemetry: NodeTelemetryReading
    read_at: float


class FakeTelemetryPublisher:
    def __init__(self) -> None:
        self.published_telemetries: list[PublishedTelemetry] = []
        self.is_raising = False

    async def publish_telemetry(self, node: Node, telemetry: NodeTelemetryReading, read_at: float) -> None:
        if self.is_raising:
            raise RuntimeError("publish failed")
        self.published_telemetries.append(PublishedTelemetry(node, telemetry, read_at))


@dataclass
class StorageWithFakes:
    storage: RefreshedStorage
    node_source: FakeNodeSource
    command_runner: FakeTelemetryRunner
    decision_publisher: FakeTelemetryPublisher


async def build_storage(nodes: list[Node]) -> StorageWithFakes:
    # the storage reads only the nodes its last node list named, as the core asks for them
    node_source = FakeNodeSource(nodes)
    command_runner = FakeTelemetryRunner()
    decision_publisher = FakeTelemetryPublisher()
    storage = RefreshedStorage(
        node_source=node_source,
        redis_service=AsyncMock(),
        backend_data_source=FakeBackendDataSource(),
        command_runner=command_runner,
        decision_publisher=decision_publisher,
    )
    await storage.get_nodes()
    return StorageWithFakes(storage, node_source, command_runner, decision_publisher)


@pytest.mark.asyncio
async def test_get_nodes_returns_the_node_source_list():
    fakes = await build_storage([IDLE_NODE, OTHER_IDLE_NODE])

    nodes = await fakes.storage.get_nodes()

    assert nodes == [IDLE_NODE, OTHER_IDLE_NODE]


@pytest.mark.asyncio
async def test_get_node_reads_the_node_list_again_and_returns_the_listed_node_with_its_current_rental_state():
    fakes = await build_storage([IDLE_NODE])
    rented_now = dataclasses.replace(IDLE_NODE, is_rented=True)
    fakes.node_source.nodes = [rented_now]

    node = await fakes.storage.get_node(IDLE_NODE.executor_id)

    assert node == rented_now


@pytest.mark.asyncio
async def test_get_node_gives_none_for_a_node_no_longer_listed():
    fakes = await build_storage([IDLE_NODE])
    fakes.node_source.nodes = []

    node = await fakes.storage.get_node(IDLE_NODE.executor_id)

    assert node is None


@pytest.mark.asyncio
async def test_get_node_backend_data_looks_the_listed_node_up_in_the_backend_data_source_value():
    fakes = await build_storage([IDLE_NODE])

    node_backend_data = await fakes.storage.get_node_backend_data(IDLE_NODE.executor_id)

    assert node_backend_data.is_provider_banned_by_keys_or_executor_id is True
    assert node_backend_data.banned_gpu_uuids == ["gpu-banned"]


@pytest.mark.asyncio
async def test_get_node_backend_data_of_a_node_not_listed_knows_no_keys_and_keeps_the_fleet_lists():
    fakes = await build_storage([IDLE_NODE])

    node_backend_data = await fakes.storage.get_node_backend_data("executor-gone")

    assert node_backend_data.is_provider_banned_by_keys_or_executor_id is None
    assert node_backend_data.banned_gpu_uuids == ["gpu-banned"]


@pytest.mark.asyncio
async def test_a_node_without_a_stored_reading_is_read_now():
    fakes = await build_storage([IDLE_NODE])

    stored_telemetry = await fakes.storage.get_telemetry(IDLE_NODE.executor_id)

    assert stored_telemetry == StoredTelemetry(reading=TELEMETRY_READING, read_at=CHECKED_AT)
    assert fakes.command_runner.read_executor_ids == [IDLE_NODE.executor_id]


@pytest.mark.asyncio
async def test_an_executor_the_last_node_list_does_not_name_gives_none_without_a_read():
    fakes = await build_storage([IDLE_NODE])

    stored_telemetry = await fakes.storage.get_telemetry(OTHER_IDLE_NODE.executor_id)

    assert stored_telemetry is None
    assert fakes.command_runner.read_executor_ids == []


@pytest.mark.asyncio
async def test_a_young_reading_is_returned_without_a_second_read(clock: FakeClock):
    fakes = await build_storage([IDLE_NODE])
    first_telemetry = await fakes.storage.get_telemetry(IDLE_NODE.executor_id)
    clock.now += TELEMETRY_MAX_AGE_SECONDS - 1

    second_telemetry = await fakes.storage.get_telemetry(IDLE_NODE.executor_id)

    assert second_telemetry is first_telemetry
    assert fakes.command_runner.read_executor_ids == [IDLE_NODE.executor_id]


@pytest.mark.asyncio
async def test_an_old_reading_is_read_again(clock: FakeClock):
    fakes = await build_storage([IDLE_NODE])
    await fakes.storage.get_telemetry(IDLE_NODE.executor_id)
    clock.now += TELEMETRY_MAX_AGE_SECONDS

    stored_telemetry = await fakes.storage.get_telemetry(IDLE_NODE.executor_id)

    assert stored_telemetry == StoredTelemetry(reading=TELEMETRY_READING, read_at=clock.now)
    assert fakes.command_runner.read_executor_ids == [IDLE_NODE.executor_id, IDLE_NODE.executor_id]


@pytest.mark.asyncio
async def test_a_silent_node_gives_none():
    fakes = await build_storage([IDLE_NODE])
    fakes.command_runner.silent_executor_ids = (IDLE_NODE.executor_id,)

    stored_telemetry = await fakes.storage.get_telemetry(IDLE_NODE.executor_id)

    assert stored_telemetry is None


@pytest.mark.asyncio
async def test_a_node_that_does_not_answer_in_time_gives_none(monkeypatch):
    monkeypatch.setattr("scheduler.refreshed_storage.TELEMETRY_TIMEOUT_SECONDS", 0.01)
    fakes = await build_storage([IDLE_NODE])
    fakes.command_runner.held_executor_ids = (IDLE_NODE.executor_id,)

    stored_telemetry = await fakes.storage.get_telemetry(IDLE_NODE.executor_id)

    assert stored_telemetry is None


@pytest.mark.asyncio
async def test_a_node_silent_after_a_reading_loses_its_stored_reading(clock: FakeClock):
    fakes = await build_storage([IDLE_NODE])
    await fakes.storage.get_telemetry(IDLE_NODE.executor_id)
    clock.now += TELEMETRY_MAX_AGE_SECONDS
    fakes.command_runner.silent_executor_ids = (IDLE_NODE.executor_id,)

    stored_telemetry = await fakes.storage.get_telemetry(IDLE_NODE.executor_id)

    assert stored_telemetry is None
    assert fakes.storage.stored_telemetry_by_executor_id == {}


@pytest.mark.asyncio
async def test_two_concurrent_calls_for_one_node_make_one_read():
    fakes = await build_storage([IDLE_NODE])
    fakes.command_runner.held_executor_ids = (IDLE_NODE.executor_id,)
    first_call = asyncio.create_task(fakes.storage.get_telemetry(IDLE_NODE.executor_id))
    await fakes.command_runner.held_read_started.wait()
    second_call = asyncio.create_task(fakes.storage.get_telemetry(IDLE_NODE.executor_id))

    fakes.command_runner.release_held_reads.set()
    first_telemetry, second_telemetry = await asyncio.gather(first_call, second_call)

    assert fakes.command_runner.read_executor_ids == [IDLE_NODE.executor_id]
    assert first_telemetry is second_telemetry
    assert fakes.storage.telemetry_read_task_by_executor_id == {}


@pytest.mark.asyncio
async def test_the_wait_for_a_read_slot_does_not_count_against_the_timeout(monkeypatch):
    monkeypatch.setattr("scheduler.refreshed_storage.NODES_READ_AT_ONCE", 1)
    fakes = await build_storage([IDLE_NODE, OTHER_IDLE_NODE])
    fakes.command_runner.held_executor_ids = (IDLE_NODE.executor_id,)
    held_call = asyncio.create_task(fakes.storage.get_telemetry(IDLE_NODE.executor_id))
    await fakes.command_runner.held_read_started.wait()
    # shorter than the wait below; the held read keeps the timeout it started with
    monkeypatch.setattr("scheduler.refreshed_storage.TELEMETRY_TIMEOUT_SECONDS", 0.05)
    waiting_call = asyncio.create_task(fakes.storage.get_telemetry(OTHER_IDLE_NODE.executor_id))
    await asyncio.sleep(0.1)

    fakes.command_runner.release_held_reads.set()
    held_telemetry, waiting_telemetry = await asyncio.gather(held_call, waiting_call)

    assert held_telemetry is not None
    assert waiting_telemetry is not None


@pytest.mark.asyncio
async def test_a_reading_is_published_once(clock: FakeClock):
    fakes = await build_storage([IDLE_NODE])
    await fakes.storage.get_telemetry(IDLE_NODE.executor_id)
    clock.now += 1

    await fakes.storage.get_telemetry(IDLE_NODE.executor_id)

    assert fakes.decision_publisher.published_telemetries == [
        PublishedTelemetry(IDLE_NODE, TELEMETRY_READING, CHECKED_AT)
    ]


@pytest.mark.asyncio
async def test_a_silent_node_publishes_nothing():
    fakes = await build_storage([IDLE_NODE])
    fakes.command_runner.silent_executor_ids = (IDLE_NODE.executor_id,)

    await fakes.storage.get_telemetry(IDLE_NODE.executor_id)

    assert fakes.decision_publisher.published_telemetries == []


@pytest.mark.asyncio
async def test_a_failed_publish_does_not_fail_the_read():
    fakes = await build_storage([IDLE_NODE])
    fakes.decision_publisher.is_raising = True

    stored_telemetry = await fakes.storage.get_telemetry(IDLE_NODE.executor_id)

    assert stored_telemetry == StoredTelemetry(reading=TELEMETRY_READING, read_at=CHECKED_AT)


@pytest.mark.asyncio
async def test_the_stored_reading_of_a_node_no_longer_listed_is_dropped():
    fakes = await build_storage([IDLE_NODE, OTHER_IDLE_NODE])
    await fakes.storage.get_telemetry(IDLE_NODE.executor_id)
    await fakes.storage.get_telemetry(OTHER_IDLE_NODE.executor_id)
    fakes.node_source.nodes = [OTHER_IDLE_NODE]

    await fakes.storage.get_nodes()

    assert list(fakes.storage.stored_telemetry_by_executor_id) == [OTHER_IDLE_NODE.executor_id]


@pytest.mark.asyncio
@pytest.mark.parametrize("changes", [{"miner_hotkey": "new-miner"}, {"public_address": "203.0.113.9"},
                                     {"is_rented": True, "rental_pod_ids": frozenset({"rental"})}])
async def test_registration_or_rental_change_requires_a_fresh_read(changes):
    fakes = await build_storage([IDLE_NODE])
    first = await fakes.storage.get_telemetry(IDLE_NODE.executor_id)
    fakes.node_source.nodes = [dataclasses.replace(IDLE_NODE, **changes)]
    await fakes.storage.get_nodes()

    second = await fakes.storage.get_telemetry(IDLE_NODE.executor_id)

    assert second is not None and second is not first
    assert len(fakes.command_runner.read_executor_ids) == 2


@pytest.mark.asyncio
async def test_a_read_from_before_a_registration_change_cannot_replace_the_new_read():
    fakes = await build_storage([IDLE_NODE])
    fakes.command_runner.held_executor_ids = (IDLE_NODE.executor_id,)
    first_read = asyncio.create_task(fakes.storage.get_telemetry(IDLE_NODE.executor_id))
    await fakes.command_runner.held_read_started.wait()
    fakes.node_source.nodes = [dataclasses.replace(IDLE_NODE, miner_hotkey="new-miner")]
    await fakes.storage.get_nodes()
    fakes.command_runner.held_executor_ids = ()

    second_read = asyncio.create_task(fakes.storage.get_telemetry(IDLE_NODE.executor_id))
    await asyncio.sleep(0)
    fakes.command_runner.release_held_reads.set()
    previous, current = await asyncio.gather(first_read, second_read)

    assert previous is None and current is not None
    assert await fakes.storage.get_telemetry(IDLE_NODE.executor_id) is current
    assert [call.node.miner_hotkey for call in fakes.decision_publisher.published_telemetries] == ["new-miner"]
