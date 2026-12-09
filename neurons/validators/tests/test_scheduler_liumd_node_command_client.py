"""`LiumdNodeCommandClient` against a scripted liumd process on a fake SSH connection."""

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import AsyncMock, Mock

import bittensor
import pytest
from scheduler import liumd_node_command_client as liumd_node_command_client_module
from scheduler.commands.disk_usage import DiskUsageReading, ReadDiskUsage
from scheduler.commands.registry_pull import PullRegistryImage, RegistryPullReading
from scheduler.core import Node, NodeCommand
from scheduler.liumd_node_command_client import (
    ANSWER_SCHEMA,
    REQUEST_SCHEMA,
    LiumdNodeCommandClient,
    NodeTiming,
    build_commands_request,
    parse_node_timing,
)
from test_liumd_exec_client import FakeConnection, FakeProcess

from services import miner_service as miner_service_module
from services.liumd_exec_client import liumd_command
from services.local_verify_client import canonical_intent_message
from services.miner_service import CYCLE_LANE, MinerService, NodeSshConnection, NodeSshRefused

NODE = Node(executor_id="exec-1", miner_hotkey="5Miner", is_rented=False, rented_pods=())
DISK_USAGE = ReadDiskUsage()
REGISTRY_PULL = PullRegistryImage(image="lium/probe:1", pull_timeout_seconds=60)
DISK_USAGE_READING = {"total_kb": 1000, "free_kb": 400, "used_percent": 60.0, "kb_by_volume_name": {"v1": 10}}
REGISTRY_PULL_READING = {
    "pull_exit_code": 0,
    "pull_seconds": 1.5,
    "pull_output_tail": "",
    "was_image_cached_before": False,
    "is_image_still_present_after_removal": False,
    "registry_mirrors": [],
    "storage_driver": "overlay2",
}


@dataclass(frozen=True)
class FloatInputCommand(NodeCommand):
    name: ClassVar[str] = "float_input/1"
    reading_type: ClassVar[type] = dict
    seconds: float


@pytest.fixture
def keypair():
    return bittensor.Keypair.create_from_uri("//LiumdCommandsTest")


def make_answer(entries: list[dict]) -> bytes:
    return json.dumps(
        {
            "schema": ANSWER_SCHEMA,
            "build_sha": "abc123",
            "readings": entries,
            "timing_ms": {"admission": 3, "commands": 15, "total": 19},
        }
    ).encode()


def make_client(keypair, connection: FakeConnection) -> LiumdNodeCommandClient:
    @asynccontextmanager
    async def open_node_ssh_connection(miner_hotkey, miner_address, miner_port, executor_id):
        yield NodeSshConnection(connection=connection, key_exchange_ms=40, ssh_connect_ms=30)

    subtensor_client = Mock(
        get_miner=AsyncMock(return_value=SimpleNamespace(axon_info=SimpleNamespace(ip="1.2.3.4", port=8091)))
    )
    return LiumdNodeCommandClient(
        miner_service=SimpleNamespace(open_node_ssh_connection=open_node_ssh_connection),
        subtensor_client=subtensor_client,
        keypair=keypair,
    )


@pytest.mark.asyncio
async def test_request_is_one_signed_commands_document_on_the_commands_subcommand(keypair):
    # Arrange
    process = FakeProcess(make_answer([{"name": DISK_USAGE.name, "reading": DISK_USAGE_READING, "error": None}]), 0)
    connection = FakeConnection(process)

    # Act
    await make_client(keypair, connection).do_many(NODE, [DISK_USAGE, REGISTRY_PULL])

    # Assert
    command, _ = connection.calls[0]
    sent = json.loads(process.stdin.data)
    assert command == liumd_command("commands") and command.endswith('exec "$b" commands')
    assert sent["schema"] == REQUEST_SCHEMA
    assert sent["executor_uuid"] == "exec-1" and sent["miner_hotkey"] == "5Miner"
    assert sent["expires_at"] - sent["issued_at"] == 120
    assert sent["one_at_a_time"] is False
    assert sent["commands"] == [
        {"name": "read_disk_usage/1", "input": {}},
        {"name": "pull_registry_image/1", "input": {"image": "lium/probe:1", "pull_timeout_seconds": 60}},
    ]
    assert keypair.verify(canonical_intent_message(sent), sent["signature"])


@pytest.mark.asyncio
async def test_readings_are_parsed_into_the_reading_types(keypair):
    # Arrange
    answer = make_answer(
        [
            {"name": DISK_USAGE.name, "reading": DISK_USAGE_READING, "error": None, "elapsed_ms": 12},
            {"name": REGISTRY_PULL.name, "reading": REGISTRY_PULL_READING, "error": None, "elapsed_ms": 900},
        ]
    )
    client = make_client(keypair, FakeConnection(FakeProcess(answer, 0)))

    # Act
    readings_by_command = await client.do_many(NODE, [DISK_USAGE, REGISTRY_PULL])

    # Assert
    assert readings_by_command == {
        DISK_USAGE: DiskUsageReading(**DISK_USAGE_READING),
        REGISTRY_PULL: RegistryPullReading(**REGISTRY_PULL_READING),
    }


@pytest.mark.asyncio
async def test_an_error_entry_is_left_out_and_the_other_command_still_returned(keypair):
    # Arrange
    answer = make_answer(
        [
            {"name": DISK_USAGE.name, "reading": None, "error": "df failed", "elapsed_ms": 2},
            {"name": REGISTRY_PULL.name, "reading": REGISTRY_PULL_READING, "error": None, "elapsed_ms": 900},
        ]
    )
    client = make_client(keypair, FakeConnection(FakeProcess(answer, 0)))

    # Act
    readings_by_command = await client.do_many(NODE, [DISK_USAGE, REGISTRY_PULL])

    # Assert
    assert readings_by_command == {REGISTRY_PULL: RegistryPullReading(**REGISTRY_PULL_READING)}


@pytest.mark.asyncio
async def test_a_reading_that_does_not_fit_its_type_is_left_out(keypair):
    # Arrange
    answer = make_answer([{"name": DISK_USAGE.name, "reading": {"total_kb": 1}, "error": None, "elapsed_ms": 2}])
    client = make_client(keypair, FakeConnection(FakeProcess(answer, 0)))

    # Act
    readings_by_command = await client.do_many(NODE, [DISK_USAGE])

    # Assert
    assert readings_by_command == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stdout", "exit_status"),
    [
        (json.dumps({"error": "bad_signature", "detail": "no"}).encode(), 4),
        (b"", 1),
        (b"", 127),
        (b"not json", 0),
        (json.dumps({"schema": "lium.local_verify/1"}).encode(), 0),
        (make_answer([]), 0),
    ],
    ids=["refusal", "non_zero_exit", "no_liumd", "garbage", "wrong_schema", "wrong_length"],
)
async def test_an_unusable_answer_gives_no_readings_without_raising(keypair, stdout, exit_status):
    # Arrange
    client = make_client(keypair, FakeConnection(FakeProcess(stdout, exit_status)))

    # Act
    readings_by_command = await client.do_many(NODE, [DISK_USAGE])

    # Assert
    assert readings_by_command == {}


@pytest.mark.asyncio
async def test_a_channel_that_does_not_open_gives_no_readings_without_raising(keypair):
    # Arrange
    client = make_client(keypair, FakeConnection(raises=OSError("connection reset")))

    # Act
    readings_by_command = await client.do_many(NODE, [DISK_USAGE])

    # Assert
    assert readings_by_command == {}


@pytest.mark.asyncio
async def test_one_timing_line_carries_every_stage(keypair, caplog):
    # Arrange
    answer = make_answer([{"name": DISK_USAGE.name, "reading": DISK_USAGE_READING, "error": None, "elapsed_ms": 12}])
    client = make_client(keypair, FakeConnection(FakeProcess(answer, 0)))
    caplog.set_level("INFO", logger="scheduler.liumd_node_command_client")

    # Act
    await client.do_many(NODE, [DISK_USAGE])

    # Assert
    [timing_line] = [record.getMessage() for record in caplog.records if "liumd_commands_timing" in record.getMessage()]
    for expected_pair in (
        "node=exec-1",
        "commands=read_disk_usage/1",
        "key_exchange_ms=40",
        "ssh_connect_ms=30",
        "node_admission_ms=3",
        "node_commands_ms=15",
        "node_total_ms=19",
        "command_elapsed_ms=read_disk_usage/1:12",
    ):
        assert expected_pair in timing_line


def test_a_float_input_is_refused_when_the_request_is_built():
    # Arrange
    command = FloatInputCommand(seconds=1.5)

    # Act / Assert
    with pytest.raises(TypeError, match="float"):
        build_commands_request(executor_id="exec-1", miner_hotkey="5Miner", commands=[command], one_at_a_time=False, now=0)


@pytest.mark.asyncio
async def test_a_node_a_lane_is_driving_gets_no_readings_and_no_key(keypair):
    # Arrange
    miner_service = MinerService(Mock(), Mock(), Mock(), Mock())
    miner_service.in_flight["exec-1"] = CYCLE_LANE
    subtensor_client = Mock(
        get_miner=AsyncMock(return_value=SimpleNamespace(axon_info=SimpleNamespace(ip="1.2.3.4", port=8091)))
    )
    client = LiumdNodeCommandClient(miner_service=miner_service, subtensor_client=subtensor_client, keypair=keypair)

    # Act
    readings_by_command = await client.do_many(NODE, [DISK_USAGE])

    # Assert
    assert readings_by_command == {}
    miner_service.ssh_service.generate_ssh_key.assert_not_called()
    assert miner_service.in_flight == {"exec-1": CYCLE_LANE}


@pytest.mark.asyncio
async def test_a_key_the_miner_did_not_install_on_the_node_is_removed_and_the_node_released(keypair, monkeypatch):
    # Arrange
    ssh_service = Mock(generate_ssh_key=Mock(return_value=(b"encrypted", b"ssh-ed25519 AAAA")))
    miner_service = MinerService(ssh_service, Mock(), Mock(), Mock())
    miner_service._make_rest_request = AsyncMock(return_value=(500, None))
    miner_service._remove_ssh_key_via_rest = AsyncMock(return_value=True)
    monkeypatch.setattr(miner_service_module, "first_owner_hotkeys_read", AsyncMock())
    monkeypatch.setattr(
        type(miner_service_module.settings),
        "get_bittensor_wallet",
        lambda self: Mock(get_hotkey=Mock(return_value=keypair)),
    )

    # Act
    with pytest.raises(NodeSshRefused):
        async with miner_service.open_node_ssh_connection("5Miner", "1.2.3.4", 8091, "exec-1"):
            pass

    # Assert
    miner_service._remove_ssh_key_via_rest.assert_awaited_once()
    assert miner_service._remove_ssh_key_via_rest.await_args.kwargs["executor_id"] == "exec-1"
    assert miner_service.in_flight == {}


@pytest.mark.asyncio
async def test_two_calls_for_one_node_never_hold_its_connection_at_the_same_time(keypair):
    # Arrange
    open_connection_count = 0
    most_open_connections = 0

    @asynccontextmanager
    async def open_node_ssh_connection(miner_hotkey, miner_address, miner_port, executor_id):
        nonlocal open_connection_count, most_open_connections
        open_connection_count += 1
        most_open_connections = max(most_open_connections, open_connection_count)
        await asyncio.sleep(0.01)
        process = FakeProcess(make_answer([{"name": DISK_USAGE.name, "reading": DISK_USAGE_READING, "error": None}]), 0)
        try:
            yield NodeSshConnection(connection=FakeConnection(process), key_exchange_ms=1, ssh_connect_ms=1)
        finally:
            open_connection_count -= 1

    client = LiumdNodeCommandClient(
        miner_service=SimpleNamespace(open_node_ssh_connection=open_node_ssh_connection),
        subtensor_client=Mock(
            get_miner=AsyncMock(return_value=SimpleNamespace(axon_info=SimpleNamespace(ip="1.2.3.4", port=8091)))
        ),
        keypair=keypair,
    )

    # Act
    readings = await asyncio.gather(client.do_many(NODE, [DISK_USAGE]), client.do_many(NODE, [DISK_USAGE]))

    # Assert
    assert most_open_connections == 1
    assert all(DISK_USAGE in readings_by_command for readings_by_command in readings)


def build_miner_service_with_wallet(keypair, monkeypatch, ssh_service: Mock) -> MinerService:
    miner_service = MinerService(ssh_service, Mock(), Mock(), Mock())
    monkeypatch.setattr(miner_service_module, "first_owner_hotkeys_read", AsyncMock())
    monkeypatch.setattr(
        type(miner_service_module.settings),
        "get_bittensor_wallet",
        lambda self: Mock(get_hotkey=Mock(return_value=keypair)),
    )
    return miner_service


@pytest.mark.asyncio
async def test_a_key_generation_that_fails_after_the_claim_releases_the_node(keypair, monkeypatch):
    # Arrange
    ssh_service = Mock(generate_ssh_key=Mock(side_effect=RuntimeError("no key")))
    miner_service = build_miner_service_with_wallet(keypair, monkeypatch, ssh_service)

    # Act
    with pytest.raises(RuntimeError):
        async with miner_service.open_node_ssh_connection("5Miner", "1.2.3.4", 8091, "exec-1"):
            pass

    # Assert
    assert miner_service.in_flight == {}


@pytest.mark.asyncio
async def test_a_call_cancelled_during_key_removal_still_removes_the_key_and_releases_the_node(keypair, monkeypatch):
    # Arrange
    ssh_service = Mock(generate_ssh_key=Mock(return_value=(b"encrypted", b"ssh-ed25519 AAAA")))
    miner_service = build_miner_service_with_wallet(keypair, monkeypatch, ssh_service)
    miner_service._make_rest_request = AsyncMock(return_value=(500, None))
    removal_started = asyncio.Event()
    finish_removal = asyncio.Event()
    removed_keys: list[bytes] = []

    async def remove_ssh_key_via_rest(**kwargs) -> bool:
        removal_started.set()
        await finish_removal.wait()
        removed_keys.append(kwargs["public_key"])
        return True

    miner_service._remove_ssh_key_via_rest = remove_ssh_key_via_rest

    async def open_and_close() -> None:
        async with miner_service.open_node_ssh_connection("5Miner", "1.2.3.4", 8091, "exec-1"):
            pass

    call = asyncio.create_task(open_and_close())
    await removal_started.wait()

    # Act
    call.cancel()
    await asyncio.sleep(0)
    finish_removal.set()
    with pytest.raises(asyncio.CancelledError):
        await call

    # Assert
    assert removed_keys == [b"ssh-ed25519 AAAA"]
    assert miner_service.in_flight == {}


@pytest.mark.asyncio
async def test_the_request_is_built_only_after_the_connection_is_open(keypair, monkeypatch):
    # Arrange
    events: list[str] = []
    process = FakeProcess(make_answer([{"name": DISK_USAGE.name, "reading": DISK_USAGE_READING, "error": None}]), 0)

    @asynccontextmanager
    async def open_node_ssh_connection(miner_hotkey, miner_address, miner_port, executor_id):
        events.append("connection open")
        yield NodeSshConnection(connection=FakeConnection(process), key_exchange_ms=1, ssh_connect_ms=1)

    def record_build_commands_request(**kwargs):
        events.append("request built")
        return build_commands_request(**kwargs)

    monkeypatch.setattr(liumd_node_command_client_module, "build_commands_request", record_build_commands_request)
    client = LiumdNodeCommandClient(
        miner_service=SimpleNamespace(open_node_ssh_connection=open_node_ssh_connection),
        subtensor_client=Mock(
            get_miner=AsyncMock(return_value=SimpleNamespace(axon_info=SimpleNamespace(ip="1.2.3.4", port=8091)))
        ),
        keypair=keypair,
    )

    # Act
    await client.do_many(NODE, [DISK_USAGE])

    # Assert
    assert events == ["connection open", "request built"]


def test_the_node_timing_is_parsed_into_its_stages():
    # Arrange / Act
    node_timing = parse_node_timing({"admission": 3, "commands": 15, "total": 19})

    # Assert
    assert node_timing == NodeTiming(admission_ms=3, commands_ms=15, total_ms=19)


@pytest.mark.parametrize("timing_ms", [None, "fast", {"admission": "3", "total": 19}])
def test_a_stage_the_node_did_not_report_as_an_integer_is_none(timing_ms):
    # Arrange / Act
    node_timing = parse_node_timing(timing_ms)

    # Assert
    assert node_timing.admission_ms is None and node_timing.commands_ms is None
