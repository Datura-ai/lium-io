"""`LiumdNodeCommandClient` against a scripted liumd process on a fake SSH connection."""

import asyncio
import json
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import AsyncMock, Mock

import asyncssh
import bittensor
import pytest
from datura.requests.miner_requests import AcceptSSHKeyRequest
from pydantic import BaseModel, model_validator
from scheduler import liumd_node_command_client as liumd_node_command_client_module
from scheduler.commands.base import NodeCommand
from scheduler.commands.disk_usage import DiskUsageReading, ReadDiskUsage
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.commands.registry_pull import PullRegistryImage, RegistryPullReading
from scheduler.commands.verifyx import RunVerifyX
from scheduler.liumd_node_command_client import (
    ANSWER_SCHEMA,
    KEPT_CONNECTION_MAX_AGE_SECONDS,
    KEPT_CONNECTION_MAX_IDLE_SECONDS,
    REQUEST_SCHEMA,
    LiumdNodeCommandClient,
    NodeTiming,
    build_commands_request,
    parse_node_timing,
)
from scheduler.targets import Node
from test_liumd_exec_client import FakeConnection, FakeProcess

from services import miner_service as miner_service_module
from services.validation_observations import scheduler_pass_id, wave_attempt_id
from services.liumd_exec_client import liumd_command
from services.local_verify_client import canonical_intent_message
from services.miner_service import (
    CYCLE_LANE,
    EXPRESS_LANE,
    SCHEDULER_LANE,
    MinerService,
    NodeSshConnection,
    NodeSshKeyNotRemoved,
    NodeSshRefused,
)

NODE = Node(executor_id="exec-1", miner_hotkey="5Miner", public_address="203.0.113.7", is_rented=False, rented_pods=())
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


class ReadingWithBrokenParser(BaseModel):
    name: str

    @model_validator(mode="before")
    @classmethod
    def read_name(cls, raw_document: dict) -> dict:
        # raises AttributeError, not a validation error, on a document without a name
        return {"name": raw_document.get("name").lower()}


@dataclass(frozen=True)
class ReadWithBrokenParser(NodeCommand):
    name: ClassVar[str] = "read_with_broken_parser/1"
    reading_type: ClassVar[type] = ReadingWithBrokenParser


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


class KeptFakeConnection(FakeConnection):
    """Answers every exec with a fresh scripted process, as a real connection opens a new channel per exec."""

    def __init__(self, stdout: bytes = b"", exit_status: int | None = 0, *, raises: Exception | None = None):
        super().__init__(raises=raises)
        self.stdout = stdout
        self.exit_status = exit_status
        self.is_closed_now = False

    async def create_process(self, command, **kwargs):
        self.process = FakeProcess(self.stdout, self.exit_status)
        return await super().create_process(command, **kwargs)

    def is_closed(self) -> bool:
        return self.is_closed_now

    def close(self) -> None:
        self.is_closed_now = True


DISK_USAGE_ANSWER = make_answer([{"name": DISK_USAGE.name, "reading": DISK_USAGE_READING, "error": None, "elapsed_ms": 12}])


def make_miner_service_opening(*connections: KeptFakeConnection) -> MinerService:
    # a real lane bookkeeping; each new connection the client asks for is the next one of `connections`
    miner_service = MinerService(Mock(), Mock(), Mock(), Mock())
    miner_service.open_node_ssh_connection_with_key_removed = AsyncMock(
        side_effect=[
            NodeSshConnection(connection=connection, key_exchange_ms=40, ssh_connect_ms=30) for connection in connections
        ]
    )
    return miner_service


def make_client_on(keypair, miner_service: MinerService) -> LiumdNodeCommandClient:
    subtensor_client = Mock(
        get_miner=AsyncMock(return_value=SimpleNamespace(axon_info=SimpleNamespace(ip="1.2.3.4", port=8091)))
    )
    return LiumdNodeCommandClient(miner_service=miner_service, subtensor_client=subtensor_client, keypair=keypair)


def make_client(keypair, connection: KeptFakeConnection) -> LiumdNodeCommandClient:
    return make_client_on(keypair, make_miner_service_opening(connection))


@pytest.mark.asyncio
async def test_request_is_one_signed_commands_document_on_the_commands_subcommand(keypair):
    # Arrange
    connection = KeptFakeConnection(DISK_USAGE_ANSWER)

    # Act
    await make_client(keypair, connection).do_many(NODE, [DISK_USAGE, REGISTRY_PULL], one_at_a_time=False)

    # Assert
    command, _ = connection.calls[0]
    sent = json.loads(connection.process.stdin.data)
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
    client = make_client(keypair, KeptFakeConnection(answer, 0))

    # Act
    readings_by_command = await client.do_many(NODE, [DISK_USAGE, REGISTRY_PULL], one_at_a_time=False)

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
    client = make_client(keypair, KeptFakeConnection(answer, 0))

    # Act
    readings_by_command = await client.do_many(NODE, [DISK_USAGE, REGISTRY_PULL], one_at_a_time=False)

    # Assert
    assert readings_by_command == {REGISTRY_PULL: RegistryPullReading(**REGISTRY_PULL_READING)}


@pytest.mark.asyncio
async def test_a_reading_that_does_not_fit_its_type_is_left_out(keypair):
    # Arrange
    answer = make_answer([{"name": DISK_USAGE.name, "reading": {"total_kb": 1}, "error": None, "elapsed_ms": 2}])
    client = make_client(keypair, KeptFakeConnection(answer, 0))

    # Act
    readings_by_command = await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)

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
    client = make_client(keypair, KeptFakeConnection(stdout, exit_status))

    # Act
    readings_by_command = await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)

    # Assert
    assert readings_by_command == {}


@pytest.mark.asyncio
async def test_a_channel_that_does_not_open_gives_no_readings_without_raising(keypair):
    # Arrange
    client = make_client(keypair, KeptFakeConnection(raises=OSError("connection reset")))

    # Act
    readings_by_command = await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)

    # Assert
    assert readings_by_command == {}


@pytest.mark.asyncio
async def test_one_timing_line_carries_every_stage(keypair, caplog):
    # Arrange
    answer = make_answer([{"name": DISK_USAGE.name, "reading": DISK_USAGE_READING, "error": None, "elapsed_ms": 12}])
    client = make_client(keypair, KeptFakeConnection(answer, 0))
    caplog.set_level("INFO", logger="scheduler.liumd_node_command_client")

    # Act
    await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)

    # Assert
    [timing_line] = [record.getMessage() for record in caplog.records if "liumd_commands_timing" in record.getMessage()]
    for expected_pair in (
        "node=exec-1",
        "commands=read_disk_usage/1",
        "key_exchange_ms=40",
        "ssh_connect_ms=30",
        "connection_reused=false",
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
async def test_a_node_a_lane_is_driving_gets_no_readings_and_opens_nothing(keypair, monkeypatch):
    # Arrange
    miner_service = make_miner_service_opening(KeptFakeConnection(DISK_USAGE_ANSWER))
    miner_service.in_flight["exec-1"] = CYCLE_LANE
    client = make_client_on(keypair, miner_service)

    saved = Mock()
    monkeypatch.setattr("scheduler.liumd_node_command_client.queue_observation", saved)
    token = scheduler_pass_id.set("test-pass")
    try:
        readings_by_command = await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)
    finally:
        scheduler_pass_id.reset(token)

    # Assert
    source, record = saved.call_args.args
    assert source == "scheduler_exchange"
    assert record["blocked_by_lane"] and not record["answered"]
    assert record["holding_lane"] == CYCLE_LANE
    assert record["commands"] == [DISK_USAGE.name]
    assert readings_by_command == {}
    miner_service.open_node_ssh_connection_with_key_removed.assert_not_awaited()
    assert miner_service.in_flight == {"exec-1": CYCLE_LANE}


@pytest.mark.asyncio
async def test_a_second_call_runs_on_the_same_connection_without_a_new_key(keypair):
    # Arrange
    connection = KeptFakeConnection(DISK_USAGE_ANSWER)
    miner_service = make_miner_service_opening(connection)
    client = make_client_on(keypair, miner_service)

    # Act
    first_readings = await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)
    second_readings = await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)

    # Assert
    assert DISK_USAGE in first_readings and DISK_USAGE in second_readings
    miner_service.open_node_ssh_connection_with_key_removed.assert_awaited_once()
    assert len(connection.calls) == 2


@pytest.mark.asyncio
async def test_registrations_that_move_to_another_endpoint_reconnect(keypair):
    original = KeptFakeConnection(DISK_USAGE_ANSWER)
    moved = KeptFakeConnection(DISK_USAGE_ANSWER)
    service = make_miner_service_opening(original, moved)
    client = make_client_on(keypair, service)

    await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)
    await client.do_many(replace(NODE, public_address="192.0.2.8"), [DISK_USAGE], one_at_a_time=False)

    assert original.is_closed_now and len(moved.calls) == 1
    assert service.open_node_ssh_connection_with_key_removed.await_count == 2


@pytest.mark.asyncio
async def test_a_reused_connection_logs_no_key_or_connect_time(keypair, caplog):
    # Arrange
    client = make_client(keypair, KeptFakeConnection(DISK_USAGE_ANSWER))
    caplog.set_level("INFO", logger="scheduler.liumd_node_command_client")
    await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)

    # Act
    await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)

    # Assert
    timing_lines = [record.getMessage() for record in caplog.records if "liumd_commands_timing" in record.getMessage()]
    timing_line = timing_lines[-1]
    assert "key_exchange_ms=0 ssh_connect_ms=0 connection_reused=true" in timing_line


@pytest.mark.asyncio
async def test_a_transport_failure_drops_the_connection_and_the_next_call_reconnects(keypair):
    # Arrange
    broken_connection = KeptFakeConnection(raises=OSError("connection reset"))
    new_connection = KeptFakeConnection(DISK_USAGE_ANSWER)
    miner_service = make_miner_service_opening(broken_connection, new_connection)
    client = make_client_on(keypair, miner_service)

    # Act
    failed_readings = await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)
    next_readings = await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)

    # Assert
    assert failed_readings == {}
    assert DISK_USAGE in next_readings
    assert broken_connection.is_closed_now
    assert miner_service.open_node_ssh_connection_with_key_removed.await_count == 2


@pytest.mark.asyncio
async def test_a_connection_closed_between_calls_is_replaced_by_a_new_one(keypair):
    # Arrange
    closed_connection = KeptFakeConnection(DISK_USAGE_ANSWER)
    new_connection = KeptFakeConnection(DISK_USAGE_ANSWER)
    miner_service = make_miner_service_opening(closed_connection, new_connection)
    client = make_client_on(keypair, miner_service)
    await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)
    closed_connection.close()

    # Act
    readings_by_command = await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)

    # Assert
    assert DISK_USAGE in readings_by_command
    assert len(closed_connection.calls) == 1 and len(new_connection.calls) == 1


@pytest.mark.asyncio
async def test_a_command_the_node_refused_keeps_the_connection(keypair):
    # Arrange
    connection = KeptFakeConnection(json.dumps({"error": "bad_signature"}).encode(), 4)
    miner_service = make_miner_service_opening(connection)
    client = make_client_on(keypair, miner_service)

    # Act
    await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)
    await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)

    # Assert
    assert not connection.is_closed_now
    miner_service.open_node_ssh_connection_with_key_removed.assert_awaited_once()


@pytest.mark.asyncio
async def test_the_node_is_held_by_the_scheduler_only_while_a_call_runs(keypair):
    # Arrange
    connection = KeptFakeConnection(DISK_USAGE_ANSWER)
    miner_service = make_miner_service_opening(connection)
    client = make_client_on(keypair, miner_service)
    lane_during_exec: list[str | None] = []
    create_process = connection.create_process

    async def record_lane_and_create_process(command, **kwargs):
        lane_during_exec.append(miner_service.in_flight.get("exec-1"))
        return await create_process(command, **kwargs)

    connection.create_process = record_lane_and_create_process

    # Act
    await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)

    # Assert
    assert lane_during_exec == [SCHEDULER_LANE]
    assert miner_service.in_flight == {}
    assert not connection.is_closed_now


@pytest.mark.asyncio
async def test_two_calls_for_one_node_open_one_connection(keypair):
    # Arrange
    miner_service = make_miner_service_opening(KeptFakeConnection(DISK_USAGE_ANSWER))
    client = make_client_on(keypair, miner_service)

    # Act
    readings = await asyncio.gather(client.do_many(NODE, [DISK_USAGE], one_at_a_time=False), client.do_many(NODE, [DISK_USAGE], one_at_a_time=False))

    # Assert
    miner_service.open_node_ssh_connection_with_key_removed.assert_awaited_once()
    assert all(DISK_USAGE in readings_by_command for readings_by_command in readings)


@pytest.mark.asyncio
async def test_the_request_is_built_only_after_the_connection_is_open(keypair, monkeypatch):
    # Arrange
    events: list[str] = []
    miner_service = MinerService(Mock(), Mock(), Mock(), Mock())

    async def open_node_ssh_connection_with_key_removed(miner_hotkey, miner_address, miner_port, executor_id):
        events.append("connection open")
        return NodeSshConnection(connection=KeptFakeConnection(DISK_USAGE_ANSWER), key_exchange_ms=1, ssh_connect_ms=1)

    def record_build_commands_request(**kwargs):
        events.append("request built")
        return build_commands_request(**kwargs)

    miner_service.open_node_ssh_connection_with_key_removed = open_node_ssh_connection_with_key_removed
    monkeypatch.setattr(liumd_node_command_client_module, "build_commands_request", record_build_commands_request)
    client = make_client_on(keypair, miner_service)

    # Act
    await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)

    # Assert
    assert events == ["connection open", "request built"]


def build_miner_service_with_wallet(keypair, monkeypatch, ssh_service: Mock) -> MinerService:
    miner_service = MinerService(ssh_service, Mock(), Mock(), Mock())
    monkeypatch.setattr(miner_service_module, "first_owner_hotkeys_read", AsyncMock())
    monkeypatch.setattr(
        type(miner_service_module.settings),
        "get_bittensor_wallet",
        lambda self: Mock(get_hotkey=Mock(return_value=keypair)),
    )
    return miner_service


def build_miner_service_accepting_the_key(keypair, monkeypatch, events: list[str]) -> MinerService:
    # the miner installs the key on exec-1; each key removal is recorded in `events`
    private_key = asyncssh.generate_private_key("ssh-ed25519").export_private_key().decode()
    ssh_service = Mock(
        generate_ssh_key=Mock(return_value=(b"encrypted", b"ssh-ed25519 AAAA")),
        decrypt_payload=Mock(return_value=private_key),
    )
    miner_service = build_miner_service_with_wallet(keypair, monkeypatch, ssh_service)
    miner_service.attestation_service.prepare_host_policy = AsyncMock(return_value=SimpleNamespace(known_hosts=None))
    miner_service._make_rest_request = AsyncMock(return_value=(200, {"message_type": "accepted"}))
    accepted = Mock(
        spec=AcceptSSHKeyRequest,
        executors=[SimpleNamespace(uuid="exec-1", address="1.2.3.4", ssh_port=22, ssh_username="root")],
    )
    monkeypatch.setattr(miner_service_module, "_parse_miner_response", lambda response_data: accepted)

    async def remove_ssh_key_via_rest(**kwargs) -> bool:
        events.append("key removed")
        return True

    miner_service._remove_ssh_key_via_rest = remove_ssh_key_via_rest
    return miner_service


@pytest.mark.asyncio
async def test_comparison_records_the_registration_observed_on_ssh_connect(keypair, monkeypatch):
    events = []
    service = build_miner_service_accepting_the_key(keypair, monkeypatch, events)
    monkeypatch.setattr(miner_service_module.settings, "VALIDATION_COMPARISON_ENABLED", True)
    executor = SimpleNamespace(uuid="exec-1", address="192.0.2.1", port=8091, ssh_port=2200, ssh_username="root",
                               tdx_quote=None, price_per_gpu=None, expected_node_hotkeys=[], ssh_host_key="reported key", port_range="40000-40099", port_mappings=None)
    monkeypatch.setattr(miner_service_module, "_parse_miner_response",
                        lambda _: Mock(spec=AcceptSSHKeyRequest, executors=[executor]))
    service.attestation_service.prepare_host_policy.return_value = SimpleNamespace(
        known_hosts=None, attestation_passed=False, gpu_attestation_passed=None, attestation_digest=None, tee_type=None,
    )
    monkeypatch.setattr(miner_service_module, "node_ssh_connect", AsyncMock())

    session = await service.open_node_ssh_connection_with_key_removed("miner", "192.0.2.1", 8091, "exec-1")

    assert session.observed_registration["executor_ssh_username"] == "root"
    assert session.observed_registration["executor_ssh_port"] == 2200
    assert session.observed_registration["ssh_host_key"] is None
    assert session.observed_registration["account_host_key_matches"] is None
    assert session.observed_registration["account_binding_required"] is False
    assert session.observed_registration["price_per_gpu"] is None
    assert session.observed_registration["declared_ports"] == {"port_range": "40000-40099", "port_mappings": None}
    assert session.observed_registration["tdx_attestation_passed"] is False
    assert session.observed_registration["tdx_quote_present"] is False
    assert events == ["key removed"]


@pytest.mark.asyncio
async def test_the_key_is_removed_right_after_connect_and_the_connection_stays_open(keypair, monkeypatch):
    # Arrange
    events: list[str] = []
    connection = KeptFakeConnection(DISK_USAGE_ANSWER)
    miner_service = build_miner_service_accepting_the_key(keypair, monkeypatch, events)
    connect_kwargs: dict = {}

    async def node_ssh_connect(**kwargs):
        connect_kwargs.update(kwargs)
        events.append("connected")
        return connection

    monkeypatch.setattr(miner_service_module, "node_ssh_connect", node_ssh_connect)

    # Act
    node_ssh = await miner_service.open_node_ssh_connection_with_key_removed("5Miner", "1.2.3.4", 8091, "exec-1")

    # Assert
    assert events == ["connected", "key removed"]
    assert node_ssh.connection is connection and not connection.is_closed_now
    assert connect_kwargs["keepalive_interval"] > 0 and connect_kwargs["keepalive_count_max"] > 0
    assert miner_service.in_flight == {}


@pytest.mark.asyncio
async def test_a_connect_that_fails_after_the_key_was_sent_still_removes_the_key(keypair, monkeypatch):
    # Arrange
    events: list[str] = []
    miner_service = build_miner_service_accepting_the_key(keypair, monkeypatch, events)
    monkeypatch.setattr(miner_service_module, "node_ssh_connect", AsyncMock(side_effect=OSError("refused")))

    # Act
    with pytest.raises(OSError):
        await miner_service.open_node_ssh_connection_with_key_removed("5Miner", "1.2.3.4", 8091, "exec-1")

    # Assert
    assert events == ["key removed"]


@pytest.mark.asyncio
async def test_a_key_the_miner_did_not_install_on_the_node_is_removed(keypair, monkeypatch):
    # Arrange
    ssh_service = Mock(generate_ssh_key=Mock(return_value=(b"encrypted", b"ssh-ed25519 AAAA")))
    miner_service = build_miner_service_with_wallet(keypair, monkeypatch, ssh_service)
    miner_service._make_rest_request = AsyncMock(return_value=(500, None))
    miner_service._remove_ssh_key_via_rest = AsyncMock(return_value=True)

    # Act
    with pytest.raises(NodeSshRefused):
        await miner_service.open_node_ssh_connection_with_key_removed("5Miner", "1.2.3.4", 8091, "exec-1")

    # Assert
    miner_service._remove_ssh_key_via_rest.assert_awaited_once()
    assert miner_service._remove_ssh_key_via_rest.await_args.kwargs["executor_id"] == "exec-1"


@pytest.mark.asyncio
async def test_a_call_whose_connect_fails_releases_the_node(keypair):
    # Arrange
    miner_service = MinerService(Mock(), Mock(), Mock(), Mock())
    miner_service.open_node_ssh_connection_with_key_removed = AsyncMock(side_effect=RuntimeError("no key"))
    client = make_client_on(keypair, miner_service)

    # Act
    with pytest.raises(RuntimeError):
        await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)

    # Assert
    assert miner_service.in_flight == {}


@pytest.mark.asyncio
async def test_a_call_cancelled_during_key_removal_still_removes_the_key_and_closes_the_connection(
    keypair, monkeypatch
):
    # Arrange
    events: list[str] = []
    connection = KeptFakeConnection(DISK_USAGE_ANSWER)
    miner_service = build_miner_service_accepting_the_key(keypair, monkeypatch, events)
    monkeypatch.setattr(miner_service_module, "node_ssh_connect", AsyncMock(return_value=connection))
    removal_started = asyncio.Event()
    finish_removal = asyncio.Event()

    async def remove_ssh_key_via_rest(**kwargs) -> bool:
        removal_started.set()
        await finish_removal.wait()
        events.append("key removed")
        return True

    miner_service._remove_ssh_key_via_rest = remove_ssh_key_via_rest
    call = asyncio.create_task(
        miner_service.open_node_ssh_connection_with_key_removed("5Miner", "1.2.3.4", 8091, "exec-1")
    )
    await removal_started.wait()

    # Act
    call.cancel()
    await asyncio.sleep(0)
    finish_removal.set()
    with pytest.raises(asyncio.CancelledError):
        await call

    # Assert
    assert events == ["key removed"]
    assert connection.is_closed_now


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


@pytest.mark.asyncio
async def test_a_key_removal_the_miner_did_not_confirm_closes_the_new_connection_and_raises(keypair, monkeypatch):
    # Arrange
    events: list[str] = []
    connection = KeptFakeConnection(DISK_USAGE_ANSWER)
    miner_service = build_miner_service_accepting_the_key(keypair, monkeypatch, events)
    monkeypatch.setattr(miner_service_module, "node_ssh_connect", AsyncMock(return_value=connection))
    miner_service._remove_ssh_key_via_rest = AsyncMock(return_value=False)

    # Act
    with pytest.raises(NodeSshKeyNotRemoved):
        await miner_service.open_node_ssh_connection_with_key_removed("5Miner", "1.2.3.4", 8091, "exec-1")

    # Assert
    assert connection.is_closed_now


@pytest.mark.asyncio
async def test_a_call_whose_key_removal_was_not_confirmed_keeps_no_connection(keypair):
    # Arrange
    new_connection = KeptFakeConnection(DISK_USAGE_ANSWER)
    miner_service = make_miner_service_opening(new_connection)
    miner_service.open_node_ssh_connection_with_key_removed.side_effect = [
        NodeSshKeyNotRemoved("exec-1"),
        NodeSshConnection(connection=new_connection, key_exchange_ms=40, ssh_connect_ms=30),
    ]
    client = make_client_on(keypair, miner_service)
    with pytest.raises(NodeSshKeyNotRemoved):
        await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)

    # Act
    readings_by_command = await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)

    # Assert
    assert DISK_USAGE in readings_by_command
    assert miner_service.open_node_ssh_connection_with_key_removed.await_count == 2


@pytest.mark.asyncio
async def test_a_reading_whose_parser_raises_loses_only_its_own_command(keypair):
    # Arrange
    broken_command = ReadWithBrokenParser()
    answer = make_answer(
        [
            {"name": broken_command.name, "reading": {"other": 1}, "error": None, "elapsed_ms": 1},
            {"name": DISK_USAGE.name, "reading": DISK_USAGE_READING, "error": None, "elapsed_ms": 2},
        ]
    )
    client = make_client(keypair, KeptFakeConnection(answer, 0))

    # Act
    readings_by_command = await client.do_many(NODE, [broken_command, DISK_USAGE], one_at_a_time=False)

    # Assert
    assert readings_by_command == {DISK_USAGE: DiskUsageReading(**DISK_USAGE_READING)}


@pytest.mark.asyncio
async def test_a_call_under_another_miner_hotkey_closes_the_kept_connection_and_connects_anew(keypair):
    # Arrange
    first_connection = KeptFakeConnection(DISK_USAGE_ANSWER)
    second_connection = KeptFakeConnection(DISK_USAGE_ANSWER)
    miner_service = make_miner_service_opening(first_connection, second_connection)
    client = make_client_on(keypair, miner_service)
    await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)
    node_under_another_miner = Node(
        executor_id="exec-1",
        miner_hotkey="5OtherMiner",
        public_address="203.0.113.7",
        is_rented=False,
        rented_pods=(),
    )

    # Act
    readings_by_command = await client.do_many(node_under_another_miner, [DISK_USAGE], one_at_a_time=False)

    # Assert
    assert DISK_USAGE in readings_by_command
    assert first_connection.is_closed_now
    assert len(second_connection.calls) == 1
    assert miner_service.open_node_ssh_connection_with_key_removed.await_args.args[0] == "5OtherMiner"


@pytest.mark.asyncio
async def test_a_kept_connection_older_than_the_max_age_is_replaced_by_a_new_one(keypair):
    # Arrange
    old_connection = KeptFakeConnection(DISK_USAGE_ANSWER)
    new_connection = KeptFakeConnection(DISK_USAGE_ANSWER)
    miner_service = make_miner_service_opening(old_connection, new_connection)
    client = make_client_on(keypair, miner_service)
    await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)
    client.kept_connection_by_executor_id["exec-1"].opened_at -= KEPT_CONNECTION_MAX_AGE_SECONDS + 1

    # Act
    readings_by_command = await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)

    # Assert
    assert DISK_USAGE in readings_by_command
    assert old_connection.is_closed_now
    assert miner_service.open_node_ssh_connection_with_key_removed.await_count == 2


@pytest.mark.asyncio
async def test_a_connection_idle_for_too_long_is_closed_by_the_next_call_of_any_node(keypair):
    # Arrange
    idle_connection = KeptFakeConnection(DISK_USAGE_ANSWER)
    other_node_connection = KeptFakeConnection(DISK_USAGE_ANSWER)
    client = make_client_on(keypair, make_miner_service_opening(idle_connection, other_node_connection))
    await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)
    client.kept_connection_by_executor_id["exec-1"].last_used_at -= KEPT_CONNECTION_MAX_IDLE_SECONDS + 1
    other_node = Node(
        executor_id="exec-2",
        miner_hotkey="5Miner",
        public_address="203.0.113.7",
        is_rented=False,
        rented_pods=(),
    )

    # Act
    await client.do_many(other_node, [DISK_USAGE], one_at_a_time=False)

    # Assert
    assert idle_connection.is_closed_now
    assert "exec-1" not in client.kept_connection_by_executor_id


@pytest.mark.asyncio
async def test_an_idle_connection_whose_node_lock_is_held_is_not_closed(keypair):
    # Arrange
    held_connection = KeptFakeConnection(DISK_USAGE_ANSWER)
    other_node_connection = KeptFakeConnection(DISK_USAGE_ANSWER)
    client = make_client_on(keypair, make_miner_service_opening(held_connection, other_node_connection))
    await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)
    client.kept_connection_by_executor_id["exec-1"].last_used_at -= KEPT_CONNECTION_MAX_IDLE_SECONDS + 1
    other_node = Node(
        executor_id="exec-2",
        miner_hotkey="5Miner",
        public_address="203.0.113.7",
        is_rented=False,
        rented_pods=(),
    )

    # Act
    async with client.lock_by_executor_id["exec-1"]:
        await client.do_many(other_node, [DISK_USAGE], one_at_a_time=False)

    # Assert
    assert not held_connection.is_closed_now
    assert "exec-1" in client.kept_connection_by_executor_id


@pytest.mark.asyncio
async def test_failed_connection_records_the_error_type_without_its_text(keypair, monkeypatch):
    miner_service = make_miner_service_opening(KeptFakeConnection(DISK_USAGE_ANSWER))
    miner_service.open_node_ssh_connection_with_key_removed.side_effect = ConnectionError("private connection detail")
    client = make_client_on(keypair, miner_service)
    saved = Mock()
    monkeypatch.setattr("scheduler.liumd_node_command_client.queue_observation", saved)
    token = scheduler_pass_id.set("test-pass")
    try:
        with pytest.raises(ConnectionError):
            await client.do_many(NODE, [DISK_USAGE], one_at_a_time=False)
    finally:
        scheduler_pass_id.reset(token)

    source, record = saved.call_args.args
    assert source == "scheduler_exchange"
    assert not record["answered"]
    assert record["failure_reason"] == "ConnectionError"
    assert "private connection detail" not in str(record)


def test_wave_observations_leave_unknown_and_short_windows_closed():
    service = make_miner_service_opening()
    service.observe_next_wave_block(100, 175, 1000.0)
    assert service.next_wave_estimate is None
    service.observe_next_wave_block(140, 175, 1012.0)
    assert service.next_wave_estimate == pytest.approx(1022.5)
    service.observe_next_wave_block(180, 175, 1024.0)
    assert service.next_wave_estimate is None


@pytest.mark.asyncio
async def test_an_active_request_without_a_wave_window_opens_no_connection(keypair, monkeypatch):
    service = make_miner_service_opening()
    monkeypatch.setattr(liumd_node_command_client_module.settings, "VALIDATION_COMPARISON_ENABLED", True)
    readings = await make_client_on(keypair, service).do_many(NODE, [REGISTRY_PULL], one_at_a_time=True)
    assert readings == {}
    service.open_node_ssh_connection_with_key_removed.assert_not_awaited()


@pytest.mark.asyncio
async def test_wave_leaves_a_scheduler_owner_and_claims_it_after_release():
    service = make_miner_service_opening()
    payload = SimpleNamespace(miner_hotkey="miner-a", job_batch_id="batch")
    listed = [SimpleNamespace(uuid="exec-a")]
    async with service.claim_node_for_scheduler_call("exec-a"):
        assert service._claim_for_cycle(payload, listed, {}) == []
        assert service.in_flight["exec-a"] == SCHEDULER_LANE
    assert service._claim_for_cycle(payload, listed, {}) == listed
    assert service.in_flight["exec-a"] == CYCLE_LANE


@pytest.mark.asyncio
async def test_a_measured_window_is_checked_again_after_connect(keypair, monkeypatch):
    service = make_miner_service_opening(KeptFakeConnection(DISK_USAGE_ANSWER))
    monkeypatch.setattr(liumd_node_command_client_module.settings, "VALIDATION_COMPARISON_ENABLED", True)
    client = make_client_on(keypair, service)
    service.next_wave_estimate = float("inf")
    command = RunVerifyX(seed=1, cipher_text="fixture")
    assert client.commands_admitted_before_wave([REGISTRY_PULL, command, DISK_USAGE]) == [command, DISK_USAGE]
    connect = client.get_live_connection

    async def connect_as_wave_comes_due(node, timing):
        connection = await connect(node, timing)
        service.next_wave_estimate = None
        return connection

    monkeypatch.setattr(client, "get_live_connection", connect_as_wave_comes_due)
    readings = await client.do_many(NODE, [command], one_at_a_time=True)
    assert readings == {}
    assert not client.kept_connection_by_executor_id[NODE.executor_id].node_ssh.connection.calls


@pytest.mark.asyncio
async def test_single_active_challenge_sent_only_with_a_full_worker_window(keypair, monkeypatch):
    command = RunVerifyX(seed=1, cipher_text="fixture")
    connection = KeptFakeConnection(make_answer([{"name": command.name, "error": "fixture", "reading": None}]))
    service = make_miner_service_opening(connection)
    client = make_client_on(keypair, service)
    monkeypatch.setattr(liumd_node_command_client_module.settings, "VALIDATION_COMPARISON_ENABLED", True)
    now = liumd_node_command_client_module.time.monotonic()
    service.next_wave_estimate = now + command.active_worker_seconds
    assert client.commands_admitted_before_wave([command]) == []
    service.next_wave_estimate = now + 900
    await client.do_many(NODE, [command], one_at_a_time=True)
    assert [c["name"] for c in json.loads(connection.process.stdin.data)["commands"]] == [command.name]


@pytest.mark.asyncio
@pytest.mark.parametrize("verified", [True, False, None])
async def test_machine_read_preserves_the_session_attestation(keypair, verified):
    command = ReadMachineSpecs()
    connection = KeptFakeConnection(make_answer([{"name": command.name, "reading": {}, "error": None, "elapsed_ms": 5}]))
    miner = make_miner_service_opening(connection)
    registration = {"tdx_attestation_passed": verified} if verified is not None else None
    miner.open_node_ssh_connection_with_key_removed = AsyncMock(return_value=NodeSshConnection(
        connection=connection, key_exchange_ms=40, ssh_connect_ms=30, observed_registration=registration))

    readings = await make_client_on(keypair, miner).do_many(NODE, [command], one_at_a_time=False)

    assert readings[command].session_tdx_attestation_passed is verified


def test_skipped_wave_registrations_record_the_owner_at_the_claim(monkeypatch):
    service = make_miner_service_opening()
    service.in_flight.update({"scheduler-node": SCHEDULER_LANE, "express-node": EXPRESS_LANE})
    service.express_queued = {"queued-node"}
    payload = SimpleNamespace(miner_hotkey="miner-a", job_batch_id="batch")
    listed = [SimpleNamespace(uuid=name) for name in ("scheduler-node", "express-node", "queued-node", "free-node")]
    captures = []
    monkeypatch.setattr(liumd_node_command_client_module.settings, "VALIDATION_COMPARISON_ENABLED", True)
    monkeypatch.setattr("services.miner_service.queue_observation", lambda kind, record: captures.append((kind, record)))
    attempt = wave_attempt_id.set("test-attempt")
    try:
        claimed = service._claim_for_cycle(payload, listed, {})
    finally:
        wave_attempt_id.reset(attempt)

    assert claimed == [listed[-1]]
    assert captures == [("wave_due_registrations", {
        "attempt_id": "test-attempt", "miner_hotkey": "miner-a", "listed": [node.uuid for node in listed],
        "claimed": ["free-node"], "skipped_owners": {
            "scheduler-node": {"in_flight": SCHEDULER_LANE, "express_queued": False},
            "express-node": {"in_flight": EXPRESS_LANE, "express_queued": False},
            "queued-node": {"in_flight": None, "express_queued": True},
        },
    })]
