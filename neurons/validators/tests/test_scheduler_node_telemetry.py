"""DAH-8032: the node telemetry command: how its answer from the node is parsed."""

from datetime import UTC, datetime

import bittensor
import pytest
from scheduler.commands.node_telemetry import GpuTelemetryReading, ReadNodeTelemetry
from scheduler_factories import (
    CONTAINER_WIRE,
    GPU_WIRE,
    NEW_DAEMON_TELEMETRY_READING,
    NODE,
    TELEMETRY_READING,
    build_new_daemon_telemetry_wire,
    build_telemetry_wire,
)
from test_liumd_exec_client import FakeConnection, FakeProcess
from test_scheduler_liumd_node_command_client import make_answer, make_client

GPU_WIRE_WITHOUT_FIGURES = {
    "index": 1,
    "uuid": "GPU-6a2b3c4d-5e6f-7a8b-9c0d-1e2f3a4b5c6d",
    "utilization_percent": None,
    "memory_used_mib": None,
    "memory_total_mib": None,
    "temperature_celsius": None,
    "power_draw_watts": None,
    "power_limit_watts": None,
}


async def read_telemetry_through_liumd(keypair, telemetry_wire: dict) -> dict:
    answer = make_answer([{"name": ReadNodeTelemetry.name, "reading": telemetry_wire, "error": None}])
    client = make_client(keypair, FakeConnection(FakeProcess(answer, 0)))
    return await client.do_many(NODE, [ReadNodeTelemetry()], one_at_a_time=False)


@pytest.fixture
def keypair():
    return bittensor.Keypair.create_from_uri("//NodeTelemetryTest")


@pytest.mark.asyncio
async def test_the_telemetry_reading_is_parsed_into_nested_dataclasses(keypair):
    # Arrange / Act
    readings_by_command = await read_telemetry_through_liumd(keypair, build_telemetry_wire([GPU_WIRE]))

    # Assert
    assert readings_by_command == {ReadNodeTelemetry(): TELEMETRY_READING}


@pytest.mark.asyncio
async def test_gpu_figures_the_driver_did_not_report_are_parsed_as_none(keypair):
    # Arrange / Act
    readings_by_command = await read_telemetry_through_liumd(keypair, build_telemetry_wire([GPU_WIRE_WITHOUT_FIGURES]))

    # Assert
    gpu = readings_by_command[ReadNodeTelemetry()].gpus[0]
    assert gpu == GpuTelemetryReading(**GPU_WIRE_WITHOUT_FIGURES)


@pytest.mark.asyncio
async def test_a_node_without_gpus_is_parsed_with_an_empty_gpu_list(keypair):
    # Arrange / Act
    readings_by_command = await read_telemetry_through_liumd(keypair, build_telemetry_wire([]))

    # Assert
    assert readings_by_command[ReadNodeTelemetry()].gpus == ()


@pytest.mark.asyncio
async def test_an_old_daemon_answer_is_parsed_with_the_new_fields_as_none(keypair):
    # Arrange / Act
    readings_by_command = await read_telemetry_through_liumd(keypair, build_telemetry_wire([GPU_WIRE]))

    # Assert
    reading = readings_by_command[ReadNodeTelemetry()]
    assert reading.containers is None
    assert reading.root_filesystem is None
    assert reading.docker_data_root_filesystem is None
    assert reading.memory_dirty_bytes is None
    assert reading.memory_writeback_bytes is None
    assert reading.docker_error is None


@pytest.mark.asyncio
async def test_a_new_daemon_answer_is_parsed_into_filesystem_and_container_classes(keypair):
    # Arrange
    telemetry_wire = build_new_daemon_telemetry_wire([CONTAINER_WIRE])

    # Act
    readings_by_command = await read_telemetry_through_liumd(keypair, telemetry_wire)

    # Assert
    assert readings_by_command == {ReadNodeTelemetry(): NEW_DAEMON_TELEMETRY_READING}


@pytest.mark.asyncio
async def test_a_silent_docker_is_parsed_as_an_unknown_container_list_with_its_error(keypair):
    # Arrange
    telemetry_wire = build_new_daemon_telemetry_wire(None, docker_error="docker: timed out")
    telemetry_wire["docker_data_root_filesystem"] = None

    # Act
    readings_by_command = await read_telemetry_through_liumd(keypair, telemetry_wire)

    # Assert
    reading = readings_by_command[ReadNodeTelemetry()]
    assert reading.containers is None
    assert reading.docker_data_root_filesystem is None
    assert reading.docker_error == "docker: timed out"
    assert reading.root_filesystem is not None


@pytest.mark.asyncio
async def test_a_docker_without_containers_is_parsed_as_an_empty_container_list(keypair):
    # Arrange / Act
    readings_by_command = await read_telemetry_through_liumd(keypair, build_new_daemon_telemetry_wire([]))

    # Assert
    assert readings_by_command[ReadNodeTelemetry()].containers == ()


@pytest.mark.asyncio
async def test_a_nanosecond_docker_timestamp_is_parsed_into_an_aware_datetime(keypair):
    # Arrange
    container_wire = {**CONTAINER_WIRE, "started_at": "2026-12-09T10:00:01.987654321Z"}

    # Act
    readings_by_command = await read_telemetry_through_liumd(keypair, build_new_daemon_telemetry_wire([container_wire]))

    # Assert
    started_at = readings_by_command[ReadNodeTelemetry()].containers[0].started_at
    assert started_at == datetime(2026, 12, 9, 10, 0, 1, 987654, tzinfo=UTC)


@pytest.mark.asyncio
async def test_a_never_started_container_is_parsed_with_no_start_time(keypair):
    # Arrange
    container_wire = {**CONTAINER_WIRE, "state": "created", "started_at": None}

    # Act
    readings_by_command = await read_telemetry_through_liumd(keypair, build_new_daemon_telemetry_wire([container_wire]))

    # Assert
    assert readings_by_command[ReadNodeTelemetry()].containers[0].started_at is None
