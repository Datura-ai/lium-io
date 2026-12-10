"""DAH-8032: the node telemetry command: how its answer from the node is parsed."""

import bittensor
import pytest
from scheduler.commands.node_telemetry import GpuTelemetryReading, ReadNodeTelemetry
from scheduler_factories import GPU_WIRE, NODE, TELEMETRY_READING, build_telemetry_wire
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
    return await client.do_many(NODE, [ReadNodeTelemetry()])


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
