"""DAH-8032: the node telemetry check, its reading's parsing and its evidence on the way to the table and the backend."""

import json
from unittest.mock import AsyncMock

import bittensor
import pytest
from scheduler.checks.base import CheckInput, Decision, Verdict
from scheduler.checks.node_telemetry import NodeTelemetryCheck
from scheduler.commands.node_telemetry import (
    GpuTelemetryReading,
    NodeTelemetryReading,
    ReadNodeTelemetry,
)
from scheduler.core import DueCheck, get_check_targets
from scheduler.decision_publisher import BackendDecisionPublisher
from scheduler.targets import Node
from test_liumd_exec_client import FakeConnection, FakeProcess
from test_scheduler_liumd_node_command_client import make_answer, make_client

from daos.scheduler_check_state import dump_to_json_value
from protocol.vc_protocol.compute_requests import CheckDecisionResponse, RentedExecutorsResponse

CHECKED_AT = 1_765_000_000.0
RENTED_NODE = Node(executor_id="executor-1", miner_hotkey="miner-hotkey", is_rented=True, rented_pods=())
GPU_WIRE = {
    "index": 0,
    "uuid": "GPU-5f1c2d3e-4a5b-6c7d-8e9f-0a1b2c3d4e5f",
    "utilization_percent": 87,
    "memory_used_mib": 40960,
    "memory_total_mib": 81920,
    "temperature_celsius": 64,
    "power_draw_watts": 312.5,
    "power_limit_watts": 700.0,
}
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


def build_telemetry_wire(gpus: list[dict]) -> dict:
    return {
        "boot_id": "0f8e7d6c-5b4a-4392-8170-6f5e4d3c2b1a",
        "uptime_seconds": 86400,
        "load_average_1m": 1.25,
        "memory_total_kb": 1056768000,
        "memory_available_kb": 812000000,
        "gpus": gpus,
    }


TELEMETRY_READING = NodeTelemetryReading(
    boot_id="0f8e7d6c-5b4a-4392-8170-6f5e4d3c2b1a",
    uptime_seconds=86400,
    load_average_1m=1.25,
    memory_total_kb=1056768000,
    memory_available_kb=812000000,
    gpus=(GpuTelemetryReading(**GPU_WIRE),),
)


async def read_telemetry_through_liumd(keypair, telemetry_wire: dict) -> dict:
    answer = make_answer([{"name": ReadNodeTelemetry.name, "reading": telemetry_wire, "error": None}])
    client = make_client(keypair, FakeConnection(FakeProcess(answer, 0)))
    return await client.do_many(RENTED_NODE, [ReadNodeTelemetry()])


@pytest.fixture
def keypair():
    return bittensor.Keypair.create_from_uri("//NodeTelemetryTest")


def test_a_telemetry_reading_is_ok_with_the_reading_as_evidence():
    # Arrange
    check_input = CheckInput(
        target=RENTED_NODE,
        readings={ReadNodeTelemetry: TELEMETRY_READING},
        backend_data=RentedExecutorsResponse(executors={}),
        memory=None,
        checked_at=CHECKED_AT,
    )

    # Act
    decision = NodeTelemetryCheck().decide_verdict(check_input)

    # Assert
    assert decision == Decision(Verdict.OK, evidence=TELEMETRY_READING)


def test_the_telemetry_check_targets_a_rented_node():
    # Arrange / Act
    targets = get_check_targets(RENTED_NODE, NodeTelemetryCheck())

    # Assert
    assert targets == [RENTED_NODE]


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


def test_the_telemetry_evidence_is_saved_as_nested_json():
    # Arrange / Act
    evidence_json = dump_to_json_value(TELEMETRY_READING)

    # Assert
    assert json.loads(json.dumps(evidence_json)) == build_telemetry_wire([GPU_WIRE])


@pytest.mark.asyncio
async def test_the_telemetry_evidence_is_reported_to_the_backend_as_nested_json():
    # Arrange
    backend_client = AsyncMock()
    backend_client.report_check_decision = AsyncMock(return_value=CheckDecisionResponse(recorded=True))
    due_check = DueCheck(check=NodeTelemetryCheck(), target=RENTED_NODE, commands=[ReadNodeTelemetry()], memory=None)

    # Act
    await BackendDecisionPublisher(backend_client).publish_decision(
        due_check, Decision(Verdict.OK, evidence=TELEMETRY_READING), 1_800_000_000.0
    )

    # Assert
    assert backend_client.report_check_decision.await_args.kwargs["evidence"] == build_telemetry_wire([GPU_WIRE])
