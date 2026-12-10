"""DAH-8032: the input of a scheduler rule and a node telemetry reading, shared by the scheduler tests."""

from typing import Any

from scheduler.checks.base import CheckInput
from scheduler.commands.base import Command
from scheduler.commands.node_telemetry import GpuTelemetryReading, NodeTelemetryReading
from scheduler.targets import Node, Target

from protocol.vc_protocol.compute_requests import RentedExecutorsResponse

CHECKED_AT = 1_765_000_000.0
NODE = Node(executor_id="executor-1", miner_hotkey="miner-hotkey", is_rented=False, rented_pods=())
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


def build_telemetry_wire(gpus: list[dict]) -> dict:
    # the telemetry document as the node sends it and as the backend gets it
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


def build_check_input(
    readings: dict[type[Command], Any],
    *,
    target: Target = NODE,
    memory: Any = None,
    backend_data: RentedExecutorsResponse | None = None,
    checked_at: float = CHECKED_AT,
) -> CheckInput:
    # the one input of a rule, with a free node and an empty backend answer unless the test says otherwise
    if backend_data is None:
        backend_data = RentedExecutorsResponse(executors={})
    return CheckInput(
        target=target,
        readings=readings,
        backend_data=backend_data,
        memory=memory,
        checked_at=checked_at,
    )
