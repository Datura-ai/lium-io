"""The historical subset of a signed observation. No tenant identifiers cross this boundary."""

import json
from uuid import UUID

from datura.telemetry import Report

STREAM = "reports:history:v1"
COUNTERS = "reports:history:counts"
MAX_EVENT_BYTES = 16 * 1024
MAX_BATCH_BYTES = 256 * 1024
MAX_SAMPLES = 100
MAX_AGE_MS = 900_000


def project(report: Report, registration: str) -> bytes:
    # The registration comes from the verified key binding, never from the report.
    miner, executor = registration.rsplit(":", 1)
    obs = report.observation
    sample = {
        "miner_hotkey": miner,
        "executor_uuid": str(UUID(executor)),
        "measured_at_ms": report.measured_at_ms,
        "boot_id": str(obs.boot_id),
        "collection_ms": report.collection_ms,
        "uptime_s": obs.uptime_s,
        "io_interval_ms": obs.io_interval_ms,
        "cpu_busy_pct": obs.cpu_busy_pct,
        "load_1m": obs.load_1m,
        "gpus": [],
    }
    if obs.memory:
        sample["ram_total_bytes"] = obs.memory.total_bytes
        sample["ram_available_bytes"] = obs.memory.available_bytes
    for prefix, disk in (("root", obs.root_disk), ("docker", obs.docker_disk)):
        if disk:
            sample[f"{prefix}_free_bytes"] = disk.free_bytes
            sample[f"{prefix}_used_bytes"] = disk.used_bytes
    if obs.disk_io:
        sample.update(obs.disk_io.model_dump(include={
            "read_bytes_s", "write_bytes_s", "read_iops", "write_iops", "max_busy_pct",
            "read_await_ms", "write_await_ms", "avg_queue_depth", "disk_latency_interval_ms",
        }))
    if obs.network:
        sample.update(obs.network.model_dump(include={
            "rx_bytes_s", "tx_bytes_s", "rx_errors", "tx_errors", "rx_drops", "tx_drops",
        }))
    if obs.processes:
        sample["process_count"] = obs.processes.count
        sample["running_process_count"] = obs.processes.running_observed
    if obs.containers:
        sample["container_count"] = obs.containers.count
        sample["running_container_count"] = obs.containers.running
    if obs.gpu:
        sample["gpu_count"] = obs.gpu.count
        sample["gpu_incomplete"] = obs.gpu.incomplete
        sample["gpus"] = [
            {"gpu_uuid": gpu.uuid.lower().replace("gpu-", "GPU-"), **gpu.model_dump(include={
                "utilization_pct", "memory_utilization_pct", "vram_total_mib", "vram_used_mib",
                "temperature_c", "power_mw", "power_limit_w", "clock_mhz", "compute_process_count",
            })} for gpu in obs.gpu.devices
        ]
    return json.dumps(sample, separators=(",", ":"), allow_nan=False).encode()
