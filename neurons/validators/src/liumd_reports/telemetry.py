"""V1 numeric telemetry. Missing sensors are distinct from observed zeros."""

from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

Count = Annotated[int, Field(strict=True, ge=0, le=2**63 - 1)]
Reading = Annotated[float, Field(strict=True, ge=0, le=1e30)]
Percent = Annotated[float, Field(strict=True, ge=0, le=100)]


class GpuReading(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    gpu_uuid: str = Field(pattern=r"^GPU-[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$")
    utilization_pct: Percent
    memory_utilization_pct: Percent
    vram_total_mib: Reading
    vram_used_mib: Reading | None
    temperature_c: int | None = Field(strict=True, ge=-273, le=1000)
    power_mw: Count | None
    power_limit_w: Reading | None
    clock_mhz: Count
    compute_process_count: Count | None


class TelemetrySample(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    miner_hotkey: str = Field(pattern=r"^[A-Za-z0-9_-]{1,128}$")
    executor_uuid: UUID
    measured_at_ms: Count
    received_at_ms: Count
    boot_id: UUID
    collection_ms: Count = Field(le=5000)
    uptime_s: Reading
    io_interval_ms: Reading
    cpu_busy_pct: Percent | None
    load_1m: Reading | None
    ram_total_bytes: Count | None = None
    ram_available_bytes: Count | None = None
    root_used_bytes: Count | None = None
    root_free_bytes: Count | None = None
    docker_used_bytes: Count | None = None
    docker_free_bytes: Count | None = None
    read_bytes_s: Count | None = None
    write_bytes_s: Count | None = None
    read_iops: Count | None = None
    write_iops: Count | None = None
    max_busy_pct: Percent | None = None
    read_await_ms: Reading | None = None
    write_await_ms: Reading | None = None
    avg_queue_depth: Reading | None = None
    disk_latency_interval_ms: Reading | None = None
    rx_bytes_s: Count | None = None
    tx_bytes_s: Count | None = None
    rx_errors: Count | None = None
    tx_errors: Count | None = None
    rx_drops: Count | None = None
    tx_drops: Count | None = None
    process_count: Count | None = None
    running_process_count: Count | None = None
    container_count: Count | None = None
    running_container_count: Count | None = None
    gpu_count: Count | None = None
    gpu_incomplete: bool | None = Field(default=None, strict=True)
    gpus: list[GpuReading] = Field(max_length=16)

    @model_validator(mode="after")
    def check_observation(self):
        if not -5000 <= self.received_at_ms - self.measured_at_ms < 90_000:
            raise ValueError("invalid measurement time")
        if len({card.gpu_uuid for card in self.gpus}) != len(self.gpus):
            raise ValueError("duplicate card")
        if self.gpu_count is None:
            if self.gpus or self.gpu_incomplete is not None:
                raise ValueError("missing GPU count")
        elif self.gpu_count < len(self.gpus) or self.gpu_incomplete != (len(self.gpus) < self.gpu_count):
            raise ValueError("inconsistent GPU count")
        for total, running in (
            (self.process_count, self.running_process_count),
            (self.container_count, self.running_container_count),
        ):
            if running is not None and (total is None or running > total):
                raise ValueError("inconsistent running count")
        return self
