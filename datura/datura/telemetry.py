"""Wire contract shared by the executor and the independent observation receiver."""

import hashlib
from typing import Annotated, Literal
from uuid import UUID

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from pydantic import BaseModel, ConfigDict, Field, model_validator

REPORT_PATH = "/v1/liumd-reports"
MAX_BYTES = 65536
INTERVAL = 30
Count = Annotated[int, Field(ge=0, le=2**63 - 1)]
Number = Annotated[float, Field(ge=0, le=1e30)]
Percent = Annotated[float, Field(ge=0, le=100)]
Label = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[^\x00-\x1f]+$")]


class Reading(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Cpu(Reading):
    model: Label | None
    sockets: Count
    threads: Count


class Memory(Reading):
    total_bytes: Count
    available_bytes: Count | None


class Capacity(Reading):
    free_bytes: Count
    total_bytes: Count
    used_bytes: Count


class DiskIO(Reading):
    devices: Count
    read_bytes_s: Count
    write_bytes_s: Count
    read_iops: Count
    write_iops: Count
    max_busy_pct: Percent
    read_await_ms: Number | None = None
    write_await_ms: Number | None = None
    avg_queue_depth: Number | None = None
    disk_latency_interval_ms: Number | None = None


class Network(Reading):
    links: Count
    rx_bytes_s: Count
    tx_bytes_s: Count
    rx_errors: Count
    tx_errors: Count
    rx_drops: Count
    tx_drops: Count


class Gpu(Reading):
    uuid: str = Field(pattern=r"^GPU-[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$")
    model: Label
    vram_total_mib: Number
    vram_used_mib: Number | None
    utilization_pct: Percent
    memory_utilization_pct: Percent
    temperature_c: int | None = Field(ge=-273, le=1000)
    power_mw: Count | None
    power_limit_w: Number | None
    clock_mhz: Count
    compute_process_count: Count | None
    process_vram_bytes: Annotated[list[Count], Field(max_length=32)] | None


class Inventory(Reading):
    count: Count
    incomplete: bool
    driver: Label | None
    devices: list[Gpu] = Field(max_length=16)

    @model_validator(mode="after")
    def valid_devices(self):
        if len({gpu.uuid.lower() for gpu in self.devices}) != len(self.devices):
            raise ValueError("duplicate GPU UUID")
        if len(self.devices) > self.count or self.incomplete != (self.count > len(self.devices)):
            raise ValueError("inconsistent GPU count")
        return self


class Processes(Reading):
    count: Count
    running_observed: Count
    scan_limited: bool
    top_rss_bytes: list[Count] = Field(max_length=32)


class Containers(Reading):
    count: Count
    running: Count
    states: list[Literal["created", "restarting", "running", "removing", "paused", "exited", "dead"]] = Field(max_length=32)


class Observation(Reading):
    boot_id: UUID
    uptime_s: Number
    os: Label | None
    kernel: Label | None
    cpu: Cpu | None
    cpu_busy_pct: Percent | None
    load_1m: Number | None
    memory: Memory | None
    root_disk: Capacity | None
    docker_disk: Capacity | None
    io_interval_ms: Number
    disk_io: DiskIO | None
    network: Network | None
    gpu: Inventory | None
    processes: Processes | None
    containers: Containers | None
    docker_version: Label | None

    @model_validator(mode="after")
    def valid_counts(self):
        if self.processes and self.processes.running_observed > self.processes.count:
            raise ValueError("inconsistent process count")
        if self.containers and self.containers.running > self.containers.count:
            raise ValueError("inconsistent container count")
        return self


class Report(Reading):
    version: Literal[1]
    measured_at_ms: Count
    collection_ms: int = Field(ge=0, le=5000)
    observation: Observation


def key_id(key: Ed25519PublicKey) -> str:
    return hashlib.sha256(key.public_bytes(Encoding.Raw, PublicFormat.Raw)).hexdigest()


def signing_bytes(audience: str, body: bytes) -> bytes:
    return b"lium-reports/v1\n" + audience.encode("ascii") + b"\n" + body
