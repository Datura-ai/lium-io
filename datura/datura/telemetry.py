"""Wire contract shared by the executor and the independent observation receiver."""

import hashlib
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import UUID

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from pydantic import BaseModel, ConfigDict, Field, model_validator

REPORT_PATH = "/v1/liumd-reports"
MAX_BYTES = 65536
Count = Annotated[int, Field(ge=0, le=2**63 - 1)]
Number = Annotated[float, Field(ge=0, le=1e30)]
Percent = Annotated[float, Field(ge=0, le=100)]


class Reading(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Capacity(Reading):
    free_bytes: Count
    free_inodes: Count | None
    read_only: bool


class Pressure(Reading):
    some_pct: Percent
    full_pct: Percent


class DiskIO(Reading):
    read_bytes_s: Number
    write_bytes_s: Number
    read_ops: Count
    write_ops: Count
    read_await_ms: Number | None
    write_await_ms: Number | None
    avg_queue_depth: Number

    @model_validator(mode="after")
    def check_await(self):
        if (self.read_ops == 0) != (self.read_await_ms is None) or (self.write_ops == 0) != (
            self.write_await_ms is None
        ):
            raise ValueError("await requires completed operations")
        return self


class Network(Reading):
    rx_bytes_s: Number
    tx_bytes_s: Number
    rx_errors: Count
    tx_errors: Count
    rx_drops: Count
    tx_drops: Count


class Gpu(Reading):
    uuid: str = Field(pattern=r"^GPU-[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$")
    vram_total_mib: Number | None
    vram_used_mib: Number | None
    utilization_pct: Percent | None
    temperature_c: int | None = Field(ge=-273, le=1000)
    power_mw: Count | None
    power_limit_w: Number | None
    clock_mhz: Count | None
    clocks_event_reasons: int | None = Field(ge=0, le=2**64 - 1)


class Inventory(Reading):
    count: Count
    incomplete: bool
    devices: list[Gpu] = Field(max_length=16)

    @model_validator(mode="after")
    def valid_devices(self):
        if len({gpu.uuid.lower() for gpu in self.devices}) != len(self.devices):
            raise ValueError("duplicate GPU UUID")
        if len(self.devices) > self.count or self.incomplete != (self.count > len(self.devices)):
            raise ValueError("inconsistent GPU count")
        return self


class Container(Reading):
    name: str = Field(pattern=r"^(pod|filler)_[A-Za-z0-9_.-]+$", max_length=128)
    # not a closed list: a state added by a newer Docker must not reject the whole report
    state: str = Field(pattern=r"^[a-z]{1,32}$")
    # unix seconds: the start of a running container, the end of a stopped one
    since: Count
    exit_code: int | None = None


class Observation(Reading):
    boot_id: UUID
    sample_interval_ms: Number = Field(gt=0)
    cpu_busy_pct: Percent | None
    ram_available_bytes: Count | None
    dirty_bytes: Count | None
    writeback_bytes: Count | None
    oom_kills_since_boot: Count | None
    memory_psi: Pressure | None
    io_psi: Pressure | None
    root_disk: Capacity | None
    docker_disk: Capacity | None
    run_free_bytes: Count | None
    disk_io: DiskIO | None
    io_in_flight: Count | None
    network: Network | None
    gpu: Inventory | None
    docker_info_ok: bool
    managed_running: Count | None
    # None: Docker did not answer, or liumd is older than this field
    containers: list[Container] | None = None


class Report(Reading):
    version: Literal[1]
    measured_at_ms: Count
    collection_ms: int = Field(ge=0, le=12000)
    observation: Observation


def validate_origin(origin: str) -> None:
    address = urlsplit(origin)
    if (
        address.scheme != "https"
        or not address.hostname
        or address.username is not None
        or origin != f"https://{address.netloc}"
        or not origin.isascii()
        or "\\" in origin
        or any(ord(c) <= 32 or ord(c) == 127 for c in origin)
    ):
        raise ValueError("expected an HTTPS origin")


def key_id(key: Ed25519PublicKey) -> str:
    return hashlib.sha256(key.public_bytes(Encoding.Raw, PublicFormat.Raw)).hexdigest()


def signing_bytes(audience: str, body: bytes) -> bytes:
    return b"lium-reports/v1\n" + audience.encode("ascii") + b"\n" + body
