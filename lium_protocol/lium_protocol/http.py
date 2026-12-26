"""Bodies of the backend HTTP API the validator calls between cycles (`clients/backend_client.py`, and
`clients/compute_client.py` for the uptime poll), as the validator must be able to parse them. The three typeless replies the backend sends down the
WebSocket (`Response`, `RentedMachineResponse`, `RevenuePerGpuTypeResponse`) are in
`backend_to_validator.SOCKET_REPLIES`, not here.

Wire models only: the validator's copy (`vc_protocol/compute_requests.py`) adds filtering and lookup
helpers on top of these shapes; the backend's (`compute_app_requests.py`) is what it serialises.
Where the two differ (`RentedPod.created_at` required on one side) the field is optional here, so
either copy parses the other's output.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

import pydantic


class RentedPod(pydantic.BaseModel):
    pod_id: str
    container_name: str
    rented_ports: list[int] = []
    created_at: datetime | None = None
    # DAH-2467: GPUs this pod holds; None = the backend predates the field, the validator then scores
    # the whole executor as rented
    gpu_count: int | None = None
    # DAH-2870: the external port of the pod's container port 22; None = none mapped or an older backend
    ssh_port: int | None = None
    # DAH-2870: the pod's status (`RUNNING`, `REBOOT_PENDING`, ...); None = an older backend
    status: str | None = None
    # DAH-6978: the GPU UUIDs the backend assigned to the pod; None = an older backend
    gpu_uuids: list[str] | None = None
    # the id of the container the validator created for the pod (`ContainerCreated.container_id`);
    # None = not reported yet or an older backend
    container_id: str | None = None


class RentedExecutor(pydantic.BaseModel):
    miner_hotkey: str
    executor_ip_address: str
    executor_ip_port: str
    pods: list[RentedPod]
    owner_flag: bool = False
    # DAH-5244: a pod on the node has an open rental contracted as a self-rent (the renter is the node's own
    # operator). Separate from owner_flag, which keeps its GPU-outside-tenant meaning and stays False.
    self_rent: bool = False


class NetworkEMA(pydantic.BaseModel):
    """EMA-smoothed network speed measurements for an executor."""

    ema_download_speed: float | None = None
    ema_upload_speed: float | None = None
    ema_verifyx_download_speed: float | None = None
    ema_verifyx_upload_speed: float | None = None


class ManualRentalInfo(pydantic.BaseModel):
    """Specs a special manual (bare-metal) rental is force-passed against; both fields drive the score."""

    gpu_model: str
    gpu_count: int


class MaintenanceWindow(pydantic.BaseModel):
    """A provider maintenance window, UTC, half-open: [starting_at, expiring_at)."""

    starting_at: datetime
    expiring_at: datetime


class FillerRevenueByGpuConfig(pydantic.BaseModel):
    """What Lium's fillers earned per GPU-hour, on average, on one GPU configuration ("8x B200"),
    over the trailing 24 hours: usd_per_gpu_hour = filler revenue / filler GPU-hours, per
    (base model, GPU count)."""

    base_model: str
    gpu_count: int
    usd_per_gpu_hour: float
    # the filler GPU-hours the average was taken over; the validator ignores a thin sample
    gpu_hours: float


class FillerInfo(pydantic.BaseModel):
    """One active filler run on a node, as the backend reports it."""

    filler_id: UUID
    container_name: str
    # the run's own GPU count (the node's for a whole-node run); null when unknown
    gpu_count: int | None = None
    # a problem the backend reports on this filler; a plain string so a new value never fails the response
    error_type: str | None = None


class ExecutorConfig(pydantic.BaseModel):
    """How the backend says one node is to be paid."""

    # the tier the validator must pay the node by right now, with pins, restrictions and a running
    # rental's starting tier already applied
    tier: Literal["secure", "flex", "spot"]


class RentedExecutorsResponse(pydantic.BaseModel):
    """`GET /internal/executors/rented`: every rented executor, the fillers to protect, the bans."""

    executors: dict[str, RentedExecutor]  # key = executor_id
    banned_guids: list[str] = []
    banned_hotkeys: list[str] = []
    banned_coldkeys: list[str] = []
    banned_provider_guids: list[str] = []
    # legacy single-filler map, kept for a peer that predates the list below
    filler_containers_by_executor: dict[str, str] = {}
    # executor_id → every active filler container name (DAH-2465)
    all_filler_containers_by_executor: dict[str, list[str]] = {}
    # executor_id → external ports its active fillers hold (DAH-2527)
    filler_ports_by_executor: dict[str, list[int]] = {}
    # DAH-6978: executor_id → the GPU UUIDs its active fillers hold (a whole-node filler lists every card)
    filler_gpu_uuids_by_executor: dict[str, list[str]] = {}
    gpu_splitting_config: dict[str, int] = {}  # executor_id → min_gpu_count_for_rental
    network_ema: dict[str, NetworkEMA] = {}
    spot_executor_ids: list[str] = []
    # the subset of spot_executor_ids that may take spot-node pay: set to Spot by the provider, or
    # demoted for penalties; never a banned hotkey, pin or no-incentive rental
    provider_spot_executor_ids: list[str] = []
    # executor_id → its pay record; a FLEX node is still listed in the spot lists above for an older validator
    executor_configs: dict[str, ExecutorConfig] = {}
    new_rentals_paused_executor_ids: list[str] = []
    # DAH-2703: executor_ids whose filler container was destroyed during create
    filler_create_kill_executor_ids: list[str] = []
    provider_discord_connected_executor_ids: list[str] | None = None
    # executor_ids the backend keeps unlisted until the provider confirms an e-mail address
    provider_email_held_executor_ids: list[str] = []
    # executor_ids inside a running provider maintenance window: no incentive from either pool, rented or not
    maintenance_executor_ids: list[str] = []
    # executor_id → its active filler runs; an entry may carry a problem the backend reports on that filler
    fillers_by_executor: dict[str, list[FillerInfo]] = {}
    # executor_id → its maintenance window; the validator fails a node whose cycle started inside it
    maintenance_windows_by_executor: dict[str, MaintenanceWindow] = {}
    default_job_owner_by_executor: dict[str, str] = {}  # executor_id → "miner" | "lium"
    manual_rental_executors: dict[str, ManualRentalInfo] = {}
    # average filler revenue per GPU configuration, read by the spot-node pay and the secure floor
    filler_revenue_by_gpu_config: list[FillerRevenueByGpuConfig] = []
    # executor_id → the least USD per GPU-hour an idle secure node is paid this cycle
    idle_pay_floor_by_executor: dict[str, float] = {}
    # executor_id → the hotkey its node is listed under (pool hotkey for a custodied account), for
    # every listed executor; the validator's verified record treats a write by any other hotkey as foreign
    executor_owner_hotkeys: dict[str, str] = {}
    cleanup_pending_by_executor: dict[str, list[dict[str, str]]] = {}


class PodRentalActiveResponse(pydantic.BaseModel):
    active: bool
    # DAH-2757: the pod's own state and the executor it belongs to
    status: str | None = None
    executor_id: str | None = None
    rental_closed_at: datetime | None = None
    # DAH-2545: where an encrypted rental volume is mounted in plaintext inside the container
    local_volume_path: str | None = None
    cleanup_allowed: bool = False
    balance_cleanup_allowed: bool = False


class PodHostRebootRecoveredRequest(pydantic.BaseModel):
    """`POST …/host-reboot-recovered`: the container exit the recovery reacted to."""

    container_finished_at: datetime


class PodHostRebootRecoveredResponse(pydantic.BaseModel):
    recorded: bool


class PodSshUnreachableResponse(pydantic.BaseModel):
    """`POST …/ssh-unreachable`: ``recorded`` False when the backend already holds this outage."""

    recorded: bool
    # "notified", "recorded" or "notify_failed"; None = an older backend
    delivery: str | None = None


class FillerRunActiveResponse(pydantic.BaseModel):
    active: bool
    executor_id: str | None = None
    status: str | None = None
    started_at: datetime | None = None


# One item of `POST /executors` on the compute-app REST API, read by `compute_client.get_executors_uptime`
# every 20 minutes (`poll_executors_uptime`). A comment, not a docstring: a docstring lands in the schema snapshot.
class ExecutorUptimeResponse(pydantic.BaseModel):
    executor_ip_address: str
    executor_ip_port: str
    uptime_in_minutes: int | None = None


class ExecutorHealthCheckResponse(pydantic.BaseModel):
    success: bool
    error: str | None = None
    details: dict[str, Any] | None = None
    reason_code: str | None = None


class DefaultDockerImage(pydantic.BaseModel, extra="allow"):
    """One item of `GET /executors/default-docker-image`; parsed leniently so new backend fields never
    break validation."""

    docker_image: str
    docker_image_tag: str
    docker_image_size: int | None = None
    docker_image_digest: str | None = None


class DefaultDockerImagesResponse(pydantic.RootModel[list[DefaultDockerImage]]):
    """The backend returns a bare JSON list."""


class NvmlReportAckResponse(pydantic.BaseModel):
    """Ack for a reported unknown driver (DAH-2451); the body is intentionally near-empty."""

    status: str | None = None


# every HTTP body, by the name the schema snapshot files it under
HTTP_MODELS: dict[str, type[pydantic.BaseModel]] = {
    model.__name__: model
    for model in (
        RentedExecutorsResponse,
        PodRentalActiveResponse,
        PodHostRebootRecoveredRequest,
        PodHostRebootRecoveredResponse,
        PodSshUnreachableResponse,
        FillerRunActiveResponse,
        ExecutorUptimeResponse,
        ExecutorHealthCheckResponse,
        DefaultDockerImagesResponse,
        NvmlReportAckResponse,
    )
}
