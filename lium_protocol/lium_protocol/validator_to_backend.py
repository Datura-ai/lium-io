"""Messages the validator sends the backend over its WebSocket (`/validator/...`), one model per
`message_type`.

Two families share the socket and the backend reads both with one parser: the cycle results
(`ExecutorSpecRequest`, scores, estimates) and the answers to the backend's container requests
(`ContainerCreated`, `FailedRequest`, …). Both are here under one enum, `ValidatorMessageType`, with
the wire values the validator emits today (`neurons/validators/src/protocol/vc_protocol/validator_requests.py`
+ `payload_models/payloads.py`); the backend's copy (`src/protocol/validator_requests.py`) is a subset of
it — the difference is what this package exists to make visible.

Field types are what a receiver must accept: a field one side sends and the other ignores is here and
optional; a field an older validator omits is optional. A consumer that wants a stricter type
subclasses and registers (see base.py).
"""

from __future__ import annotations

import enum
import json
from datetime import datetime
from typing import Any, Literal

import pydantic

from .base import DeliveryStamps, Message, Registry, WorkloadKind


class ValidatorMessageType(enum.Enum):
    # cycle results and scores
    AuthenticateRequest = "AuthenticateRequest"
    MachineSpecRequest = "MachineSpecRequest"  # declared by both peers, sent by neither today
    ExecutorSpecRequest = "ExecutorSpecRequest"
    RentedMachineRequest = "RentedMachineRequest"
    LogStreamRequest = "LogStreamRequest"
    InspectorEventRequest = "InspectorEventRequest"
    DuplicateExecutorsRequest = "DuplicateExecutorsRequest"
    ResetVerifiedJobRequest = "ResetVerifiedJobRequest"
    NormalizedScoreRequest = "NormalizedScoreRequest"
    ScorePortionPerGpuTypeRequest = "ScorePortionPerGpuTypeRequest"
    RevenuePerGpuTypeRequest = "RevenuePerGpuTypeRequest"
    GpuEstimatesRequest = "GpuEstimatesRequest"
    EstimateResponse = "EstimateResponse"
    # DAH-3338: one chunk of the container states one cycle saw on one node, after its ExecutorSpecRequest
    PodStatesReport = "PodStatesReport"
    # answers to the backend's container requests (payload_models.ContainerResponseType)
    ContainerCreated = "ContainerCreated"
    ContainerStarted = "ContainerStarted"
    ContainerStopped = "ContainerStopped"
    ContainerDeleted = "ContainerDeleted"
    SshPubKeyAdded = "SshPubKeyAdded"
    SshPubKeyRemoved = "SshPubKeyRemoved"
    FailedRequest = "FailedRequest"
    PodLogsResponseToServer = "PodLogsResponseToServer"
    FailedGetPodLogs = "FailedGetPodLogs"
    DebugSshKeyAdded = "DebugSshKeyAdded"
    FailedAddDebugSshKey = "FailedAddDebugSshKey"
    JupyterServerInstalled = "JupyterServerInstalled"
    JupyterInstallationFailed = "JupyterInstallationFailed"
    # 1.16.0: the answer to ResetPodGpuRequest
    PodGpuResetResult = "PodGpuResetResult"
    # 2.4.0: the answer to LockPodGpuClocksRequest
    PodGpuClocksResult = "PodGpuClocksResult"
    # 2.5.0: after its start sweep, the creates a new connector runs again (DAH-5437)
    ResumedCreatesReport = "ResumedCreatesReport"
    # unreleased: while a connector drives a create, the beat that says so
    CreateDriverHeartbeat = "CreateDriverHeartbeat"


VALIDATOR_MESSAGES: Registry[ValidatorMessage] = Registry(ValidatorMessageType)


class VolumeEncryptionStatus(enum.StrEnum):
    ENABLED = "ENABLED"
    UNSUPPORTED_IMAGE = "UNSUPPORTED_IMAGE"
    DISABLED = "DISABLED"
    FAILED = "FAILED"


class ResetVerifiedJobReason(int, enum.Enum):
    DEFAULT = 0
    POD_NOT_RUNNING = 1  # container for pod is not running


class FailedContainerErrorCodes(enum.Enum):
    UnknownError = "UnknownError"
    NoSshKeys = "NoSshKeys"
    ContainerNotRunning = "ContainerNotRunning"
    DeletionInProgress = "DeletionInProgress"
    NoPortMappings = "NoPortMappings"
    InvalidExecutorId = "InvalidExecutorId"
    ExceptionError = "ExceptionError"
    FailedMsgFromMiner = "FailedMsgFromMiner"
    RentingInProgress = "RentingInProgress"
    NoJupyterPortMapping = "NoJupyterPortMapping"
    AttestationError = "AttestationError"
    # DAH-2703: the container the validator created was gone from the host before creation finished
    ContainerVanished = "ContainerVanished"
    # DAH-3338: the miner knows the executor but could not reach it; distinct from InvalidExecutorId
    ExecutorUnreachable = "ExecutorUnreachable"
    # a ContainerDeleteOnNodeLeftRequest found a container under the pod's name that the left placement did not
    # make, or reached another boot; nothing was deleted
    NotTheNodeLeft = "NotTheNodeLeft"
    # DAH-6737: the validator's own step left no container of the pod running: not billed, not a host fault
    PodDownNotHostFault = "PodDownNotHostFault"


class FailedContainerErrorTypes(enum.Enum):
    ContainerCreationFailed = "ContainerCreationFailed"
    ContainerDeletionFailed = "ContainerDeletionFailed"
    ContainerStopFailed = "ContainerStopFailed"
    ContainerStartFailed = "ContainerStartFailed"
    AddSSkeyFailed = "AddSSkeyFailed"
    UnknownRequest = "UnknownRequest"


class ContainerWarningCode(enum.Enum):
    ExternalVolumeFailed = "ExternalVolumeFailed"
    # the external volume is attached, nested Docker is turned off for it on this node
    DockerInDockerDisabled = "DockerInDockerDisabled"
    # DAH-5301: a reboot found a pod GPU hung and reset it before the new container started
    HungGpuReset = "HungGpuReset"
    # ...or found one hung and could not reset it: MIG, an NVLink peer outside the pod, a process
    # outside the pod on it, or the driver refused the reset
    HungGpuNotResetMig = "HungGpuNotResetMig"
    HungGpuNotResetNvlinkShared = "HungGpuNotResetNvlinkShared"
    HungGpuNotResetInUse = "HungGpuNotResetInUse"
    HungGpuNotResetUnsupported = "HungGpuNotResetUnsupported"
    # a create with `keep_container_layer` found no container of the pod on the node: it started from the image
    ContainerLayerGone = "ContainerLayerGone"


class ValidatorMessage(Message, DeliveryStamps):
    message_type: ValidatorMessageType


class AuthenticationPayload(pydantic.BaseModel):
    validator_hotkey: str
    timestamp: int

    def blob_for_signing(self) -> str:
        return json.dumps(self.model_dump(), sort_keys=True)


@VALIDATOR_MESSAGES.register
class AuthenticateRequest(ValidatorMessage):
    message_type: ValidatorMessageType = ValidatorMessageType.AuthenticateRequest
    payload: AuthenticationPayload
    signature: str
    # outside the signed payload: the validator acts on ContainerCreateRequest.keep_container_layer
    keeps_container_layer: bool | None = None

    def blob_for_signing(self) -> str:
        return self.payload.blob_for_signing()


@VALIDATOR_MESSAGES.register
class MachineSpecRequest(ValidatorMessage):
    message_type: ValidatorMessageType = ValidatorMessageType.MachineSpecRequest


class IncentiveReason(pydantic.BaseModel):
    """One structured zero-incentive reason (DAH-2340). `reason` is an append-only machine-readable code
    the backend keys off; `message_for_miner` is free text; `context` grows by key, never renames."""

    reason: str
    message_for_miner: str
    context: dict[str, Any] = pydantic.Field(default_factory=dict)


# `ExecutorSpecRequest.executor_uuid` of a miner-level failure (the validator's FAILED_MINER_EXECUTOR_UUID,
# core/validator.py): a placeholder, not a provider node. The backend keys its emission eligibility off it.
EXCLUDED_PROVIDER_EMISSION_EXECUTOR_ID = "11111111-1111-1111-1111-111111111111"


class ContainerState(enum.Enum):
    """DAH-3338: what the validator saw of one rented pod's container this cycle. `unknown` is a pod the
    validator could not inspect (the SSH transport died first) and is never read as `absent`; `reaped` is
    an orphan the stale-container cleanup removed."""

    running = "running"
    exited = "exited"
    absent = "absent"
    unknown = "unknown"
    reaped = "reaped"


class PodContainerState(pydantic.BaseModel):
    pod_id: str
    container_state: ContainerState
    observed_at: datetime
    cleanup_rental_id: str | None = pydantic.Field(default=None, exclude_if=lambda value: value is None)
    # a running pod whose start command ended (the container stays up); None while it runs or from an older validator
    start_command_exit_code: int | None = None
    # the container and run (Docker's StartedAt) the exit code was read from; a code is applied only to the pod's
    # current container and run. None from an older validator or when the run could not be read
    container_id: str | None = None
    container_started_at: datetime | None = None


# The backend bounds `ExecutorSpecRequest.pod_states` and one `PodStatesReport` chunk at this many entries.
POD_STATES_MAX_ITEMS = 256
# `ExecutorSpecRequest.rental_held_failures`: at most one entry per check in a cycle, and a cycle runs fewer checks.
RENTAL_HELD_FAILURES_MAX_ITEMS = 128


class PodSshResult(enum.StrEnum):
    """What the validator's once-per-cycle SSH probe of one rented pod read, without a key: `banner` is an
    `SSH-2.0` line; `refused` a connection the host turned away; `no_banner` a connection that closed or
    sent something else; `timeout` no answer within the probe's timeout (a powered-off machine lands here)."""

    banner = "banner"
    refused = "refused"
    no_banner = "no_banner"
    timeout = "timeout"


class PodSshObservation(pydantic.BaseModel):
    """One rented pod's SSH probe in one cycle. `errno` is the OS error behind a failed connect, None when
    there was none. `fleet_ok` is False when the cycle's non-banner share says the outage is on the
    validator's side, so the observation says nothing about this pod."""

    pod_id: str
    result: PodSshResult
    errno: int | None = None
    fleet_ok: bool = True
    observed_at: datetime | None = None


class CouldNotLookCode(enum.StrEnum):
    """The `ValidationEvent.reason_code` values that mean the validator could not look at the node this
    cycle, so its pod SSH observations are the only evidence for the rentals on it."""

    EXECUTOR_SSH_UNREACHABLE = "EXECUTOR_SSH_UNREACHABLE"
    EXECUTOR_TRANSPORT_UNREACHABLE = "EXECUTOR_TRANSPORT_UNREACHABLE"
    UPLOAD_FAILED = "UPLOAD_FAILED"
    SCRAPE_FAILED = "SCRAPE_FAILED"
    # the miner returned no result for a rented node; the report carries only its pod SSH observations
    EXECUTOR_RESULT_MISSING = "EXECUTOR_RESULT_MISSING"


class ValidationEvent(pydantic.BaseModel):
    """The validator's structured event for the check that decided the cycle's outcome (or where the
    pipeline halted). `reason_code` is a plain string: new codes appear on the validator first, and a
    receiver that does not know one still reads the event. Both peers keep extra keys."""

    model_config = pydantic.ConfigDict(extra="allow")

    event: str
    reason_code: str
    severity: str
    category: str = "runtime"
    impact: str
    remediation: str | None = None
    what_we_saw: dict[str, Any] = pydantic.Field(default_factory=dict)
    warnings: list[str] = pydantic.Field(default_factory=list)
    help_uri: str | None = None
    check_id: str | None = None
    pipeline_id: str | None = None
    trace_id: str | None = None
    when: datetime
    context: dict[str, Any] = pydantic.Field(default_factory=dict)


@VALIDATOR_MESSAGES.register
class PodStatesReport(ValidatorMessage):
    """DAH-3338: one chunk of the container states one cycle saw on one node, sent after that cycle's
    `ExecutorSpecRequest`. The backend writes the
    states onto the rental rows and nothing else (no cycle row, no validation report); the write is
    idempotent. `job_batch_id` is the cycle; `chunk_index` counts from 0 up to `chunk_total - 1`."""

    message_type: ValidatorMessageType = ValidatorMessageType.PodStatesReport
    validator_hotkey: str
    miner_hotkey: str
    executor_uuid: str
    job_batch_id: str
    chunk_index: int = pydantic.Field(ge=0)
    chunk_total: int = pydantic.Field(ge=1)
    pod_states: list[PodContainerState] = pydantic.Field(min_length=1, max_length=POD_STATES_MAX_ITEMS)
    # The same check start as the cycle's `ExecutorSpecRequest.check_started_at`, so the states are dated by the
    # check that saw them, not by the batch. None from a publisher that predates the field.
    check_started_at: datetime | None = None


@VALIDATOR_MESSAGES.register
class ResumedCreatesReport(ValidatorMessage):
    """2.5.0 (DAH-5437): sent once, first on the connector's first authenticated socket after its start sweep.
    `pod_ids` are the creates the previous connector was running that were cut off; the validator keeps no copy
    of a create request, so the backend sends each listed create again from its own records, and each gets its
    own reply. A create sent before this socket authenticated, still waiting and not listed, was lost with the
    old connector: the backend fails it at once. An older validator never sends this, and the backend then
    changes nothing."""

    message_type: ValidatorMessageType = ValidatorMessageType.ResumedCreatesReport
    pod_ids: list[str] = pydantic.Field(default_factory=list)


@VALIDATOR_MESSAGES.register
class CreateDriverHeartbeat(ValidatorMessage):
    """Sent on this socket while this connector still drives the create `command_id` for `pod_id`, every command
    heartbeat, including during the drain after it hands back the lead. The backend keeps the create's resend held
    while the beats come from the socket that sent it and resends it only once they stop. An older backend does not
    know the type and drops it."""

    message_type: ValidatorMessageType = ValidatorMessageType.CreateDriverHeartbeat
    pod_id: str
    command_id: str


@VALIDATOR_MESSAGES.register
class ExecutorSpecRequest(ValidatorMessage):
    """One executor's result for one cycle. `specs` is the scraped machine description; the backend types
    it as its `MachineSpecs`, the validator sends whatever the scraper produced, so the wire type is a
    JSON object."""

    message_type: ValidatorMessageType = ValidatorMessageType.ExecutorSpecRequest
    miner_hotkey: str
    miner_coldkey: str
    validator_hotkey: str
    executor_uuid: str
    executor_ip: str
    executor_port: int
    executor_ssh_port: int | None = None
    price_per_gpu: float | None = None
    specs: dict[str, Any] | None = None
    score: float | None = None
    synthetic_job_score: float | None = None
    log_text: str | None = None
    log_status: str | None = None
    job_batch_id: str
    netuid: int | None = None
    scored_at: datetime | None = None
    incentive: float | None = None
    incentive_source: str | None = None
    # DAH-2467: how `incentive` splits across the two pools; both None on an old publisher
    incentive_rented: float | None = None
    incentive_idle: float | None = None
    node_state_at_cycle: str | None = None
    incentive_formula_version: str | None = None
    incentive_formula_inputs: dict[str, Any] | None = None
    # None = the publisher did not report the field; [] = no catalogued reason was recorded
    incentive_reasons: list[IncentiveReason] | None = None
    collateral_deposited: bool | None = None
    ssh_pub_keys: list[str] | None = None
    executor_image: dict[str, Any] | None = None
    # CVM attestation provenance (validator-side; the backend ignores them until it adopts them)
    tee_type: str | None = None
    attestation_digest: str | None = None
    tdx_attestation_passed: bool | None = None
    gpu_attestation_passed: bool | None = None
    # DAH-2792: specs the validator scored for this miner in this job_batch_id; expected minus received
    # is what was lost on the socket
    batch_total: int | None = None
    # DAH-3338: per rented pod, the container state this cycle saw; at most POD_STATES_MAX_ITEMS entries
    # (the rest of the cycle's states travel in PodStatesReport chunks). None from a publisher that
    # predates the field.
    pod_states: list[PodContainerState] | None = pydantic.Field(default=None, max_length=POD_STATES_MAX_ITEMS)
    # The event behind `log_text`, structured; its `reason_code` is what the backend stores for the cycle.
    # None from a publisher that sends the event only inside `log_text`.
    validation_event: ValidationEvent | None = None
    # This cycle's SSH probe of each pod with an ssh_port rented on the node, successes included. None = the
    # publisher does not probe; [] = it probed and the node has no pod to probe.
    pod_ssh: list[PodSshObservation] | None = pydantic.Field(default=None, max_length=POD_STATES_MAX_ITEMS)
    # This cycle's DinD test container started on the host and its sshd never answered (a failing container
    # runtime). None from a publisher that predates the field.
    host_runtime_fault: bool | None = None
    # The GPU UUIDs this cycle's own kernel read (/proc/driver/nvidia) found for the node, set only from that read,
    # never copied from `specs`. None when no read was made or it failed, or from a publisher that predates the field.
    kernel_gpu_uuids_read: list[str] | None = None
    # A rented node whose machine scrape saw the Sysbox daemons down (its sysbox-runc test refused by sysbox-fs or
    # sysbox-mgr). `sysbox_runtime` still carries the node's last verified value. Separate from `host_runtime_fault`:
    # it is not a reason to stop billing. None from a publisher that predates the field.
    sysbox_daemon_down: bool | None = None
    # 2.17.0: the rented pods this cycle's pod checks judged, by pod id, each with the host-side fault codes found on
    # it (`RENTED_POD_PROC_FUSE_DISCONNECTED`); [] = judged and clean. A pod not listed was not judged. None = no check
    # judged a pod, or a publisher that predates the field.
    rented_pod_faults: dict[str, list[str]] | None = pydantic.Field(default=None, max_length=POD_STATES_MAX_ITEMS)
    # A rented node's check failures this cycle, in check order. [] = none; None from a validator that does not
    # send it.
    rental_held_failures: list[ValidationEvent] | None = pydantic.Field(
        default=None, max_length=RENTAL_HELD_FAILURES_MAX_ITEMS
    )
    # The check_ids of the checks that can reset a node idle-only (`ResetVerifiedJobRequest.unrented_only`) that this
    # cycle ran in full on the node and passed; a skipped run, or a pass reached without that check's own probe, is not
    # listed. [] when none did; None from a validator that does not send it.
    idle_checks_passed: list[str] | None = None
    # When this node check started (a wave check, a rerun or an express recheck); its `job_batch_id` is still the
    # cycle's. None from a publisher that predates the field, or that stamped only express rechecks.
    check_started_at: datetime | None = None


@VALIDATOR_MESSAGES.register
class RentedMachineRequest(ValidatorMessage):
    message_type: ValidatorMessageType = ValidatorMessageType.RentedMachineRequest


@VALIDATOR_MESSAGES.register
class LogStreamRequest(ValidatorMessage):
    message_type: ValidatorMessageType = ValidatorMessageType.LogStreamRequest
    miner_hotkey: str
    validator_hotkey: str
    executor_uuid: str
    pod_id: str
    logs: list[dict[str, Any]]


@VALIDATOR_MESSAGES.register
class InspectorEventRequest(ValidatorMessage):
    message_type: ValidatorMessageType = ValidatorMessageType.InspectorEventRequest
    miner_hotkey: str
    validator_hotkey: str
    executor_id: str
    job_batch_id: str
    pod_ids: list[str]
    outcome: str
    reason_code: str
    report: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    context: dict[str, Any] = pydantic.Field(default_factory=dict)
    pipeline_id: str | None = None
    trace_id: str | None = None
    when: str


@VALIDATOR_MESSAGES.register
class DuplicateExecutorsRequest(ValidatorMessage):
    message_type: ValidatorMessageType = ValidatorMessageType.DuplicateExecutorsRequest


@VALIDATOR_MESSAGES.register
class ResetVerifiedJobRequest(ValidatorMessage):
    message_type: ValidatorMessageType = ValidatorMessageType.ResetVerifiedJobRequest
    validator_hotkey: str
    miner_hotkey: str
    executor_uuid: str
    reason: ResetVerifiedJobReason = ResetVerifiedJobReason.DEFAULT
    # the check meant the reset for an idle node only; the backend applies it only while no customer pod runs
    # on the node. False (an older validator) = applied as before; an older backend ignores the field.
    unrented_only: bool = False


@VALIDATOR_MESSAGES.register
class NormalizedScoreRequest(ValidatorMessage):
    message_type: ValidatorMessageType = ValidatorMessageType.NormalizedScoreRequest
    normalized_scores: list[dict[str, Any]]


@VALIDATOR_MESSAGES.register
class ScorePortionPerGpuTypeRequest(ValidatorMessage):
    message_type: ValidatorMessageType = ValidatorMessageType.ScorePortionPerGpuTypeRequest
    portions: dict[str, float]


@VALIDATOR_MESSAGES.register
class RevenuePerGpuTypeRequest(ValidatorMessage):
    message_type: ValidatorMessageType = ValidatorMessageType.RevenuePerGpuTypeRequest


@VALIDATOR_MESSAGES.register
class GpuEstimatesRequest(ValidatorMessage):
    message_type: ValidatorMessageType = ValidatorMessageType.GpuEstimatesRequest
    estimates: dict[str, Any]  # {gpu_model: {"rented": {...}, "unrented": {...}}}


@VALIDATOR_MESSAGES.register
class EstimateResponse(ValidatorMessage):
    """The validator's answer to the backend's `GetEstimateRequest` (backend_to_validator)."""

    message_type: ValidatorMessageType = ValidatorMessageType.EstimateResponse
    request_id: str = ""
    estimate: dict[str, Any]
    # declared by the backend's copy; the validator's model has no such field, so it never sends one
    snapshot: dict[str, Any] | None = None


# --- answers to the backend's container requests --------------------------------------------------


class ContainerResponse(ValidatorMessage):
    """Every answer names the miner and the executor the request was for."""

    miner_hotkey: str
    executor_id: str


class PodContainerResponse(ContainerResponse):
    pod_id: str
    workload_kind: WorkloadKind = WorkloadKind.CUSTOMER_RENTAL


@VALIDATOR_MESSAGES.register
class ContainerCreated(PodContainerResponse):
    message_type: ValidatorMessageType = ValidatorMessageType.ContainerCreated
    container_name: str
    volume_name: str
    port_maps: list[tuple[int, int]]
    # DAH-1524: deploy-time profiler steps, each {name, [timestamp], [duration], [skipped]}; loose objects
    # so a new step name on the validator cannot break parsing on the backend
    profilers: list[dict[str, Any]] = []
    backup_log_id: str | None = None
    restore_path: str | None = None
    restore_log_id: str | None = None
    jupyter_url: str | None = None
    warnings: list[ContainerWarningCode] | None = None
    storage_limit_gb: int | None = None
    volume_limit_gb: int | None = None
    local_volume_path: str | None = None
    volume_encryption_status: VolumeEncryptionStatus | None = None
    # the ContainerCreateRequest's command_id, echoed so the backend can tell which dispatch this completes
    command_id: str = ""
    # the id Docker gave the container this create made; None from an older validator
    container_id: str | None = None
    # the pulled image's layer count and its size on this node's image store, as the validator read them sizing a
    # flatten (a Sysbox full-node rental); None when not read and from older validators. The backend keeps them per
    # image reference so placement leaves room for the one-layer copy a many-layer image needs on such a node.
    image_layers: int | None = None
    image_size_bytes: int | None = None
    # the pod has the files of the request's cached_model; False: it downloads them; None from an older validator
    cached_model_mounted: bool | None = None


@VALIDATOR_MESSAGES.register
class ContainerStarted(PodContainerResponse):
    message_type: ValidatorMessageType = ValidatorMessageType.ContainerStarted
    container_name: str


@VALIDATOR_MESSAGES.register
class ContainerStopped(PodContainerResponse):
    message_type: ValidatorMessageType = ValidatorMessageType.ContainerStopped
    container_name: str


@VALIDATOR_MESSAGES.register
class ContainerDeleted(PodContainerResponse):
    message_type: ValidatorMessageType = ValidatorMessageType.ContainerDeleted
    # the ContainerDeleteRequest's command_id, echoed so the backend can tell which delete send this confirms (a
    # delayed answer to an earlier send must not confirm a later one); empty from an older validator
    command_id: str = ""


@VALIDATOR_MESSAGES.register
class SshPubKeyAdded(PodContainerResponse):
    message_type: ValidatorMessageType = ValidatorMessageType.SshPubKeyAdded
    user_public_keys: list[str] = []
    # the AddSshPublicKeyRequest's command_id, echoed so the backend can tell which send this confirms
    command_id: str = ""


@VALIDATOR_MESSAGES.register
class SshPubKeyRemoved(PodContainerResponse):
    message_type: ValidatorMessageType = ValidatorMessageType.SshPubKeyRemoved
    user_public_keys: list[str] = []
    # 2.15.0: the RemoveSshPublicKeysRequest's command_id, echoed so the backend can tell which send this confirms
    command_id: str = ""


@VALIDATOR_MESSAGES.register
class FailedContainerRequest(PodContainerResponse):
    message_type: ValidatorMessageType = ValidatorMessageType.FailedRequest
    # the failed request's command_id, echoed for an AddSshPublicKeyRequest, (since lium-io#2028) a
    # ContainerCreateRequest and (DAH-7216) a ContainerDeleteRequest, incl. a ContainerDeleteOnNodeLeftRequest; empty
    # otherwise and from older validators
    command_id: str = ""
    error_type: FailedContainerErrorTypes = FailedContainerErrorTypes.ContainerCreationFailed
    error_code: FailedContainerErrorCodes | None = None
    # renter-safe headline: customer-facing events may show it, so never executor host details
    msg: str
    # DAH-2475: full structured diagnosis for ops — filler_run.failure_reason and logs, never customer events
    detail: str | None = None
    failure_step: str | None = None
    volume_encryption_status: VolumeEncryptionStatus | None = None
    # 1.1.0 (DAH-3504): the last lines a failed custom-Dockerfile build printed — the renter's own output,
    # never executor host data; None for every other failure and from validators before it
    build_log_tail: str | None = None
    # DAH-8874: the last lines a renter's container printed before it exited at start, its environment values masked.
    # It can hold the renter's secrets: for that renter only. None otherwise and from older validators
    container_output: str | None = None
    # 1.1.0 (DAH-3505): the Docker daemon's bounded reason for a failed volume step, or the fixed
    # dead-SSH-session hint for any other step; never executor host data; None otherwise and from older validators
    step_detail: str | None = None
    # as on ContainerCreated: read before a later step (the flatten's disk check) refused the create
    image_layers: int | None = None
    image_size_bytes: int | None = None


class PodLog(pydantic.BaseModel):
    uuid: str
    container_name: str | None = None
    container_id: str | None = None
    event: str | None = None
    exit_code: int | None = None
    reason: str | None = None
    error: str | None = None
    created_at: str


@VALIDATOR_MESSAGES.register
class PodLogsResponseToServer(PodContainerResponse):
    message_type: ValidatorMessageType = ValidatorMessageType.PodLogsResponseToServer
    container_name: str
    logs: list[PodLog] = []


@VALIDATOR_MESSAGES.register
class FailedGetPodLogs(PodContainerResponse):
    message_type: ValidatorMessageType = ValidatorMessageType.FailedGetPodLogs
    container_name: str
    msg: str


@VALIDATOR_MESSAGES.register
class DebugSshKeyAdded(ContainerResponse):
    message_type: ValidatorMessageType = ValidatorMessageType.DebugSshKeyAdded
    address: str
    port: int
    ssh_username: str
    ssh_port: int


@VALIDATOR_MESSAGES.register
class FailedAddDebugSshKey(ContainerResponse):
    message_type: ValidatorMessageType = ValidatorMessageType.FailedAddDebugSshKey
    msg: str


@VALIDATOR_MESSAGES.register
class JupyterServerInstalled(PodContainerResponse):
    message_type: ValidatorMessageType = ValidatorMessageType.JupyterServerInstalled
    jupyter_url: str


@VALIDATOR_MESSAGES.register
class JupyterInstallationFailed(PodContainerResponse):
    message_type: ValidatorMessageType = ValidatorMessageType.JupyterInstallationFailed
    msg: str


class GpuResetErrorCode(enum.Enum):
    """1.16.0: why a pod GPU reset did not run, or did not finish."""

    MigEnabled = "MigEnabled"
    NvlinkPeersOutsidePod = "NvlinkPeersOutsidePod"
    GpuInUseOutsidePod = "GpuInUseOutsidePod"
    ResetNotSupported = "ResetNotSupported"
    GpuNotInContainer = "GpuNotInContainer"
    ContainerNotFound = "ContainerNotFound"
    OperationInProgress = "OperationInProgress"
    ExecutorUnreachable = "ExecutorUnreachable"
    # 2.4.0: sysbox or TEE pod, no supported clocks, or the driver refused the lock
    ClockLockNotSupported = "ClockLockNotSupported"
    # 2.16.0: the host GPU listing failed, timed out or came back empty: the GPUs are gone from the host driver
    GpusLostOnHost = "GpusLostOnHost"
    # a clock reset (-rac/-rmc after a successful -rgc) gave no answer, so it could not be confirmed
    ResetUnconfirmed = "ResetUnconfirmed"


class GpuResetOutcome(pydantic.BaseModel):
    index: int
    uuid: str
    result: Literal["reset", "latch_cleared", "failed"]
    detail: str | None = None


@VALIDATOR_MESSAGES.register
class PodGpuResetResult(PodContainerResponse):
    """1.16.0: the answer to `backend_to_validator.ResetPodGpuRequest`, same `request_id`. `gpus` is
    one outcome per GPU the validator reset (possibly more than asked: NVLink peers inside the pod are
    reset together); empty when a precheck refused before anything changed."""

    message_type: ValidatorMessageType = ValidatorMessageType.PodGpuResetResult
    request_id: str
    ok: bool
    error_code: GpuResetErrorCode | None = None
    container_restarted: bool = False
    gpus: list[GpuResetOutcome] = []
    detail: str | None = None
    # the pod's container was down during this reset (its `docker stop` was sent, or it was found stopped by an
    # earlier reset). False: it was seen running and never touched, so it runs as before (container_restarted is
    # then false too). None: not known (refused before its state was read, a lost session, an older validator)
    pod_stopped: bool | None = None
    # this reset's own `docker stop` succeeded, so the pod is down because of this reset (also when it was refused
    # before any GPU was reset). False: never stopped by it (found stopped, a stop that failed, or refused before the
    # stop), and from validators older than this field
    stopped_by_reset: bool = False


class GpuClockOutcome(pydantic.BaseModel):
    index: int
    uuid: str
    result: Literal["locked", "reset", "failed"]
    applied_min_mhz: int | None = None
    applied_max_mhz: int | None = None
    detail: str | None = None


@VALIDATOR_MESSAGES.register
class PodGpuClocksResult(PodContainerResponse):
    """2.4.0: the answer to `backend_to_validator.LockPodGpuClocksRequest`, same `request_id`.
    `gpus` is one outcome per GPU touched, with the clamped range applied; empty when a precheck refused
    before anything changed, when `detail` says why. `error_code` reuses `GpuResetErrorCode`."""

    message_type: ValidatorMessageType = ValidatorMessageType.PodGpuClocksResult
    request_id: str
    ok: bool
    error_code: GpuResetErrorCode | None = None
    gpus: list[GpuClockOutcome] = []
    detail: str | None = None
