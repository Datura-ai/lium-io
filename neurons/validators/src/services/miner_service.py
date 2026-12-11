import asyncio
import json
import logging
import shlex
import time
from collections.abc import AsyncIterator, Awaitable, Container, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated
from uuid import UUID

import aiohttp
import yarl
from asyncssh import SSHKey
import asyncssh
import bittensor
from clients.validator_portal_api import first_owner_hotkeys_read, portal_owner_hotkeys
from datura.requests.miner_requests import (
    AcceptSSHKeyRequest,
    ExecutorSSHInfo,
    FailedRequest,
    PodLogsResponse,
    RequestType,
    SSHKeyRemoved,
)
from datura.requests.validator_requests import (
    ExecutorInfo,
    ExecutorListResponse,
    SimpleValidatorRequest,
    SSHPubKeyRemoveRequest,
    SSHPubKeySubmitRequest,
    GetPodLogsRequest,
    AuthenticationPayload,
    ssh_pubkey_removal_blob,
    ssh_pubkey_signing_blob,
)
from fastapi import Depends
from payload_models.payloads import (
    storage_repository_spec,
    BackupContainerRequest,
    CancelStorageOperationRequest,
    RestoreContainerRequest,
    ContainerBaseRequest,
    ContainerCreateRequest,
    ContainerDeleteOnNodeLeftRequest,
    ContainerDeleteRequest,
    ContainerStartRequest,
    ContainerStopRequest,
    AddSshPublicKeyRequest,
    RemoveSshPublicKeysRequest,
    FailedContainerErrorCodes,
    FailedContainerErrorTypes,
    FailedContainerRequest,
    MinerJobEnryptedFiles,
    MinerJobRequestPayload,
    GetPodLogsRequestFromServer,
    PodLogsResponseToServer,
    FailedGetPodLogs,
    AddDebugSshKeyRequest,
    DebugSshKeyAdded,
    FailedAddDebugSshKey,
    GpuResetErrorCode,
    InstallJupyterServerRequest,
    JupyterInstallationFailed,
    LockPodGpuClocksRequest,
    PodGpuClocksResult,
    PodGpuResetResult,
    ResetPodGpuRequest,
    WorkloadKind,
    now_ms,
)

from services import executor_payload
from core.config import settings
from core.utils import _m, _StructuredMessage, get_extra_info
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse
from protocol.vc_protocol.validator_requests import bound_pod_states, chunk_pod_states
from services.attestation_service import AttestationService
from services.docker_service import (
    DockerService,
    _cleanup_to_completion,
    create_steps_after_reply,
    customer_creates,
    executor_key,
    half_started_stop_retry,
    inflight_creates,
)
from services.default_docker_image_digest_service import fetch_executor_image_digest
from services.executor_image_policy import ExpectedImageSnapshot, normalize_sha256_digest
from services.node_host import (
    NodeHostError,
    NonPublicAddressError,
    for_payload_miner,
    is_ip_literal,
    node_session,
    node_ssh_connect,
    registered_host_key_matches_session,
    resolve_node_host,
    trusted_session,
)
from services.validation_observations import queue_observation, wave_attempt_id
from services.redis_service import MACHINE_SPEC_CHANNEL, POD_STATES_CHANNEL, RedisService
from services.efa_link_probe import measure_and_attach as measure_and_attach_efa
from services.roce_link_probe import CYCLE_JOB_WAIT_SECONDS, PROBE_TAIL_MARGIN_SECONDS, measure_and_attach
from services.ssh_service import SSHService
from services.task.checks.duplicate_executor import _gpu_uuids
from services.task.checks.rental_probe import wait_for_teardowns_after_verdict
from services.task.availability import (
    AvailabilityErrorCode,
    availability_errors,
    build_executor_unreachable_by_miner_event,
    build_rented_executor_not_listed_event,
    RunningOutageTally,
)
from services.task.messages import TenantEnforcementMessages
from services.task.result_handler import rental_pay_flags
from incentive.config import BASE_GPU_MAP
from services.task_service import TaskService, JobResult
from services.storage_operations import (
    cancel_storage_operation,
    report_launch_failure,
    forget_storage_helper,
    note_started_storage_helper,
    start_storage_operation,
    storage_dispatch_holds_volume,
    supports_workspace_field,
)
from services.storage_operations import run_job_with_secrets
from services.upload_nonce import upload_nonce_for_miner

logger = logging.getLogger(__name__)

# key removals waiting for a pod's background stop retry, kept referenced until they finish
_KEY_REMOVALS_AFTER_STOP_RETRY: set[asyncio.Task] = set()


async def _remove_ssh_key_after_stop_retry(stop_retry: asyncio.Task, remove_ssh_key: Awaitable[bool]) -> bool:
    """A failed start's background stop retry reconnects with the request's key: the key goes once that retry is done,
    and at once if this wait is cancelled, so it never outlives the request's steps."""
    try:
        await asyncio.wait({stop_retry})
    except asyncio.CancelledError:
        await _cleanup_to_completion(remove_ssh_key)
        raise
    return await remove_ssh_key


# rows the wave builds from the miner's answer alone, without checking the node (DAH-6596)
MINER_ANSWER_REASON_CODES = frozenset(
    {AvailabilityErrorCode.EXECUTOR_UNREACHABLE_BY_MINER, AvailabilityErrorCode.RENTED_EXECUTOR_NOT_LISTED}
)


async def _storage_known_hosts(docker_service: DockerService, executor_info: ExecutorSSHInfo, payload):
    """The same pinned host-key policy the rental paths use, for backup/restore/cancel SSH."""
    return await docker_service._prepare_known_hosts_policy(
        executor_info,
        payload.miner_hotkey,
        {"miner_hotkey": payload.miner_hotkey, "executor_id": payload.executor_id, "pod_id": payload.pod_id},
    )


def _get_error_details(error: Exception) -> str:
    """Extract exception details. For RetryError unwraps the underlying exception."""
    last_attempt = getattr(error, 'last_attempt', None)
    if last_attempt:
        last_exc = last_attempt.exception()
        if last_exc:
            return f"RetryError, {type(last_exc).__name__}: {str(last_exc)}"
    return f"{type(error).__name__}: {str(error)}"


def _is_miner_unreachable_error(error: Exception) -> bool:
    """A timeout, a refused/dropped connection or an axon address we refuse to dial: the miner is not reachable,
    not misbehaving (DAH-3593). A refused name arrives wrapped in a ClientConnectionError, a refused literal bare."""
    last_attempt = getattr(error, "last_attempt", None)
    if last_attempt is not None and last_attempt.exception() is not None:
        error = last_attempt.exception()
    return isinstance(error, (asyncio.TimeoutError, aiohttp.ClientConnectionError, NodeHostError))


_storage_repository_spec = storage_repository_spec


def _missing_executor_failure(
    msg: AcceptSSHKeyRequest, executor_id: str, default_extra: dict
) -> tuple[_StructuredMessage, FailedContainerErrorCodes]:
    """Log text and code for an AcceptSSHKeyRequest that does not carry the requested executor.

    DAH-3338: the miner now says which executors it KNOWS (known_executor_ids) apart from which
    ACCEPTED the key (executors). An id the miner lists but did not return is a node it could not
    reach, ExecutorUnreachable; an id the miner does not list is InvalidExecutorId, worded "the
    miner no longer lists this executor" (DAH-4481). A miner that predates known_executor_ids sends
    None: it is still InvalidExecutorId, worded by `_ssh_key_not_accepted_text` (DAH-3508).
    """
    if msg.known_executor_ids is not None and executor_id in msg.known_executor_ids:
        return (
            _m(
                "Error: Executor unreachable",
                extra=get_extra_info({**default_extra, "executors_returned": len(msg.executors)}),
            ),
            FailedContainerErrorCodes.ExecutorUnreachable,
        )
    if msg.known_executor_ids is not None:
        # DAH-4481: the miner lists its executors and this id is not among them (e.g. the machine was
        # re-registered under a new id). Saying "no executor accepted the SSH key" sent readers after a
        # host SSH fault. The code stays InvalidExecutorId, the backend's existing name for this case.
        return (
            _m(
                "Error: the miner no longer lists this executor",
                extra=get_extra_info(
                    {
                        **default_extra,
                        "reason_code": "EXECUTOR_NOT_LISTED_BY_MINER",
                        "known_executors": len(msg.known_executor_ids),
                    }
                ),
            ),
            FailedContainerErrorCodes.InvalidExecutorId,
        )
    return _ssh_key_not_accepted_text(msg.executors, default_extra), FailedContainerErrorCodes.InvalidExecutorId


def _log_miner_bindings(msg: AcceptSSHKeyRequest, default_extra: dict) -> None:
    """DAH-6740: log each executor's answer on whether our key was issued for its miner, to count before it is
    enforced. unknown: an older executor or miner sent none; unrecognised (set by the model): any other value."""
    bindings: dict[str, str] = {}
    for executor in msg.executors:
        # the first entry per uuid, as _first_entry_per_uuid keeps it for verification
        bindings.setdefault(str(executor.uuid), executor.ssh_key_miner_binding or "unknown")
    if bindings:
        logger.info(_m("ssh_key_miner_binding", extra=get_extra_info({**default_extra, "bindings": bindings})))


def _parse_miner_response(response_data: dict) -> AcceptSSHKeyRequest | FailedRequest | PodLogsResponse:
    """Parse miner REST API response based on message_type field.

    Args:
        response_data: JSON response data from miner

    Returns:
        Parsed response model (AcceptSSHKeyRequest, PodLogsResponse, or FailedRequest)

    Raises:
        ValueError: If message_type is missing or unknown
    """
    message_type_str = response_data.get("message_type")
    if not message_type_str:
        logger.error(
            f"Response missing message_type field. Raw payload: {json.dumps(response_data)}"
        )
        # Treat missing message_type as unexpected response
        return FailedRequest(
            message_type=RequestType.FailedRequest,
            details="Missing message_type in response"
        )

    try:
        message_type = RequestType(message_type_str)
    except ValueError:
        logger.error(
            f"Unknown message_type: {message_type_str}. Raw payload: {json.dumps(response_data)}"
        )
        # Treat unknown message_type as unexpected response
        return FailedRequest(
            message_type=RequestType.FailedRequest,
            details=f"Unknown message_type: {message_type_str}"
        )

    # Dispatch to appropriate model based on message_type
    if message_type == RequestType.AcceptSSHKeyRequest:
        return AcceptSSHKeyRequest.model_validate(response_data)
    elif message_type == RequestType.PodLogsResponse:
        return PodLogsResponse.model_validate(response_data)
    elif message_type in [RequestType.FailedRequest, RequestType.UnAuthorizedRequest, RequestType.SSHKeyRemoved]:
        return FailedRequest.model_validate(response_data)
    elif message_type == RequestType.SSHKeyRemoved:
        return SSHKeyRemoved.model_validate(response_data)
    else:
        # Handle any other unknown message types
        logger.error(
            f"Unexpected message_type: {message_type}. Raw payload: {json.dumps(response_data)}"
        )
        return FailedRequest(
            message_type=RequestType.FailedRequest,
            details=f"Unexpected message_type: {message_type}"
        )


def _bypasses_renting_in_progress(payload: ContainerBaseRequest) -> bool:
    if not isinstance(payload, ContainerDeleteRequest):
        return False
    if payload.workload_kind == WorkloadKind.FILLER:
        return True
    if isinstance(payload, ContainerDeleteOnNodeLeftRequest):
        # DAH-6531: it checks the pod's creates itself; the source create's pending flag outlives its run while its
        # receipt is processed, and declining here would drop the delete
        return True
    # DAH-2728: the pending-pod flag this guard reads is set by the very create this delete is
    # about to cancel, so declining here would leave that create to finish and orphan its
    # container — the exact failure the delete was sent to prevent.
    return inflight_creates.is_running(payload.pod_id, executor_key(payload))


def _ssh_key_not_accepted_text(executors: list[ExecutorSSHInfo], default_extra: dict) -> _StructuredMessage:
    """Why the miner's answer carried no executor this validator can use (DAH-3508).

    An empty list is the usual case and says nothing about the id: the miner lists only the
    executors that answered its SSH key upload, so a node that did not answer is left out. The old
    text for both cases read "Invalid executor id", which sent every reader after a wrong uuid.
    """
    if not executors:
        return _m(
            "Error: no executor accepted the SSH key",
            extra=get_extra_info({**default_extra, "executors_returned": 0}),
        )
    return _m(
        "Error: the miner returned a different executor id",
        extra=get_extra_info(
            {
                **default_extra,
                "executors_returned": len(executors),
                "returned_executor_id": str(executors[0].uuid),
            }
        ),
    )


JOB_LENGTH = 30

# HTTP timeout constants for REST API calls
REST_SSH_SUBMIT_TIMEOUT = 30  # Timeout for SSH key submission requests
REST_EXECUTOR_LIST_TIMEOUT = 5  # the miner's POST /executors is a DB read
REST_CONTAINER_OP_TIMEOUT = 30  # Timeout for container operations
REST_POD_LOGS_TIMEOUT = 30  # Timeout for pod logs requests
REST_SSH_REMOVE_TIMEOUT = 10  # Timeout for SSH key removal requests
MINER_RESTART_WAIT_S = 90  # how long a create waits for a miner that refuses connections
MINER_RESTART_RETRY_S = 5
# a connect that gets no answer (a stopped miner's address during a redeploy) fails fast as ConnectionTimeoutError
MINER_CONNECT_TIMEOUT_S = 10

# Emitted instead of a validation result for an executor under a special manual (bare-metal)
# rental. Distinct string so manual passes are greppable in Loki and can never be mistaken for a
# node that actually passed validation -- nothing about this node was verified.
MANUAL_RENTAL_FORCED_PASS_EVENT = "Executor force-passed as special manual rental (not validated)"

# DAH-2958: who is verifying an executor right now (values of MinerService.in_flight).
CYCLE_LANE = "cycle"
EXPRESS_LANE = "express"
# The wave verified it this cycle and its result is not yet in the validated set (the cycle
# seeds that set once, after scoring and publishing — minutes after the miner's wave returned).
# Kept in in_flight so the express lane does not run the same node a second time meanwhile.
CYCLE_DONE = "cycle-done"
# the scheduler holds one node for one call; the express lane skips it meanwhile
SCHEDULER_LANE = "scheduler"
# the scheduler keeps its node connections open between calls; keepalive closes one whose node went away
SCHEDULER_SSH_KEEPALIVE_INTERVAL_SECONDS = 30
SCHEDULER_SSH_KEEPALIVE_COUNT_MAX = 3
# DAH-6137: a rented node whose pod was left on its old GPUs fails the check; the backend
# moves the pod to the new cards and recreates it within ~30 s, so the wave (or a provider's
# express recheck) checks it once more after this wait (12 Nov: the express recheck could not run beside the wave's claim, and the node
# waited ~19 min for the next wave's publish).
POD_GPUS_GONE_RERUN_DELAY_SECONDS = 60
# A rerun starts only with at least this much of the miner's job budget left.
POD_GPUS_GONE_RERUN_MIN_SECONDS = 240


def _pod_left_on_old_gpus(result) -> bool:
    """The result failed because a rented pod still runs on GPUs the node no longer has, or its container could not
    be read right after the node's GPUs changed (DAH-6546: the backend is often recreating it then)."""
    if not isinstance(result, JobResult) or result.is_successful:
        return False
    event = result.validation_event
    if event is not None and event.reason_code == "GPU_LOST_POD_UNREAD":
        return True
    return any(
        error.get("reason_code") == "GPU_LOST"
        and "pod_gpus_gone" in ((error.get("what_we_saw") or {}).get("faults") or [])
        for error in result.availability_errors or []
    )


async def _gocryptfs_mount_is_live(ssh_client, container_name: str, plaintext_path: str) -> bool:
    # same test as the executor's workspace.py: the rental PID's mountinfo has a fuse.gocryptfs at the path
    container_q = shlex.quote(container_name)
    result = await ssh_client.run(
        f"cat /proc/$(docker inspect -f '{{{{.State.Pid}}}}' {container_q})/mountinfo", check=True
    )
    for line in (result.stdout or "").splitlines():
        fields = line.split()
        if "-" not in fields or len(fields) < 10:
            continue
        separator = fields.index("-")
        if fields[4] == plaintext_path and fields[separator + 1] == "fuse.gocryptfs":
            # a dead gocryptfs daemon keeps its mountinfo entry; the path's own ENOTCONN tells it
            stat = await ssh_client.run(
                f"docker exec {container_q} stat -c %i {shlex.quote(plaintext_path)}", timeout=30
            )
            return "Transport endpoint is not connected" not in f"{stat.stdout or ''}{stat.stderr or ''}"
    return False


async def _remount_dropped_gocryptfs(ssh_client, payload: BackupContainerRequest, docker_service: DockerService) -> None:
    # DAH-5047: a RUNNING pod's plaintext mount can drop; remount it (never init) so the backup reads real data.
    # Best effort: any failure is logged and the backup launches anyway, the executor reports its usual error.
    extra = {"pod_id": payload.pod_id, "container_name": payload.container_name}
    try:
        if await _gocryptfs_mount_is_live(ssh_client, payload.container_name, payload.source_volume_path):
            return
        logger.warning(_m("DAH-5047: gocryptfs mount down before backup, remounting", extra=get_extra_info(extra)))
        # source_volume is the encrypted volume the executor checks at /lium-cipher
        await docker_service.setup_encrypted_local_volume(
            ssh_client=ssh_client,
            container_name=payload.container_name,
            plaintext_path=payload.source_volume_path,
            volume_name=payload.source_volume,
            pod_id=payload.pod_id,
            log_tag=f"backup_container_{payload.pod_id}",
            log_extra=extra,
            allow_init=False,
        )
    except Exception as error:
        logger.error(
            _m("DAH-5047: pre-backup gocryptfs check/remount failed", extra=get_extra_info({**extra, "error": str(error)}))
        )



class NodeHeldByLane(Exception):
    """The wave or the express lane is driving this node right now."""

    def __init__(self, executor_id: str, lane: str):
        super().__init__(executor_id)
        self.lane = lane


class NodeSshRefused(Exception):
    """The miner did not install the key on the asked node."""


class NodeSshKeyNotRemoved(Exception):
    """The miner did not confirm removing the key the connection was opened with."""


@dataclass(frozen=True)
class NodeSshConnection:
    connection: asyncssh.SSHClientConnection
    key_exchange_ms: int
    ssh_connect_ms: int
    observed_registration: dict | None = None

def _miner_base_url(address: str | None, port: int | str | None) -> str:
    """http://host:port of a miner's axon, with an IPv6 address bracketed (a bare one makes an unparsable URL)."""
    host = f"[{address.strip('[]')}]" if address and ":" in address else address
    return f"http://{host}:{port}"


class MinerService:
    def __init__(
        self,
        ssh_service: Annotated[SSHService, Depends(SSHService)],
        task_service: Annotated[TaskService, Depends(TaskService)],
        redis_service: Annotated[RedisService, Depends(RedisService)],
        attestation_service: Annotated[AttestationService, Depends(AttestationService)],
    ):
        self.ssh_service = ssh_service
        self.task_service = task_service
        self.redis_service = redis_service
        self.attestation_service = attestation_service
        # DAH-2958: executor uuid -> CYCLE_LANE | EXPRESS_LANE while its pipeline is running, then
        # CYCLE_DONE until the cycle's publish is recorded. The wave and the express lane run in
        # this one process, so a plain dict is the whole coordination: each lane skips what the
        # other holds.
        self.in_flight: dict[str, str] = {}
        self.wave_block_sample: tuple[int, float] | None = None
        self.fastest_observed_block_seconds: float | None = None
        self.next_wave_estimate: float | None = None
        # miner hotkey -> job_batch_id of the wave that has not received that miner's executor
        # list yet. The express lane publishes under the cycle's job_batch_id; it waits for the
        # wave's list of the node's miner, or the wave could verify and publish the node again
        # under the same id once the lane let go of it.
        self.miners_awaiting_wave_list: dict[str, str] = {}
        # The express lane's queue (its live _pending map): new executors it will verify within
        # minutes. The wave leaves them to it too, not only the ones it is running: in the wave a
        # new node waits its turn and runs the full check, 7-15 min to listed (DAH-5601).
        self.express_queued: Container[str] = frozenset()
        # per miner hotkey, the rented executor uuids it left out of its previous answer (one-cycle grace: a
        # single miss is mostly a key upload that missed the miner's 10 s window, so the row starts at the second).
        # shortcut: in memory, so a restart costs one extra cycle before a real outage is reported.
        self.rented_missed_last_cycle: dict[str, set[str]] = {}
        # executor uuid -> GPU UUIDs of the spec this process last published for it (empty after a restart)
        self.published_gpu_uuids: dict[str, set[str]] = {}
        # executor uuid (lower case) -> the job_batch_id the express lane last published it under. That cycle has no
        # result of its own for the node, and its observations-only EXECUTOR_RESULT_MISSING would replace the lane's.
        self.express_published: dict[str, str] = {}
        # the same uuid -> the miner hotkey that pass was for: two miners can report one uuid (review 4565706519)
        self.express_published_miner: dict[str, str] = {}
        # the same uuid -> time.monotonic() of that pass: a miner-answer row of the wave built before it is stale
        self.express_passed_at: dict[str, float] = {}
        # DAH-5635: the running cycle's outage share for publish_unreachable_early; None = publish nothing early
        self.outage_tally: RunningOutageTally | None = None
        # DAH-5635: (miner hotkey, executor uuid) -> the availability errors this process's last cycle publish sent for
        # it; two miners can report one uuid, and the backend tells their nodes apart by hotkey (review 4491025362)
        self.cycle_published_availability: dict[tuple[str, str], list[dict]] = {}

    def observe_next_wave_block(self, current_block: int, due_block: int, observed_at: float) -> None:
        # Use the copy's own block clock; its block rate differs from the production chain.
        self.next_wave_estimate = None
        previous = self.wave_block_sample
        if previous and current_block == previous[0]:
            return
        self.wave_block_sample = (current_block, observed_at)
        if previous is None or current_block < previous[0] or observed_at <= previous[1]:
            self.fastest_observed_block_seconds = None
            return
        seconds_per_block = (observed_at - previous[1]) / (current_block - previous[0])
        if self.fastest_observed_block_seconds is None or seconds_per_block < self.fastest_observed_block_seconds:
            self.fastest_observed_block_seconds = seconds_per_block
        if due_block > current_block:
            self.next_wave_estimate = observed_at + (due_block - current_block) * self.fastest_observed_block_seconds

    def start_awaiting_wave_lists(self, job_batch_id: str, miner_hotkeys: list[str]) -> None:
        """Validator.sync(), in the same step that publishes the cycle's inputs to the lane."""
        self.miners_awaiting_wave_list = {hotkey: job_batch_id for hotkey in miner_hotkeys}

    def _stop_awaiting_wave_list(self, payload: MinerJobRequestPayload) -> None:
        """The wave has this miner's list, or its request ended without one. An older wave's
        request that outlived its cycle leaves the current wave's entry alone."""
        if self.miners_awaiting_wave_list.get(payload.miner_hotkey) == payload.job_batch_id:
            del self.miners_awaiting_wave_list[payload.miner_hotkey]

    def _claim_for_cycle(
        self,
        payload: MinerJobRequestPayload,
        executors: list[ExecutorSSHInfo],
        default_extra: dict,
    ) -> list[ExecutorSSHInfo]:
        """The wave takes every executor the miner returned, minus those the express lane is
        verifying or has queued, so a new node's hardware tests never run twice concurrently
        (DAH-2958). The lane holds only executors registered after the first cycle since start
        that no cycle has published yet, so a long-known executor's scoring is untouched.

        An executor uuid the miner lists more than once is kept once (its first entry): each entry
        starts its own pipeline, and a repeat would be validated, and counted in its idle tier,
        twice in one cycle.
        """
        self._stop_awaiting_wave_list(payload)
        executors = self._first_entry_per_uuid(executors, default_extra)
        claimed: list[ExecutorSSHInfo] = []
        skipped_owners = {}
        for executor in executors:
            if (
                self.in_flight.get(executor.uuid) in (EXPRESS_LANE, SCHEDULER_LANE)
                or executor.uuid in self.express_queued
            ):
                if settings.VALIDATION_COMPARISON_ENABLED:
                    skipped_owners[executor.uuid] = {
                        "in_flight": self.in_flight.get(executor.uuid), "express_queued": executor.uuid in self.express_queued,
                    }
                logger.info(
                    _m(
                        "Executor already owned by another lane this cycle",
                        extra=get_extra_info({**default_extra, "executor_uuid": executor.uuid}),
                    ),
                )
                continue
            self.in_flight[executor.uuid] = CYCLE_LANE
            claimed.append(executor)
        if settings.VALIDATION_COMPARISON_ENABLED and wave_attempt_id.get() is not None:
            queue_observation("wave_due_registrations", {
                "attempt_id": wave_attempt_id.get(), "miner_hotkey": payload.miner_hotkey,
                "listed": [executor.uuid for executor in executors], "claimed": [executor.uuid for executor in claimed],
                "skipped_owners": skipped_owners,
            })
        return claimed

    @staticmethod
    def _first_entry_per_uuid(
        executors: list[ExecutorSSHInfo], default_extra: dict
    ) -> list[ExecutorSSHInfo]:
        unique: dict[str, ExecutorSSHInfo] = {}
        repeats: dict[str, int] = {}
        for executor in executors:
            if executor.uuid in unique:
                repeats[executor.uuid] = repeats.get(executor.uuid, 0) + 1
                continue
            unique[executor.uuid] = executor
        for executor_uuid, dropped in repeats.items():
            logger.warning(
                _m(
                    "Executor listed twice by miner; scored once",
                    extra=get_extra_info(
                        {
                            **default_extra,
                            "executor_uuid": executor_uuid,
                            "listed_count": dropped + 1,
                            "dropped_count": dropped,
                        }
                    ),
                ),
            )
        return list(unique.values())

    def _only_requested(
        self, executors: list[ExecutorSSHInfo], executor_id: str, default_extra: dict
    ) -> list[ExecutorSSHInfo]:
        """The express lane asked the miner for one executor; run the pipeline on that one only.
        A miner that answers with more (an old miner ignoring the filter, or a misbehaving one)
        would otherwise get every extra executor verified here, concurrently with the wave that
        holds its claim, and the extra results are discarded by the caller anyway (DAH-2958).
        Repeats of the requested uuid are dropped too: each entry would start its own pipeline."""
        requested = [executor for executor in executors if executor.uuid == executor_id]
        if len(requested) != len(executors):
            logger.warning(
                _m(
                    "Miner returned executors the express lane did not ask for; ignoring them",
                    extra=get_extra_info(
                        {
                            **default_extra,
                            "executor_uuid": executor_id,
                            "ignored": [e.uuid for e in executors if e.uuid != executor_id],
                        }
                    ),
                )
            )
        return self._first_entry_per_uuid(requested, default_extra)

    async def _rerun_pods_left_on_old_gpus(
        self,
        payload: MinerJobRequestPayload,
        executors: list[ExecutorSSHInfo],
        raw_results: list,
        run,
        job_started_at: float,
        default_extra: dict,
        publish_early: bool = True,
        job_timeout: float | None = None,
    ) -> None:
        """DAH-6137: check once more, in place in ``raw_results``, each node whose pod was left on
        its old GPUs, once the backend has had time to recreate the pod on the new cards, and
        (a wave only: an express run publishes its own result next) publish a pass at once
        (spec-only, as publish_gpu_set_changes; the cycle's publish carries the same result).
        Kept to the miner's job budget; a rerun with no result (an error or a timeout) keeps the first."""
        stranded = [i for i, result in enumerate(raw_results) if _pod_left_on_old_gpus(result)]
        if not stranded:
            return
        budget = (
            (job_timeout or settings.JOB_TIME_OUT)
            - CYCLE_JOB_WAIT_SECONDS
            - PROBE_TAIL_MARGIN_SECONDS
            - (time.monotonic() - job_started_at)
            - POD_GPUS_GONE_RERUN_DELAY_SECONDS
        )
        extra = {**default_extra, "executor_uuids": [str(executors[i].uuid) for i in stranded]}
        if budget < POD_GPUS_GONE_RERUN_MIN_SECONDS:
            logger.info(_m("Pod left on old GPUs: no time to check again", extra=get_extra_info(extra)))
            return
        await asyncio.sleep(POD_GPUS_GONE_RERUN_DELAY_SECONDS)
        timeout = min(settings.JOB_TIME_OUT - 120, budget)
        reruns = await asyncio.gather(
            *(run(executors[i], timeout) for i in stranded), return_exceptions=True
        )
        for i, rerun in zip(stranded, reruns):
            # DAH-6546: a rerun that ran its checks is the latest verdict, failed or not; a pod still on the old GPUs
            # fails it with its own pod_gpus_gone event, and its rented-GPU drop report moves the pod as the first run's
            # did. An errored run (create_task's log_status "error") has no verdict, nor has one whose SSH session died
            # (its later checks never ran, review 4602277079), nor has one whose login uid could not be read (it ran no
            # check): the first stands.
            if (
                isinstance(rerun, JobResult)
                and rerun.log_status != "error"
                and rerun.failure_reason_code != TenantEnforcementMessages.EXECUTOR_TRANSPORT_UNREACHABLE.reason
            ):
                raw_results[i] = rerun
        passed = [r for r in reruns if isinstance(r, JobResult) and r.is_successful]
        logger.info(
            _m(
                "Pod left on old GPUs: checked again",
                extra=get_extra_info({**extra, "passed": [str(r.executor_info.uuid) for r in passed]}),
            )
        )
        if not passed or not publish_early:
            return
        try:
            await self.publish_machine_specs(
                passed, payload.miner_hotkey, payload.miner_coldkey, is_whole_miner_batch=False
            )
        except Exception as exc:
            # never costs the miner its wave: the cycle still publishes the node
            logger.error(
                _m(
                    "Pod left on old GPUs: early publish failed",
                    extra=get_extra_info({**extra, "error": str(exc)}),
                )
            )

    def _release_cycle_claims(self, executors: list[ExecutorSSHInfo]) -> None:
        """The wave is done with these executors; they stay in in_flight as CYCLE_DONE until the
        cycle has seeded the validated set (forget_cycle_done), so the lane keeps skipping them."""
        for executor in executors:
            if self.in_flight.get(executor.uuid) == CYCLE_LANE:
                self.in_flight[executor.uuid] = CYCLE_DONE

    def forget_cycle_done(self) -> None:
        """Called by the cycle right after it recorded its published executors as validated."""
        for executor_id in [e for e, lane in self.in_flight.items() if lane == CYCLE_DONE]:
            del self.in_flight[executor_id]

    async def publish_new_executors_at_pass(self, job: dict | None) -> None:
        """A wave result that passed, for an executor no cycle has published yet, is published as
        soon as its miner answers, spec-only like the express lane's (no scored_at): at the cycle's
        end it waited for the slowest miner in the fleet, 9-14 min (a node verified at 17:51 was
        listed at 18:03). The cycle still scores and publishes it as today. Never fails the wave."""
        if not job:
            return
        try:
            validated = await self.redis_service.get_validated_executors()
            if not validated:
                # cold set (fresh box or Redis wipe): every executor would look new; the cycle publishes
                return
            new = [
                result
                for result in job.get("results", [])
                if result.is_successful
                and not result.is_rented
                and result.executor_info.uuid not in validated
            ]
            if not new:
                return
            await self.publish_machine_specs(
                new, job["miner_hotkey"], job["miner_coldkey"], is_whole_miner_batch=False
            )
            logger.info(
                _m(
                    "[sync] New executors published at pass, ahead of the cycle",
                    extra=get_extra_info(
                        {
                            "miner_hotkey": job["miner_hotkey"],
                            "executor_uuids": [r.executor_info.uuid for r in new],
                        }
                    ),
                )
            )
        except Exception as exc:
            logger.warning(
                _m(
                    "[sync] Could not publish new executors at pass; the cycle publishes them",
                    extra=get_extra_info({"error": str(exc)}),
                )
            )

    @staticmethod
    def _normalize_public_key(public_key: bytes | str) -> str:
        return public_key.decode("utf-8") if isinstance(public_key, bytes) else public_key

    def _sign_validator_pubkey(
        self,
        keypair: bittensor.Keypair,
        public_key: bytes | str,
        nonce: str | None = None,
        miner_hotkey: str | None = None,
    ) -> str:
        """Sign the canonical SSH-pubkey blob (see datura.ssh_pubkey_signing_blob).

        Without a nonce this is the legacy signature over the bare public key.
        When an attestation nonce rides the request it MUST be passed here so it
        is covered by the signature — otherwise the executor rejects the request.
        """
        pubkey = self._normalize_public_key(public_key)
        return f"0x{keypair.sign(ssh_pubkey_signing_blob(pubkey, nonce, miner_hotkey)).hex()}"

    def _sign_validator_removal(self, keypair: bittensor.Keypair, public_key: bytes | str) -> str:
        """Sign the removal message (datura.ssh_pubkey_removal_blob), which no upload accepts."""
        return f"0x{keypair.sign(ssh_pubkey_removal_blob(self._normalize_public_key(public_key))).hex()}"

    def _owner_hotkey_signatures(
        self, keypair: bittensor.Keypair, public_key: bytes | str, nonce: str | None, miner_hotkey: str
    ) -> dict[str, str] | None:
        """DAH-6740: the miner-bound signature for each other hotkey of the listing owner, None when there is none."""
        hotkeys = portal_owner_hotkeys(miner_hotkey)
        if not hotkeys:
            return None
        return {h: self._sign_validator_pubkey(keypair, public_key, nonce=nonce, miner_hotkey=h) for h in sorted(hotkeys)}

    @for_payload_miner
    async def request_job_to_miner(
        self,
        payload: MinerJobRequestPayload,
        encrypted_files: MinerJobEnryptedFiles,
        rented_data: RentedExecutorsResponse,
        default_docker_image_digests: dict[str, str],
        executor_image_snapshot: ExpectedImageSnapshot | None = None,
        executor_id: str | None = None,
        first_pass: bool = False,
        job_timeout: float | None = None,
        hold_rollout_resets: bool = False,
    ):
        """See _route_job_to_miner. A wave request that ends before the miner's list arrived
        (unreachable, refused, timed out) settles its miners_awaiting_wave_list entry too."""
        try:
            job = await self._route_job_to_miner(
                payload,
                encrypted_files,
                rented_data,
                default_docker_image_digests,
                executor_image_snapshot,
                executor_id=executor_id,
                first_pass=first_pass,
                job_timeout=job_timeout,
                hold_rollout_resets=hold_rollout_resets,
            )
            if executor_id is None:
                await self.publish_gpu_set_changes(job)
            return job
        finally:
            if executor_id is None:
                self._stop_awaiting_wave_list(payload)

    async def _route_job_to_miner(
        self,
        payload: MinerJobRequestPayload,
        encrypted_files: MinerJobEnryptedFiles,
        rented_data: RentedExecutorsResponse,
        default_docker_image_digests: dict[str, str],
        executor_image_snapshot: ExpectedImageSnapshot | None = None,
        executor_id: str | None = None,
        first_pass: bool = False,
        job_timeout: float | None = None,
        hold_rollout_resets: bool = False,
    ):
        """Request job to miner over the miner's REST API.

        executor_id (DAH-2958): None asks the miner for every executor it has for this validator
        (the cycle); a uuid asks for that one executor only (the express lane) — the miner already
        filters register_pubkey on it, exactly as it does for the rental key-submit.
        first_pass (DAH-3011): this is the executor's first, unscored verification; handed to
        TaskService.create_task, where it shrinks the probes. The cycle never sets it.
        job_timeout: the caller's own timeout around this call when shorter than JOB_TIME_OUT (an express recheck's
        deadline); the pod-left-on-old-GPUs rerun must finish inside it.
        hold_rollout_resets (DAH-6951): set by the cycle's wave only; handed to TaskService.create_task.
        """
        logger.info(
            _m(
                "Routing request_job_to_miner to REST API",
                extra=get_extra_info({
                    "miner_hotkey": payload.miner_hotkey,
                }),
            ),
        )
        return await self._request_job_to_miner(
            payload,
            encrypted_files,
            rented_data,
            default_docker_image_digests,
            executor_image_snapshot,
            executor_id=executor_id,
            first_pass=first_pass,
            job_timeout=job_timeout,
            hold_rollout_resets=hold_rollout_resets,
        )

    def _filter_task_results(
        self,
        executors: list[ExecutorSSHInfo],
        raw_results: list,
        default_extra: dict,
    ) -> list[JobResult]:
        # keep successful JobResults; log every executor whose task ended in an
        # exception/timeout/empty result instead of silently dropping it (DAH-2365)
        results: list[JobResult] = []
        for executor_info, result in zip(executors, raw_results):
            if result and not isinstance(result, BaseException):
                results.append(result)
                continue
            if result is None:
                error_type = None
                error = "empty result"
            else:
                error_type = type(result).__name__
                # str(TimeoutError()) is "", so fall back to the type name to avoid an empty error
                error = str(result) or error_type
            logger.warning(
                _m(
                    "Executor task dropped without result",
                    extra=get_extra_info(
                        {
                            **default_extra,
                            "executor_uuid": str(executor_info.uuid),
                            "executor_ip_address": executor_info.address,
                            "error_type": error_type,
                            "error": error,
                        }
                    ),
                ),
            )
        return results

    def _iter_manual_rental_candidates(
        self,
        payload: MinerJobRequestPayload,
        rented_data: RentedExecutorsResponse | None,
    ):
        """Yield (executor_uuid, info, rented_executor) for this miner's force-passable rentals.

        Shared by the cheap `_has_manual_rental_executors` probe and the actual synthesis so the
        two can never disagree about which executors qualify.
        """
        if not rented_data or not rented_data.manual_rental_executors:
            return

        for executor_uuid, info in rented_data.manual_rental_executors.items():
            executor_uuid = str(executor_uuid)

            rented_executor = rented_data.executors.get(executor_uuid)
            if not rented_executor:
                # Flagged by the backend but not listed as rented (e.g. the pod is DELETING, which
                # get_rented_pods_with_ports excludes). Without an address there is nothing to build.
                continue
            if rented_executor.miner_hotkey != payload.miner_hotkey:
                # Belongs to a different miner's job request.
                continue
            if info.gpu_model not in BASE_GPU_MAP:
                # A real result can never reach the incentive layer with an unknown model --
                # GpuModelValidCheck is fatal and halts the pipeline first. A synthetic one skips
                # the whole pipeline, so it has to make that check itself: RentalPriceIncentive's
                # get_base_model_for_gpu does a raising BASE_GPU_MAP[...] subscript, and it is
                # called from calculate_mining_scores, which has no per-result try/except. An
                # unknown model (e.g. a SKU retired from the map since the rental was created)
                # would therefore abort weight-setting for EVERY miner on the subnet this cycle.
                # Dropping the entry costs this one node its emission; raising costs everyone's.
                logger.warning(
                    _m(
                        "Manual rental executor has a GPU model that is not in BASE_GPU_MAP; "
                        "skipping its forced pass to protect this cycle's weight calculation",
                        extra=get_extra_info({
                            "job_batch_id": payload.job_batch_id,
                            "miner_hotkey": payload.miner_hotkey,
                            "executor_uuid": executor_uuid,
                            "gpu_model": info.gpu_model,
                        }),
                    ),
                )
                continue

            yield executor_uuid, info, rented_executor

    def _has_manual_rental_executors(
        self,
        payload: MinerJobRequestPayload,
        rented_data: RentedExecutorsResponse | None,
    ) -> bool:
        """Whether this miner has any force-passable manual rental, without building anything.

        Used to decide whether a zero-executor AcceptSSHKeyRequest is a genuine miner failure or
        the expected shape when every executor has been handed to a renter.
        """
        return any(self._iter_manual_rental_candidates(payload, rented_data))

    def _build_manual_rental_results(
        self,
        payload: MinerJobRequestPayload,
        rented_data: RentedExecutorsResponse | None,
        existing: list[JobResult],
    ) -> list[JobResult]:
        """Synthesise forced-pass results for this miner's special manual (bare-metal) rentals.

        A manually-rented node is handed to the renter at root level and the platform stops
        provisioning it, so the miner can no longer install our SSH key on it. The miner silently
        drops such an executor from AcceptSSHKeyRequest (it filters on a successful pubkey upload),
        which means TaskService.create_task never runs for it and it would score 0. The forced pass
        therefore has to be synthesised out here, from the backend's list, rather than short-circuited
        inside per-executor validation.

        The node is never contacted: score, gpu_model and gpu_count come entirely from the backend.

        `spec` is deliberately left None. The backend skips its whole executor upsert on a null spec,
        which is what we want -- a synthesised spec that validated but disagreed with the stored row
        would flip the executor inactive and take billing down with it.
        """
        already_scored = {str(result.executor_info.uuid) for result in existing}
        results: list[JobResult] = []

        for executor_uuid, info, rented_executor in self._iter_manual_rental_candidates(
            payload, rented_data
        ):
            if executor_uuid in already_scored:
                # The node answered after all. A real result always beats a synthesised one.
                continue

            try:
                executor_port = int(rented_executor.executor_ip_port)
            except (TypeError, ValueError):
                executor_port = 0

            executor_info = ExecutorSSHInfo(
                uuid=executor_uuid,
                address=rented_executor.executor_ip_address,
                port=executor_port,
                # No SSH is attempted for a manual rental; these exist only to satisfy the model.
                ssh_username="",
                ssh_port=0,
                python_path="",
                root_dir="",
            )

            # Read the incentive-layer gates off rented_data exactly as ResultHandler does, rather
            # than hardcoding them: forcing score=1.0 buys a place in the mining pool, it does not
            # exempt the node from spot-tier or Discord exclusions.
            pay_flags = rental_pay_flags(rented_data, executor_uuid)
            is_in_maintenance = executor_uuid in (rented_data.maintenance_executor_ids or [])
            discord_connected_ids = rented_data.provider_discord_connected_executor_ids
            provider_discord_connected = (
                True if discord_connected_ids is None else executor_uuid in discord_connected_ids
            )

            log_text = _m(
                MANUAL_RENTAL_FORCED_PASS_EVENT,
                extra=get_extra_info({
                    "job_batch_id": payload.job_batch_id,
                    "miner_hotkey": payload.miner_hotkey,
                    "executor_uuid": executor_uuid,
                    "executor_ip_address": rented_executor.executor_ip_address,
                    "gpu_model": info.gpu_model,
                    "gpu_count": info.gpu_count,
                    "reason": "special_manual_rental",
                }),
            ).to_full_string()

            results.append(
                JobResult(
                    spec=None,
                    executor_info=executor_info,
                    score=1.0,
                    job_score=1.0,
                    job_batch_id=payload.job_batch_id,
                    log_status="success",
                    log_text=log_text,
                    gpu_model=info.gpu_model,
                    gpu_count=info.gpu_count,
                    # Rented exempts the minimum-driver gate, which we cannot measure here.
                    is_rented=True,
                    # Not measurable without the node; a false reading would silently cut the score.
                    sysbox_runtime=True,
                    is_spot=pay_flags["is_spot"],
                    is_on_spot_pay_list=pay_flags["is_on_spot_pay_list"],
                    is_flex=pay_flags["is_flex"],
                    provider_discord_connected=provider_discord_connected,
                    is_in_maintenance=is_in_maintenance,
                )
            )

        if results:
            logger.info(
                _m(
                    "Forced pass for special manual rentals",
                    extra=get_extra_info({
                        "job_batch_id": payload.job_batch_id,
                        "miner_hotkey": payload.miner_hotkey,
                        "executors": len(results),
                        "executor_uuids": [str(r.executor_info.uuid) for r in results],
                    }),
                ),
            )

        return results

    def _missing_rented(
        self,
        payload: MinerJobRequestPayload,
        rented_data: RentedExecutorsResponse | None,
        miner_returned_executors: list[ExecutorSSHInfo],
        executor_id: str | None,
    ) -> Iterator[tuple[str, RentedExecutor]]:
        """Yield (executor_uuid, rented_executor) for this miner's rented executors missing from
        ``miner_returned_executors`` (DAH-3558). Shared by the cheap
        ``_has_not_listed_rented_executors`` probe and ``_build_not_listed_rented_results`` so the
        two never disagree.

        Only the cycle's whole-miner request (``executor_id`` None) reports: the express lane and
        the rental key-submit ask for one executor and keep their own retry when the miner does
        not return it (DAH-2958). The rented list is the backend's, subnet-wide, with no validator
        assignment on it; like the manual-rental synthesis this assumes the one-validator
        deployment prod runs (every ``miner_executor.validator_hotkey`` row is ours) — a second
        validator would need the portal's assignment here.
        """
        if not rented_data or executor_id is not None:
            return

        miner_returned_ids = {str(executor.uuid).lower() for executor in miner_returned_executors}
        manual_rental_ids = {
            str(uuid).lower() for uuid in (rented_data.manual_rental_executors or {})
        }

        for raw_uuid, rented_executor in rented_data.executors.items():
            executor_uuid = str(raw_uuid).lower()
            if rented_executor.miner_hotkey != payload.miner_hotkey:
                continue
            if executor_uuid in miner_returned_ids or executor_uuid in manual_rental_ids:
                continue
            yield executor_uuid, rented_executor

    def _not_listed_rented_to_report(
        self,
        payload: MinerJobRequestPayload,
        rented_data: RentedExecutorsResponse | None,
        miner_returned_executors: list[ExecutorSSHInfo],
        executor_id: str | None,
    ) -> Iterator[tuple[str, RentedExecutor]]:
        """The missing rented executors that get a row: only those the miner also left out of its previous
        answer (one-cycle grace)."""
        for executor_uuid, rented_executor in self._missing_rented(
            payload, rented_data, miner_returned_executors, executor_id
        ):
            if executor_uuid not in self.rented_missed_last_cycle.get(payload.miner_hotkey, ()):
                continue
            yield executor_uuid, rented_executor

    def _has_not_listed_rented_executors(
        self,
        payload: MinerJobRequestPayload,
        rented_data: RentedExecutorsResponse | None,
        miner_returned_executors: list[ExecutorSSHInfo],
        executor_id: str | None,
    ) -> bool:
        """Whether an empty answer from the miner still has rented executors to report (DAH-3558).

        A miner whose only executors are rented and down answers with zero executors; that used to
        end as one miner-level failure row and nothing about the nodes.
        """
        # the raw list, not the graced one: a first miss must still reach the build, which records it
        return any(
            self._missing_rented(
                payload, rented_data, miner_returned_executors, executor_id
            )
        )

    def _build_not_listed_rented_results(
        self,
        payload: MinerJobRequestPayload,
        rented_data: RentedExecutorsResponse | None,
        miner_returned_executors: list[ExecutorSSHInfo],
        executor_id: str | None,
    ) -> list[JobResult]:
        """One failed result per rented executor of this miner that its answer left out (DAH-3558).

        A node the miner does not put in ``AcceptSSHKeyRequest.executors`` gets no pipeline, and
        the wave writes nothing about it: no report row, no availability error. The backend's
        staleness sweep (EXECUTOR_INACTIVE_MID_RENTAL, lium-platform penalty_trigger.py) reads the
        row as the silence it replaces: ``stale_window_penalises`` drops this code before it
        decides (lium-platform#509, the on-switch prerequisite), so a stale window's verdict is
        what it was before the row existed. Why the miner
        left the node out is not known here (providers run their own miner versions), so the row
        says only that the miner did not return it.

        ``miner_returned_executors`` is the miner's answer before any lane filtering: an executor
        the express lane holds was still returned by the miner, and every real result is for a
        returned executor, so a uuid gets one row at most. Manual rentals are skipped — the miner
        cannot install a key on a node handed to the renter at root, and
        ``_build_manual_rental_results`` synthesises their pass. The node is never contacted;
        address and port come from the backend's rented list. Flag off: [].
        """
        results = [
            self._not_listed_rented_job_result(payload, executor_uuid, rented_executor)
            for executor_uuid, rented_executor in self._not_listed_rented_to_report(
                payload, rented_data, miner_returned_executors, executor_id
            )
        ]
        if rented_data and executor_id is None:
            # this miner's misses replace its previous ones: a node it returned, or whose rental ended, drops out
            self.rented_missed_last_cycle[payload.miner_hotkey] = {
                executor_uuid
                for executor_uuid, _ in self._missing_rented(
                    payload, rented_data, miner_returned_executors, executor_id
                )
            }
        if results:
            logger.info(
                _m(
                    "Rented executors missing from the miner's answer reported",
                    extra=get_extra_info({
                        "job_batch_id": payload.job_batch_id,
                        "miner_hotkey": payload.miner_hotkey,
                        "executor_uuids": [result.executor_info.uuid for result in results],
                        "count": len(results),
                    }),
                ),
            )
        return results

    def _not_listed_rented_job_result(
        self, payload: MinerJobRequestPayload, executor_uuid: str, rented_executor: RentedExecutor
    ) -> JobResult:
        """The failed result for one rented executor the miner did not return (DAH-3558): the
        event, its log line and the ``JobResult`` the cycle stores."""
        try:
            executor_port = int(rented_executor.executor_ip_port)
        except (TypeError, ValueError):
            executor_port = 0

        event = build_rented_executor_not_listed_event(
            executor_uuid=executor_uuid,
            host=rented_executor.executor_ip_address,
            port=executor_port,
            miner_hotkey=payload.miner_hotkey,
        )
        log_text = _m(
            event.event,
            extra=get_extra_info({
                **event.model_dump(mode="json"),
                "job_batch_id": payload.job_batch_id,
                "miner_hotkey": payload.miner_hotkey,
                "executor_uuid": executor_uuid,
                "executor_ip_address": rented_executor.executor_ip_address,
                "executor_port": executor_port,
                "rented_pods": [pod.pod_id for pod in rented_executor.pods],
            }),
        )
        logger.warning(log_text)
        return JobResult(
            spec=None,
            executor_info=ExecutorSSHInfo(
                uuid=executor_uuid,
                address=rented_executor.executor_ip_address,
                port=executor_port,
                # The miner never handed over SSH details; these only satisfy the model.
                ssh_username="",
                ssh_port=0,
                python_path="",
                root_dir="",
            ),
            score=0,
            job_score=0,
            collateral_deposited=False,
            job_batch_id=payload.job_batch_id,
            log_status="error",
            log_text=log_text.to_full_string(),
            validation_event=event,
            gpu_model=None,
            gpu_count=0,
            sysbox_runtime=False,
            is_rented=True,
            availability_errors=[
                error.model_dump(mode="json") for error in availability_errors([event])
            ],
            failure_reason_code=event.reason_code,
        )

    def _express_passed(self, executor_uuid: str, job_batch_id: str, miner_hotkey: str) -> bool:
        uuid = str(executor_uuid).lower()
        return (
            self.express_published.get(uuid) == job_batch_id and self.express_published_miner.get(uuid) == miner_hotkey
        )

    def _express_passed_after_miner_answer(self, result: JobResult, miner_hotkey: str) -> bool:
        """A row from the miner's answer (it could not reach the node, or left the rented node out) that the miner gave
        before an express pass of that node under the same cycle id and miner: the pass is newer and stands (DAH-6596)."""
        uuid = str(result.executor_info.uuid).lower()
        return (
            result.failure_reason_code in MINER_ANSWER_REASON_CODES
            and self._express_passed(uuid, result.job_batch_id, miner_hotkey)
            and self.express_passed_at.get(uuid, float("-inf")) > result.observed_at
        )

    def _build_unreachable_known_results(
        self,
        payload: MinerJobRequestPayload,
        rented_data: RentedExecutorsResponse | None,
        msg: AcceptSSHKeyRequest,
        executor_id: str | None,
        log: bool = True,
    ) -> list[JobResult]:
        """One failed result per unrented executor the miner knows and did not return.

        ``msg.known_executor_ids`` minus ``msg.executors`` is what the miner tried and could not
        reach (DAH-3338). Rented ones are left to ``_build_not_listed_rented_results``; only the
        cycle's whole-miner request reports, as there. A miner that predates the field sends None
        and gets nothing. Flag off: [].

        A miner that reached none of its nodes is down itself (its own network, a restart), not its
        nodes: that wave writes none of these rows, so one miner-side blip does not mark every node
        down (Pixel, 19 Oct). A node that answered with a refusal (``refused_executors``) was reached. Manual rentals are left out, as the miner cannot reach them anyway. The
        zero-executor wave then fails as before.
        """
        if (
            not settings.UNREACHABLE_EXECUTOR_REPORT_ENABLED
            or msg.known_executor_ids is None
            or executor_id is not None
        ):
            return []
        known = list(dict.fromkeys(str(uuid).lower() for uuid in msg.known_executor_ids))
        reached = {str(executor.uuid).lower() for executor in msg.executors}
        manual = {str(uuid).lower() for uuid in ((rented_data and rented_data.manual_rental_executors) or {})}
        reachable = set(known) - manual
        # a node that answered with a refusal was reached: the miner is up even when no node took the key
        refused = {str(uuid).lower(): str(text)[:200] for uuid, text in (msg.refused_executors or {}).items()}
        if reachable and not (reached | refused.keys()) & reachable:
            if log:
                logger.warning(
                    _m(
                        "Miner reached none of its known executors; no unreachable rows this wave",
                        extra=get_extra_info({
                            "job_batch_id": payload.job_batch_id,
                            "miner_hotkey": payload.miner_hotkey,
                            "known": len(reachable),
                        }),
                    )
                )
            return []
        # The express lane verified it under this cycle's id after the miner's list came in (a node back from a
        # reboot): that pass stands, or this stale row would hide the node until the next cycle.
        skip = reached | manual | {
            uuid for uuid in known if self._express_passed(uuid, payload.job_batch_id, payload.miner_hotkey)
        }
        if rented_data:
            skip |= {str(uuid).lower() for uuid in rented_data.executors}
        results = []
        for executor_uuid in known:
            if executor_uuid in skip:
                continue
            event = build_executor_unreachable_by_miner_event(
                executor_uuid=executor_uuid, miner_hotkey=payload.miner_hotkey, refusal=refused.get(executor_uuid)
            )
            log_text = _m(
                event.event,
                extra=get_extra_info({
                    **event.model_dump(mode="json"),
                    "job_batch_id": payload.job_batch_id,
                    "miner_hotkey": payload.miner_hotkey,
                    "executor_uuid": executor_uuid,
                }),
            )
            if log:
                logger.warning(log_text)
            results.append(
                JobResult(
                    spec=None,
                    executor_info=ExecutorSSHInfo(
                        uuid=executor_uuid,
                        # The miner sends only the id of a node it could not reach.
                        address="",
                        port=0,
                        ssh_username="",
                        ssh_port=0,
                        python_path="",
                        root_dir="",
                    ),
                    score=0,
                    job_score=0,
                    collateral_deposited=False,
                    job_batch_id=payload.job_batch_id,
                    log_status="error",
                    log_text=log_text.to_full_string(),
                    validation_event=event,
                    gpu_model=None,
                    gpu_count=0,
                    sysbox_runtime=False,
                    is_rented=False,
                    availability_errors=[
                        error.model_dump(mode="json") for error in availability_errors([event])
                    ],
                    failure_reason_code=event.reason_code,
                )
            )
        return results

    def _build_failed_job_result(self, payload: MinerJobRequestPayload, reason: str):
        executor_info = ExecutorSSHInfo(
            # Special uuid for failed miners
            uuid="11111111-1111-1111-1111-111111111111",
            address=payload.miner_address,
            port=payload.miner_port,
            ssh_username="unknown",
            ssh_port=0,
            python_path="",
            root_dir="",
        )

        job_result = JobResult(
            spec=None,
            executor_info=executor_info,
            score=0,
            job_score=0,
            collateral_deposited=False,
            job_batch_id=payload.job_batch_id,
            log_status="error",
            log_text=reason,
            gpu_model=None,
            gpu_count=0,
            sysbox_runtime=False,
        )

        return {
            "miner_hotkey": payload.miner_hotkey,
            "miner_coldkey": payload.miner_coldkey,
            "results": [job_result],
        }

    async def request_validation_cycle_now(self) -> None:
        """Ask the validator loop to start its cycle now, not at the next block window.

        The loop runs in another process, so the request crosses over Redis. Staging only --
        the caller gates on the environment.
        """
        await self.redis_service.request_forced_validation_cycle()
        logger.info(_m("Forced validation cycle requested", extra=get_extra_info({})))

    async def publish_gpu_set_changes(self, job: dict | None) -> None:
        """Publish at once a passed node that lost a GPU UUID since the spec last published for it.

        The backend rents the GPU UUIDs of the spec it has, and the cycle publishes only once every
        miner is done (up to ~15 min later); until then every rent of such a node fails the gpu_flags
        guard (a card back under a new UUID, 27 Oct). Spec-only like the express lane, scored_at None;
        the cycle's publish overwrites it. A UUID another of the miner's executors reports too waits for
        the cycle's duplicate pass.
        """
        try:
            if not job or not job.get("miner_coldkey"):
                return
            results: list[JobResult] = job.get("results") or []
            changed = []
            for result in results:
                published = self.published_gpu_uuids.get(str(result.executor_info.uuid).lower())
                current = set(_gpu_uuids(result))
                if not (published and current and result.is_successful) or published <= current:
                    continue
                elsewhere = {
                    uuid
                    for other in results
                    if other is not result and other.is_successful
                    for uuid in _gpu_uuids(other)
                }
                if not current & elsewhere:
                    changed.append(result)
            if not changed:
                return
            logger.info(
                _m(
                    "Publishing nodes whose GPU UUIDs changed ahead of the cycle",
                    extra=get_extra_info(
                        {
                            "miner_hotkey": job["miner_hotkey"],
                            "executor_uuids": [str(result.executor_info.uuid) for result in changed],
                        }
                    ),
                ),
            )
            await self.publish_machine_specs(
                changed, job["miner_hotkey"], job["miner_coldkey"], is_whole_miner_batch=False
            )
        except Exception as exc:
            # never costs the miner its cycle result: the cycle still publishes the node
            logger.error(
                _m("Early publish of changed GPU UUIDs failed", extra=get_extra_info({"error": str(exc)})),
                exc_info=True,
            )

    async def publish_unreachable_early(self, job: dict | None) -> None:
        """DAH-5635: publish an unrented node that failed with an availability error as soon as its
        miner answers, spec-only like publish_gpu_set_changes (scored_at None), so the backend hides
        it now and not after the slowest miner in the fleet (a node lost at 13:26 was hidden at 13:36
        and failed a rent meanwhile). ``outage_tally`` decides what may go (RunningOutageTally); the
        cycle's publish overwrites it. Never fails the wave."""
        tally = self.outage_tally
        if not job or tally is None:
            return
        try:
            early = tally.add(job.get("results") or [])
            # DAH-6951: a run whose verified-job reset is still held waits for the cycle end, which decides the reset
            # first: a reset Redis refuses withholds the run, so it must not have hidden the node already
            held = {id(h.result) for h in self.task_service.held_resets.get(tally.job_batch_id, [])}
            early = [result for result in early if id(result) not in held]
            if not early or not job.get("miner_coldkey"):
                return
            if await self._rollout_window_may_open(tally):
                # DAH-6951: held for the cycle end, which publishes these only if the rollout withhold lets them stand
                return
            # recorded before the publish: a node hidden by a partial publish must be re-listable too
            tally.published_early.update(str(result.executor_info.uuid) for result in early)
            await self.publish_machine_specs(
                early, job["miner_hotkey"], job["miner_coldkey"], is_whole_miner_batch=False, published_early=True
            )
            logger.info(
                _m(
                    "[sync] Unreachable nodes published ahead of the cycle",
                    extra=get_extra_info(
                        {
                            "miner_hotkey": job["miner_hotkey"],
                            "executor_uuids": [str(result.executor_info.uuid) for result in early],
                        }
                    ),
                )
            )
        except Exception as exc:
            # never costs the miner its cycle result: the cycle still publishes the node
            logger.error(
                _m("Early publish of unreachable nodes failed", extra=get_extra_info({"error": str(exc)})),
                exc_info=True,
            )

    @staticmethod
    async def _rollout_window_may_open(tally: RunningOutageTally) -> bool:
        """DAH-6951: True when this cycle's end may open an executor rollout window, which withholds an unreachable
        verdict: the registry digest moved since cycle start (a push mid-cycle). Nothing goes early then, as in a
        cycle that starts inside a window. Each early publish reads the registry itself, so a push after an earlier
        publish's read is still seen; a seen push holds for the rest of the cycle. A registry that cannot be read
        opens no window at the cycle end either (observe_executor_rollout keeps the window it had), so it holds
        nothing. No rollout_digest (no window can open this cycle, RolloutWindow.a_new_window_may_open): no read."""
        if tally.rollout_digest is None or tally.rollout_began:
            return tally.rollout_began
        # read for this publish: an earlier read cannot see a push that landed after it
        try:
            digest = normalize_sha256_digest(await fetch_executor_image_digest())
        except Exception:
            digest = None
        # monotonic: an older read finishing after a newer one never clears a push the newer one saw
        tally.rollout_began |= digest is not None and digest != tally.rollout_digest
        return tally.rollout_began

    async def publish_machine_specs(
        self,
        results: list[JobResult],
        miner_hotkey: str,
        miner_coldkey: str,
        *,
        is_whole_miner_batch: bool = True,
        remember_availability: bool = False,
        published_early: bool = False,
    ):
        """Publish machine specs to compute app connector process.

        `remember_availability` records a partial publish's full availability list (an express run) for the outage
        restore, as the whole batch's is. Any other partial publish with a finding forgets the recorded list: the
        backend merges it, so the copy is stale, and the restore then leaves the stored list alone (review
        4523252162). `published_early` is the early unreachable publish, the one the restore undoes: it keeps it.

        `is_whole_miner_batch` False leaves `batch_total` unset: the backend's delivery metrics
        (DAH-2792) take a miner's expected spec count from the first spec per (validator,
        job_batch_id, miner), so a spec that is not the miner's whole batch for that id must not
        set it.
        """
        default_extra = {
            "miner_hotkey": miner_hotkey,
        }
        # checked again here: an express pass can land after the wave built the row (review 4582945951)
        results = [result for result in results if not self._express_passed_after_miner_answer(result, miner_hotkey)]
        if not results:
            return

        if settings.DRY_RUN:
            logger.info(
                _m(
                    "DRY_RUN: Skipping publish_machine_specs to compute app",
                    extra=get_extra_info({**default_extra, "job_batch_id": results[0].job_batch_id, "results": len(results)}),
                ),
            )
            return

        logger.info(
            _m(
                "Publishing machine specs to compute app connector process",
                extra=get_extra_info({**default_extra, "job_batch_id": results[0].job_batch_id, "results": len(results)}),
            ),
        )
        batch_total = len(results) if is_whole_miner_batch else None
        for result in results:
            try:
                message = {
                    "specs": result.spec,
                    "miner_hotkey": miner_hotkey,
                    "miner_coldkey": miner_coldkey,
                    "executor_uuid": result.executor_info.uuid,
                    "executor_ip": result.executor_info.address,
                    "executor_port": result.executor_info.port,
                    "executor_ssh_port": result.executor_info.ssh_port,
                    "price_per_gpu": result.executor_info.price_per_gpu,
                    "ssh_host_key": (
                        result.executor_info.ssh_host_key if result.ssh_host_key_verified else None
                    ),
                    "score": result.score,
                    "synthetic_job_score": result.job_score,
                    "job_batch_id": result.job_batch_id,
                    "netuid": settings.BITTENSOR_NETUID,
                    "scored_at": result.scored_at.isoformat() if result.scored_at else None,
                    "incentive": result.incentive if result.incentive is not None else 0.0,
                    "incentive_rented": result.incentive_rented,
                    "incentive_idle": result.incentive_idle,
                    "incentive_source": result.incentive_source,
                    "node_state_at_cycle": result.node_state_at_cycle,
                    "incentive_formula_version": result.incentive_formula_version,
                    "incentive_formula_inputs": result.incentive_formula_inputs,
                    "log_status": result.log_status,
                    "log_text": result.full_log_text,
                    "validation_event": (
                        result.validation_event.model_dump(mode="json") if result.validation_event else None
                    ),
                    # [] means this cycle reported no catalogued zero-incentive reason.
                    "incentive_reasons": [
                        reason.model_dump(mode="json") for reason in result.zero_incentive_reasons
                    ],
                    "collateral_deposited": result.collateral_deposited,
                    "ssh_pub_keys": result.ssh_pub_keys,
                    "attestation_digest": result.attestation_digest,
                    "tee_type": result.tee_type,
                    "tdx_attestation_passed": result.tdx_attestation_passed,
                    "gpu_attestation_passed": result.gpu_attestation_passed,
                    "executor_image": result.executor_image_report,
                    "sent_at": time.time(),
                    "batch_total": batch_total,
                    "availability_errors": result.availability_errors,
                    # DAH-3338: None when the cycle observed no rented pod and reaped nothing.
                    # The spec carries at most the backend's bound; the rest of the list goes
                    # in PodStatesReport chunks below, or waits for the next cycle.
                    "pod_states": self._pod_states_capped_for_spec(result, default_extra),
                    # None when the cycle's probe saw no rented pod with an ssh_port on this node
                    "pod_ssh": (
                        [observation.model_dump(mode="json") for observation in result.pod_ssh]
                        if result.pod_ssh is not None
                        else None
                    ),
                    "host_runtime_fault": result.host_runtime_fault,
                    "rented_pod_faults": result.rented_pod_faults,
                    "rental_held_failures": [
                        event.model_dump(mode="json") for event in result.rental_held_failures
                    ],
                    "idle_checks_passed": result.idle_checks_passed,
                    "check_started_at": (
                        result.check_started_at.isoformat() if result.check_started_at else None
                    ),
                }
                receivers = await self.redis_service.publish(MACHINE_SPEC_CHANNEL, message)
                if settings.VALIDATION_COMPARISON_ENABLED and wave_attempt_id.get() is not None:
                    queue_observation("wave_message", {"attempt_id": wave_attempt_id.get(), "message": message})
            except Exception as e:
                logger.error(
                    _m(
                        f"Error publishing machine specs of {miner_hotkey} to compute app connector process",
                        extra=get_extra_info({**default_extra, "error": str(e)}),
                    ),
                    exc_info=True,
                )
                continue
            # review 4510532986: recorded only once published, so a failed publish leaves the backend's list in place
            published_key = (miner_hotkey, str(result.executor_info.uuid).lower())
            if (is_whole_miner_batch or remember_availability) and result.availability_errors is not None:
                if receivers:
                    self.cycle_published_availability[published_key] = list(result.availability_errors)
                else:
                    # review 4523252153: no connector listening, so the backend's list is unknown
                    # shortcut: a receiver is not a backend ack; restore from backend state if one is ever exposed
                    self.cycle_published_availability.pop(published_key, None)
            elif result.availability_errors and not published_early:
                self.cycle_published_availability.pop(published_key, None)
            # only a passed spec moves the backend to these UUIDs; a failed one must not hide the recovery
            if result.is_successful and (gpu_uuids := _gpu_uuids(result)):
                self.published_gpu_uuids[str(result.executor_info.uuid).lower()] = set(gpu_uuids)
            await self._publish_pod_states_report(result, miner_hotkey=miner_hotkey, default_extra=default_extra)

    @staticmethod
    def _pod_states_capped_for_spec(result: JobResult, default_extra: dict) -> list[dict] | None:
        if result.pod_states is None:
            return None
        bounded = bound_pod_states(result.pod_states)
        if len(bounded) < len(result.pod_states):
            logger.warning(
                _m(
                    "pod_states over the spec's bound; every state goes in the PodStatesReport chunks",
                    extra=get_extra_info(
                        {
                            **default_extra,
                            "executor_uuid": result.executor_info.uuid,
                            "pod_states": len(result.pod_states),
                            "in_spec": len(bounded),
                        }
                    ),
                )
            )
        return [state.model_dump(mode="json") for state in bounded]

    async def publish_pod_states(self, result: JobResult, miner_hotkey: str) -> None:
        """DAH-7816: what a run with no verdict (withheld, or held for the cycle end) observed of its pods still goes
        out, in the PodStatesReport alone: no spec, so no verdict is published, and the backend still learns a
        container it is deleting is gone."""
        await self._publish_pod_states_report(
            result, miner_hotkey=miner_hotkey, default_extra={"miner_hotkey": miner_hotkey}
        )

    async def _publish_pod_states_report(self, result: JobResult, *, miner_hotkey: str, default_extra: dict) -> None:
        """DAH-3338: every state of the cycle, in chunks of POD_STATES_MAX_ITEMS, right after the spec.

        The chunks carry what the spec carries and what did not fit it; the backend's write is
        idempotent, so the overlap changes nothing. A publish that fails loses that chunk for this
        cycle only: a reaped id is re-sent from its queue, an observed state is observed again.
        """
        if not result.pod_states:
            return
        chunks = chunk_pod_states(result.pod_states)
        for index, chunk in enumerate(chunks):
            try:
                await self.redis_service.publish(
                    POD_STATES_CHANNEL,
                    {
                        "miner_hotkey": miner_hotkey,
                        "executor_uuid": result.executor_info.uuid,
                        "job_batch_id": result.job_batch_id,
                        "chunk_index": index,
                        "chunk_total": len(chunks),
                        "pod_states": [state.model_dump(mode="json") for state in chunk],
                        "sent_at": time.time(),
                    },
                )
            except Exception as e:
                logger.error(
                    _m(
                        "Error publishing pod states report chunk to compute app connector process",
                        extra=get_extra_info(
                            {
                                **default_extra,
                                "executor_uuid": result.executor_info.uuid,
                                "chunk_index": index,
                                "chunk_total": len(chunks),
                                "error": str(e),
                            }
                        ),
                    ),
                    exc_info=True,
                )

    def _handle_container_error(
        self,
        payload: ContainerBaseRequest,
        msg: str | _StructuredMessage,
        error_code: FailedContainerErrorCodes,
    ):
        # DAH-2475: two texts with two audiences. `msg` is the HEADLINE — it feeds renter-visible
        # events on the backend, so it must never carry host details. `detail` is the full structured
        # text (headline + the `extra` dict with the actual exception, executor host, failure step);
        # it exists because a bare "Resulted in an exception" cost a manual investigation per failure —
        # the backend stores it in filler_run.failure_reason and logs, never in customer events.
        # Logging keeps the structured object so `extra` still lands in Loki as fields.
        logger.error(msg)
        headline: str = str(msg)
        detail: str | None = msg.to_full_string() if isinstance(msg, _StructuredMessage) else None

        if isinstance(payload, ContainerCreateRequest):
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=headline,
                detail=detail,
                error_type=FailedContainerErrorTypes.ContainerCreationFailed,
                error_code=error_code,
            )

        elif isinstance(payload, ContainerDeleteRequest):
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=headline,
                detail=detail,
                error_type=FailedContainerErrorTypes.ContainerDeletionFailed,
                error_code=error_code,
            )
        elif isinstance(payload, ContainerStopRequest):
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=headline,
                detail=detail,
                error_type=FailedContainerErrorTypes.ContainerStopFailed,
                error_code=error_code,
            )
        elif isinstance(payload, ContainerStartRequest):
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=headline,
                detail=detail,
                error_type=FailedContainerErrorTypes.ContainerStartFailed,
                error_code=error_code,
            )
        elif isinstance(payload, AddSshPublicKeyRequest):
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=headline,
                detail=detail,
                error_type=FailedContainerErrorTypes.AddSSkeyFailed,
                error_code=error_code,
            )
        elif isinstance(payload, InstallJupyterServerRequest):
            return JupyterInstallationFailed(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=detail or headline,
            )
        elif isinstance(payload, ResetPodGpuRequest):
            # nothing on the host changed: the reset never reached the executor
            return PodGpuResetResult(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                request_id=payload.request_id,
                ok=False,
                error_code=GpuResetErrorCode.OperationInProgress
                if error_code == FailedContainerErrorCodes.RentingInProgress
                else GpuResetErrorCode.ExecutorUnreachable,
                detail=headline,
                pod_stopped=None,  # its state was never read: an earlier reset may have left it stopped
            )
        elif isinstance(payload, LockPodGpuClocksRequest):
            # nothing on the host changed: the request never reached the executor
            return PodGpuClocksResult(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                request_id=payload.request_id,
                ok=False,
                error_code=GpuResetErrorCode.OperationInProgress
                if error_code == FailedContainerErrorCodes.RentingInProgress
                else GpuResetErrorCode.ExecutorUnreachable,
            )
        else:
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=headline,
                detail=detail,
                error_type=FailedContainerErrorTypes.UnknownRequest,
                error_code=error_code,
            )

    @for_payload_miner
    async def handle_container(self, payload: ContainerBaseRequest):
        """Handle container request, tracking the create so its own delete can cancel it."""
        # DAH-2728: register the create BEFORE the miner handshake — a delete whose handshake is
        # quicker would otherwise reach the executor first and see a pod that does not exist yet.
        if not isinstance(payload, ContainerCreateRequest):
            result = await self._route_container(payload)
            await self._report_storage_dispatch_failure(payload, result)
            return result
        with inflight_creates.track(payload.pod_id, executor_key(payload)), customer_creates.track(payload):
            return await self._route_container(payload)

    async def _report_storage_dispatch_failure(self, payload: ContainerBaseRequest, result: object) -> None:
        """A Restic backup/restore that fails before its runner starts (executor unreachable, old image)
        reports nothing itself, so the backend waited 20 min and logged "stopped reporting progress".
        Report the failure now. The backend ignores a second report on a log that is already terminal.
        Never for another engine: its job keeps no record on the executor, so a lost launch answer or a resend beside a
        running job cannot be told from a job that never started; the backend's progress timeout decides those."""
        if not isinstance(result, FailedContainerRequest) or getattr(payload, "backup_engine", None) != "restic":
            return
        if isinstance(payload, BackupContainerRequest):
            operation_id, spec = payload.backup_log_id, self._restic_backup_operation_spec(payload)
        elif isinstance(payload, RestoreContainerRequest) and not payload.recovery:
            operation_id, spec = payload.restore_log_id, self._restic_restore_operation_spec(payload)
        else:
            return
        await report_launch_failure(UUID(operation_id), spec, RuntimeError(result.msg))

    async def _route_container(self, payload: ContainerBaseRequest):
        """Route a container request over the miner's REST API."""
        logger.info(
            _m(
                "Routing handle_container to REST API",
                extra=get_extra_info({
                    "miner_hotkey": payload.miner_hotkey,
                    "executor_id": payload.executor_id,
                    "request_type": str(payload.message_type),
                }),
            ),
        )
        return await self._handle_container(payload)

    @for_payload_miner
    async def get_pod_logs(self, payload: GetPodLogsRequestFromServer) -> PodLogsResponseToServer:
        """Get pod logs over the miner's REST API."""
        logger.info(
            _m(
                "Routing get_pod_logs to REST API",
                extra=get_extra_info({
                    "miner_hotkey": payload.miner_hotkey,
                    "executor_id": payload.executor_id,
                }),
            ),
        )
        return await self._get_pod_logs(payload)

    @for_payload_miner
    async def add_debug_ssh_key(self, payload: AddDebugSshKeyRequest) -> DebugSshKeyAdded:
        """Add debug SSH key over the miner's REST API."""
        logger.info(
            _m(
                "Routing add_debug_ssh_key to REST API",
                extra=get_extra_info({
                    "miner_hotkey": payload.miner_hotkey,
                    "executor_id": payload.executor_id,
                }),
            ),
        )
        return await self._add_debug_ssh_key(payload)

    async def handle_backup_container_req(self, executor_info: ExecutorSSHInfo, payload: BackupContainerRequest, pkey: SSHKey, docker_service: DockerService):
        """Handle backup container request."""
        # DAH-7077: the delete's wipe never runs between this dispatch and the operation's spec on the executor
        async with storage_dispatch_holds_volume(self.redis_service, payload.source_volume, payload.backup_log_id):
            return await self._handle_backup_container_req(executor_info, payload, pkey, docker_service)

    async def _handle_backup_container_req(self, executor_info: ExecutorSSHInfo, payload: BackupContainerRequest, pkey: SSHKey, docker_service: DockerService):
        async with node_ssh_connect(
            host=executor_info.address,
            port=executor_info.ssh_port,
            username=executor_info.ssh_username,
            client_keys=[pkey],
            known_hosts=await _storage_known_hosts(docker_service, executor_info, payload),
        ) as ssh_client:

            if payload.backup_engine == "restic":
                operation_id = UUID(payload.backup_log_id)
                if payload.exclude_patterns and not await supports_workspace_field(
                    ssh_client, executor_payload.EXECUTOR_PYTHON, "exclude_patterns"
                ):
                    error = RuntimeError(
                        "executor image cannot skip caches and keys (no workspace.exclude_patterns); "
                        "the provider must update the executor image"
                    )
                    # report the real reason first; the generic dispatch-failure report then finds the log terminal
                    await report_launch_failure(operation_id, self._restic_backup_operation_spec(payload), error)
                    raise error
                if payload.volume_encrypted and payload.container_name:
                    await _remount_dropped_gocryptfs(ssh_client, payload, docker_service)
                spec = self._restic_backup_operation_spec(payload)
                await note_started_storage_helper(
                    self.redis_service, executor_info.uuid, operation_id, spec
                )
                try:
                    await start_storage_operation(
                        ssh_client,
                        executor_payload.EXECUTOR_PYTHON,
                        operation_id,
                        spec,
                        retain_terminal_artifacts=False,
                    )
                except Exception:
                    await forget_storage_helper(
                        self.redis_service, executor_info.uuid, operation_id
                    )
                    raise
                return

            # the validator's backup job and its helper, staged and run in a fresh private directory (run_job), never
            # beside node-local code it could import
            logger.info(_m("Starting the backup job on the executor", extra=get_extra_info({"backup_log_id": payload.backup_log_id})))
            await run_job_with_secrets(
                ssh_client, "backup", executor_payload.BACKUP_JOB, payload.auth_token, payload.backup_volume_info,
                [
                    "--api-url", settings.COMPUTE_REST_API_URL_EXTERNAL,
                    "--source-volume", payload.source_volume,
                    "--backup-path", payload.backup_path,
                    "--backup-log-id", payload.backup_log_id,
                    "--backup-volume-name", payload.backup_volume_info.name,
                    "--source-volume-path", payload.source_volume_path,
                    "--backup-target-path", payload.backup_target_path,
                ],
                log="/root/app/backup_storage.log",
                timeout=50,
            )

    async def handle_restore_container_req(self, executor_info: ExecutorSSHInfo, payload: RestoreContainerRequest, pkey: SSHKey, docker_service: DockerService):
        """Handle restore container request."""
        async with storage_dispatch_holds_volume(self.redis_service, payload.target_volume, payload.restore_log_id):
            return await self._handle_restore_container_req(executor_info, payload, pkey, docker_service)

    async def _handle_restore_container_req(self, executor_info: ExecutorSSHInfo, payload: RestoreContainerRequest, pkey: SSHKey, docker_service: DockerService):
        async with node_ssh_connect(
            host=executor_info.address,
            port=executor_info.ssh_port,
            username=executor_info.ssh_username,
            client_keys=[pkey],
            known_hosts=await _storage_known_hosts(docker_service, executor_info, payload),
        ) as ssh_client:

            if payload.backup_engine == "restic":
                operation_id = UUID(payload.restore_log_id)
                spec = self._restic_restore_operation_spec(payload)
                await note_started_storage_helper(
                    self.redis_service, executor_info.uuid, operation_id, spec
                )
                try:
                    await start_storage_operation(
                        ssh_client,
                        executor_payload.EXECUTOR_PYTHON,
                        operation_id,
                        spec,
                        retain_terminal_artifacts=False,
                    )
                except Exception:
                    await forget_storage_helper(
                        self.redis_service, executor_info.uuid, operation_id
                    )
                    raise
                return

            # the validator's restore job and its helper, staged and run in a fresh private directory (run_job)
            logger.info(_m("Starting the restore job on the executor", extra=get_extra_info({"restore_log_id": payload.restore_log_id})))
            await run_job_with_secrets(
                ssh_client, "restore", executor_payload.RESTORE_JOB, payload.auth_token, payload.backup_volume_info,
                [
                    "--api-url", settings.COMPUTE_REST_API_URL_EXTERNAL,
                    "--target-volume", payload.target_volume,
                    "--restore-path", payload.restore_path,
                    "--backup-source-path", payload.backup_source_path,
                    "--restore-log-id", payload.restore_log_id,
                    "--backup-volume-name", payload.backup_volume_info.name,
                    "--target-volume-path", payload.target_volume_path,
                ],
                log="/root/app/restore_storage.log",
                timeout=50,
            )

    async def handle_cancel_storage_operation_req(
        self,
        executor_info: ExecutorSSHInfo,
        payload: CancelStorageOperationRequest,
        pkey: SSHKey,
        docker_service: DockerService,
    ) -> None:
        async with node_ssh_connect(
            host=executor_info.address,
            port=executor_info.ssh_port,
            username=executor_info.ssh_username,
            client_keys=[pkey],
            known_hosts=await _storage_known_hosts(docker_service, executor_info, payload),
        ) as ssh_client:
            await cancel_storage_operation(ssh_client, self.redis_service, UUID(payload.operation_id))
            await forget_storage_helper(
                self.redis_service, executor_info.uuid, payload.operation_id
            )

    @staticmethod
    def _restic_backup_operation_spec(payload: BackupContainerRequest) -> dict[str, object]:
        return {
            "operation_id": payload.backup_log_id,
            "pod_id": payload.pod_id,
            "repository_pod_id": payload.repository_pod_id or payload.pod_id,
            "action": "backup",
            "engine": "restic",
            "repository": _storage_repository_spec(
                payload.backup_volume_info,
                payload.repository_password,
            ),
            "workspace": {
                "mode": "encrypted_running" if payload.volume_encrypted else "plain_volume",
                "volume_name": payload.source_volume,
                "volume_path": payload.source_volume_path,
                "requested_path": payload.backup_path or payload.source_volume_path,
                "container_name": payload.container_name,
                "exclude_patterns": payload.exclude_patterns,
            },
            "reporter": {
                "api_url": settings.COMPUTE_REST_API_URL_EXTERNAL,
                "auth_token": payload.auth_token,
                "resource": "backup",
                "failure_timeout_seconds": payload.failure_timeout_seconds,
            },
        }

    @staticmethod
    def _restic_restore_operation_spec(payload: RestoreContainerRequest) -> dict[str, object]:
        return {
            "operation_id": payload.restore_log_id,
            "pod_id": payload.pod_id,
            "repository_pod_id": payload.repository_pod_id or payload.pod_id,
            "action": "restore",
            "engine": "restic",
            "snapshot_id": payload.snapshot_id,
            "repository": _storage_repository_spec(
                payload.backup_volume_info,
                payload.repository_password,
            ),
            "workspace": {
                "mode": "encrypted_running" if payload.volume_encrypted else "plain_volume",
                "volume_name": payload.target_volume,
                "volume_path": payload.target_volume_path,
                "requested_path": payload.restore_path or payload.target_volume_path,
                "container_name": payload.container_name,
            },
            "reporter": {
                "api_url": settings.COMPUTE_REST_API_URL_EXTERNAL,
                "auth_token": payload.auth_token,
                "resource": "restore",
                "failure_timeout_seconds": payload.failure_timeout_seconds,
            },
        }

    def _generate_auth_headers(self, my_key: bittensor.Keypair, miner_hotkey: str) -> dict:
        """Generate authentication headers for REST API requests.

        IMPORTANT: Uses AuthenticationPayload.blob_for_signing() for canonical serialization.
        This contract is defined in datura/datura/requests/validator_requests.py
        """
        payload = AuthenticationPayload(
            validator_hotkey=my_key.ss58_address,
            miner_hotkey=miner_hotkey,
            timestamp=int(time.time()),
        )
        signature = f"0x{my_key.sign(payload.blob_for_signing()).hex()}"

        return {
            "X-Validator-Hotkey": my_key.ss58_address,
            "X-Miner-Hotkey": miner_hotkey,
            "X-Timestamp": str(payload.timestamp),
            "X-Signature": signature,
        }

    async def list_executor_ids(self, miner: bittensor.NeuronInfo) -> list[str] | None:
        """The executor uuids a miner lists for this validator, or None when it does not answer."""
        executors = await self.list_executors(miner)
        if executors is None:
            return None
        return [executor.uuid for executor in executors]

    async def list_executors(self, miner: bittensor.NeuronInfo) -> list[ExecutorInfo] | None:
        """The executors a miner lists for this validator, each with its address, or None when it does not answer.

        The miner's POST /executors (verify_simple_validator_signature: the signed headers, plus the
        legacy signature over our own hotkey for miners that predate DAH-6430) is
        a read of its executor table that installs nothing on the nodes, unlike the cycle's
        ssh-pubkey-submit. The express lane asks self-hosted miners, whose new nodes the portal
        snapshot does not list.
        """
        my_key: bittensor.Keypair = settings.get_bittensor_wallet().get_hotkey()
        extra = {"miner_hotkey": miner.hotkey}
        try:
            request = SimpleValidatorRequest(
                signature=f"0x{my_key.sign(my_key.ss58_address).hex()}",
                validator_hotkey=my_key.ss58_address,
            )
            status, data = await self._make_rest_request(
                method="POST",
                url=f"{_miner_base_url(miner.axon_info.ip, miner.axon_info.port)}/executors",
                json_data=request.model_dump(),
                headers={"Content-Type": "application/json", **self._generate_auth_headers(my_key, miner.hotkey)},
                timeout=REST_EXECUTOR_LIST_TIMEOUT,
                log_extra=extra,
                operation_name="executor list",
            )
            if status != 200 or data is None:
                raise ValueError(f"status {status}")
            return ExecutorListResponse.model_validate(data).executors
        except Exception as exc:
            logger.info(
                _m(
                    "[express] Miner did not list its executors",
                    extra=get_extra_info({**extra, "error": str(exc) or type(exc).__name__}),
                )
            )
            return None

    async def _make_rest_request(
        self,
        method: str,
        url: str,
        json_data: dict,
        headers: dict,
        timeout: int,
        log_extra: dict,
        operation_name: str,
    ) -> tuple[int, dict | None]:
        """Make a REST API request to miner with proper error handling and logging.

        Args:
            method: HTTP method (e.g., 'POST', 'GET')
            url: Full URL to request
            json_data: JSON payload to send
            headers: HTTP headers
            timeout: Request timeout in seconds
            log_extra: Additional logging context
            operation_name: Name of operation for logging (e.g., 'SSH key submit')

        Returns:
            Tuple of (status_code, response_json). response_json is None if request failed
            or response is not valid JSON.

        Raises:
            asyncio.TimeoutError: If request times out
            aiohttp.ClientError: For other HTTP client errors
        """
        try:
            # The URL is the miner's own axon address: only a public one is dialled (the connector checks a
            # name; aiohttp dials a literal without a lookup, so it is checked here), and a redirect is never
            # followed to another address.
            target = yarl.URL(url)
            # a miner the operator configured (a dev copy's in-cluster miner, a stand's local one) is not an address a
            # miner reported, so it is dialled as set
            configured = (target.host, target.port) in settings.configured_miner_origins()
            if not configured and target.host and is_ip_literal(target.host):
                await resolve_node_host(target.host, target.port)
            async with trusted_session() if configured else node_session() as session:
                async with session.request(
                    method=method,
                    url=url,
                    json=json_data,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=timeout, sock_connect=MINER_CONNECT_TIMEOUT_S),
                    allow_redirects=False,
                ) as response:
                    response.raise_for_status
                    response_data = await response.json()
                    return response.status, response_data
        except asyncio.TimeoutError:
            # DAH-3593: DEBUG — the caller logs the outcome once; a timeout here is the miner
            # not answering, and this line doubled every one of them.
            logger.debug(
                _m(
                    f"REST API {operation_name} timed out after {timeout}s",
                    extra=get_extra_info({
                        **log_extra,
                        "timeout": timeout,
                        "url": url,
                    }),
                ),
            )
            raise
        # a refused literal address is the same outcome as the connector's refusal of a name (a ClientError)
        except (aiohttp.ClientError, NodeHostError) as e:
            logger.debug(
                _m(
                    f"REST API {operation_name} client error",
                    extra=get_extra_info({
                        **log_extra,
                        "error": str(e),
                        "error_type": type(e).__name__,
                        "url": url,
                    }),
                ),
            )
            raise
        except Exception as e:
            logger.error(
                _m(
                    f"REST API {operation_name} unexpected error",
                    extra=get_extra_info({
                        **log_extra,
                        "error": _get_error_details(e),
                        "url": url,
                    }),
                ),
                exc_info=True,
            )
            raise

    async def _remove_ssh_key_via_rest(
        self,
        base_url: str,
        my_key: bittensor.Keypair,
        public_key: bytes,
        miner_hotkey: str,
        executor_id: str | None,
        log_extra: dict,
    ) -> bool:
        """Remove SSH key from miner via REST API.

        Args:
            base_url: Base URL of miner (e.g., 'http://192.168.1.1:8000')
            my_key: Validator's keypair for authentication
            public_key: SSH public key to remove
            miner_hotkey: Miner's hotkey
            executor_id: Optional executor ID
            log_extra: Additional logging context

        Returns:
            True if removal was successful (status 200), False otherwise.
            Logs warnings for failures but does not raise exceptions.
        """
        try:
            remove_request = SSHPubKeyRemoveRequest(
                public_key=public_key,
                validator_signature=self._sign_validator_removal(my_key, public_key),
                executor_id=executor_id,
                miner_hotkey=miner_hotkey,
            )

            status, data = await self._make_rest_request(
                method="POST",
                url=f"{base_url}/api/validator/ssh-pubkey-remove",
                json_data=self._serialize_request(remove_request),
                headers=self._generate_auth_headers(my_key, miner_hotkey),
                timeout=REST_SSH_REMOVE_TIMEOUT,
                log_extra=log_extra,
                operation_name="SSH key removal",
            )

            # the miner answers a refusal as 200 + FailedRequest: only SSHKeyRemoved means every executor removed it
            message_type = data.get("message_type") if isinstance(data, dict) else None
            if status != 200 or message_type != RequestType.SSHKeyRemoved.value:
                logger.warning(
                    _m(
                        "Failed to remove SSH key via REST API. Validator key may still be present on miner",
                        extra=get_extra_info({
                            **log_extra,
                            "status": status,
                            "message_type": message_type,
                            "details": data.get("details") if isinstance(data, dict) else None,
                            "miner_hotkey": miner_hotkey,
                            "executor_id": executor_id,
                        }),
                    ),
                )
                return False

            return True

        except Exception as e:
            # DAH-3593: a miner that does not answer is the offline-miner case the job request
            # already reported at WARNING; anything else keeps its WARNING.
            unreachable = _is_miner_unreachable_error(e)
            log = logger.info if unreachable else logger.warning
            log(
                _m(
                    "Failed to remove SSH key via REST API. Validator key may still be present on miner",
                    extra=get_extra_info({
                        **log_extra,
                        "reason": "miner_unreachable" if unreachable else "remove_failed",
                        "error": _get_error_details(e),
                        "miner_hotkey": miner_hotkey,
                        "executor_id": executor_id,
                    }),
                ),
            )
            return False

    async def _log_ssh_key_removal_after_reply(self, remove_ssh_key: Awaitable[bool], log_extra: dict) -> None:
        # the removal logs its own failure; this line puts it after the reply in the log
        started_ms = now_ms()
        try:
            ssh_key_removed = await remove_ssh_key
        except asyncio.CancelledError:
            # a delete's wait for the steps after the reply timed out, or the connector stops
            logger.warning(
                _m(
                    "Validator SSH key removal after reply cancelled; the key may stay at the miner",
                    extra=get_extra_info({**log_extra, "duration_ms": now_ms() - started_ms}),
                )
            )
            raise
        logger.info(
            _m(
                "Validator SSH key removal after reply finished",
                extra=get_extra_info({**log_extra, "removed": ssh_key_removed, "duration_ms": now_ms() - started_ms}),
            )
        )

    def _serialize_request(self, request) -> dict:
        """Serialize a Pydantic request model to dict for JSON serialization.
        
        Handles bytes fields by ensuring they're properly encoded.
        """
        # Use model_dump_json and parse back to ensure proper serialization
        # This handles bytes fields correctly (base64 encoding)
        return json.loads(request.model_dump_json())

    async def _request_job_to_miner(
        self,
        payload: MinerJobRequestPayload,
        encrypted_files: MinerJobEnryptedFiles,
        rented_data: RentedExecutorsResponse,
        default_docker_image_digests: dict[str, str],
        executor_image_snapshot: ExpectedImageSnapshot | None = None,
        executor_id: str | None = None,
        first_pass: bool = False,
        job_timeout: float | None = None,
        hold_rollout_resets: bool = False,
    ):
        """REST API version of request_job_to_miner."""
        # DAH-2667: what the RoCE probe subtracts from the cycle's own wait, so a job that already
        # spent most of it takes a shorter sweep instead of overrunning and scoring the miner zero.
        job_started_at: float = time.monotonic()
        my_key: bittensor.Keypair = settings.get_bittensor_wallet().get_hotkey()
        default_extra = {
            "job_batch_id": payload.job_batch_id,
            "miner_hotkey": payload.miner_hotkey,
            "miner_address": payload.miner_address,
            "miner_port": payload.miner_port,
        }

        try:
            logger.info(_m("Requesting job to miner via REST API", extra=get_extra_info(default_extra)))
            
            # Generate SSH key
            private_key, public_key = self.ssh_service.generate_ssh_key(my_key.ss58_address)

            # G3 — every wave carries a challenge that executors must echo in TDX
            # report_data[32:64] / GPU evidence. The nonce is covered by
            # validator_signature so it cannot be stripped or swapped.
            nonce_hex = upload_nonce_for_miner(payload.miner_hotkey)
            attestation_nonce = await self.attestation_service.maybe_issue_nonce(nonce_hex)

            # Prepare request
            await first_owner_hotkeys_read()  # DAH-6740: never sign against the empty map of a restart
            ssh_request = SSHPubKeySubmitRequest(
                public_key=public_key,
                validator_signature=self._sign_validator_pubkey(my_key, public_key, nonce=nonce_hex),
                validator_miner_signature=self._sign_validator_pubkey(
                    my_key, public_key, nonce=nonce_hex, miner_hotkey=payload.miner_hotkey
                ),
                owner_hotkey_signatures=self._owner_hotkey_signatures(
                    my_key, public_key, nonce_hex, payload.miner_hotkey
                ),
                miner_hotkey=payload.miner_hotkey,
                executor_id=executor_id,
                nonce=nonce_hex,
            )
            
            # Make REST API call
            base_url = _miner_base_url(payload.miner_address, payload.miner_port)
            headers = self._generate_auth_headers(my_key, payload.miner_hotkey)
            headers["Content-Type"] = "application/json"
            
            status, response_data = await self._make_rest_request(
                method="POST",
                url=f"{base_url}/api/validator/ssh-pubkey-submit",
                json_data=self._serialize_request(ssh_request),
                headers=headers,
                timeout=REST_SSH_SUBMIT_TIMEOUT,
                log_extra=default_extra,
                operation_name="SSH key submit",
            )

            if status != 200 or response_data is None:
                return self._build_failed_job_result(
                    payload,
                    "Failed to submit SSH key to miner via REST API",
                )

            msg = _parse_miner_response(response_data)
            # DAH-6596: what the miner's answer says is as old as the answer, not as the rows built from it after the run
            answered_at = time.monotonic()
            
            # Track whether SSH key was successfully accepted
            ssh_key_accepted = False
            
            if isinstance(msg, AcceptSSHKeyRequest):
                ssh_key_accepted = True
                logger.info(
                    _m(
                        "Received AcceptSSHKeyRequest for miner via REST API. Running tasks for executors",
                        extra=get_extra_info(
                            {**default_extra, "executors": len(msg.executors)}
                        ),
                    ),
                )
                _log_miner_bindings(msg, default_extra)
                if (
                    len(msg.executors) == 0
                    and not self._has_manual_rental_executors(payload, rented_data)
                    and not self._has_not_listed_rented_executors(
                        payload, rented_data, msg.executors, executor_id
                    )
                    and not self._build_unreachable_known_results(
                        payload, rented_data, msg, executor_id, log=False
                    )
                ):
                    # Zero executors is normally a miner failure. It is the *expected* shape when
                    # every executor this miner has is under a manual rental (the miner drops each
                    # one because it can no longer install our key) or, DAH-3558, every rented node
                    # is down, so only fail when nothing can be scored.
                    return self._build_failed_job_result(
                        payload,
                        "Miner returned zero executors in AcceptSSHKeyRequest",
                    )
                executors = (
                    self._claim_for_cycle(payload, msg.executors, default_extra)
                    if executor_id is None
                    else self._only_requested(msg.executors, executor_id, default_extra)
                )
                # DAH-3019: one start report for the whole miner, as its executors are launched.
                self.task_service.report_verification_started(payload, executors)
                def run(executor_info, timeout: float = settings.JOB_TIME_OUT - 120):
                    return asyncio.wait_for(
                        self.task_service.create_task(
                            miner_info=payload,
                            executor_info=executor_info,
                            keypair=my_key,
                            private_key=private_key.decode("utf-8"),
                            public_key=public_key.decode("utf-8"),
                            encrypted_files=encrypted_files,
                            rented_data=rented_data,
                            default_docker_image_digests=default_docker_image_digests,
                            executor_image_snapshot=executor_image_snapshot,
                            attestation_nonce=attestation_nonce,
                            first_pass=first_pass,
                            hold_rollout_resets=hold_rollout_resets,
                            # DAH-5933 review: an express recheck's wait ends before JOB_TIME_OUT; the checks budget against it
                            deadline_monotonic=None if job_timeout is None else job_started_at + job_timeout,
                        ),
                        timeout=timeout,
                    )

                try:
                    tasks = [asyncio.create_task(run(executor_info)) for executor_info in executors]
                    raw_results = await asyncio.gather(*tasks, return_exceptions=True)
                    # the wave holds its claim (the express lane cannot run these nodes meanwhile); an express
                    # run (a provider's recheck) waits in place too, so its one result is the moved pod's
                    await self._rerun_pods_left_on_old_gpus(
                        payload,
                        executors,
                        raw_results,
                        run,
                        job_started_at,
                        default_extra,
                        publish_early=executor_id is None,
                        job_timeout=job_timeout,
                    )
                finally:
                    self._release_cycle_claims(executors)
                results = self._filter_task_results(executors, raw_results, default_extra)
                results.extend(
                    self._build_manual_rental_results(payload, rented_data, existing=results)
                )
                # DAH-3558: a rented node the miner left out of msg.executors gets a failed
                # result, so the wave records the outage instead of nothing.
                answer_rows = self._build_not_listed_rented_results(
                    payload, rented_data, msg.executors, executor_id
                ) + self._build_unreachable_known_results(payload, rented_data, msg, executor_id)
                for row in answer_rows:
                    row.observed_at = answered_at
                results.extend(answer_rows)

                # DAH-2667: while the miner's key is still installed and its idle hosts are free,
                # measure every RoCE pair. Best effort — an unmeasured pair is simply not sold as a
                # cluster.
                decrypted_key = self.ssh_service.decrypt_payload(
                    my_key.ss58_address, private_key.decode("utf-8")
                )
                await measure_and_attach(results, decrypted_key, default_extra, job_started_at)
                # DAH-5932: EFA pairs the same way, in whatever budget the RoCE sweep left.
                await measure_and_attach_efa(results, decrypted_key, default_extra, job_started_at)

                logger.info(
                    _m(
                        "Finished running tasks for executors",
                        extra=get_extra_info({**default_extra, "executors": len(results)}),
                    ),
                )

                # Remove SSH key only if it was successfully accepted
                if ssh_key_accepted:
                    # a passed rental probe tears its container down after the verdict, over this key
                    await wait_for_teardowns_after_verdict(
                        payload.miner_hotkey,
                        settings.JOB_TIME_OUT - CYCLE_JOB_WAIT_SECONDS - PROBE_TAIL_MARGIN_SECONDS
                        - (time.monotonic() - job_started_at),
                    )
                    await self._remove_ssh_key_via_rest(
                        base_url=base_url,
                        my_key=my_key,
                        public_key=public_key,
                        miner_hotkey=payload.miner_hotkey,
                        executor_id=executor_id,
                        log_extra=default_extra,
                    )

                return {
                    "miner_hotkey": payload.miner_hotkey,
                    "miner_coldkey": payload.miner_coldkey,
                    "results": results,
                }
            elif isinstance(msg, FailedRequest):
                logger.warning(
                    _m(
                        "Requesting job failed for miner via REST API",
                        extra=get_extra_info({**default_extra, "msg": str(msg)}),
                    ),
                )
                return self._build_failed_job_result(
                    payload,
                    f"Miner returned FailedRequest: {msg.details or 'unknown reason'}",
                )
            else:
                logger.error(
                    _m(
                        "Unexpected response from miner via REST API",
                        extra=get_extra_info({**default_extra, "msg": str(msg)}),
                    ),
                )
                return self._build_failed_job_result(
                    payload,
                    f"Unexpected response from miner: {msg}",
                )
        except asyncio.CancelledError:
            logger.error(
                _m("Requesting job to miner via REST API was cancelled", extra=get_extra_info(default_extra)),
            )
            return self._build_failed_job_result(
                payload,
                "Requesting job to miner via REST API was cancelled",
            )
        except asyncio.TimeoutError as e:
            self._log_miner_unreachable(payload, rented_data, default_extra, e)
            return self._build_failed_job_result(
                payload,
                "Requesting job to miner via REST API was timed out",
            )
        except Exception as e:
            if _is_miner_unreachable_error(e):
                self._log_miner_unreachable(payload, rented_data, default_extra, e)
            else:
                logger.error(
                    _m(
                        "Requesting job to miner via REST API resulted in an exception",
                        extra=get_extra_info({
                            **default_extra,
                            "error": _get_error_details(e),
                        }),
                    ),
                )
            return self._build_failed_job_result(
                payload,
                "Requesting job to miner via REST API resulted in an exception",
            )

    @staticmethod
    def _log_miner_unreachable(
        payload: MinerJobRequestPayload,
        rented_data: RentedExecutorsResponse | None,
        default_extra: dict,
        error: Exception,
    ) -> None:
        """One WARNING per miner per cycle for a miner that does not answer (DAH-3593).

        The miner being offline is the provider's state, not a validator fault: it was one ERROR
        per call here plus one in `_make_rest_request`, 31,700 lines in two days for one miner.
        The line carries the miner and how many of its rented executors this cycle could not
        reach; the validator learns the miner's full executor list only from the miner itself.
        """
        rented_executors_skipped = sum(
            1
            for executor in (rented_data.executors.values() if rented_data else ())
            if executor.miner_hotkey == payload.miner_hotkey
        )
        logger.warning(
            _m(
                "Miner did not answer the REST job request; its executors are skipped this cycle",
                extra=get_extra_info({
                    **default_extra,
                    "reason": "miner_unreachable",
                    "error": _get_error_details(error),
                    "rented_executors_skipped": rented_executors_skipped,
                }),
            ),
        )

    async def _handle_container(self, payload: ContainerBaseRequest):
        """REST API version of handle_container."""
        my_key: bittensor.Keypair = settings.get_bittensor_wallet().get_hotkey()
        default_extra = {
            "miner_hotkey": payload.miner_hotkey,
            "executor_id": payload.executor_id,
            "pod_id": payload.pod_id,
            "workload_kind": payload.workload_kind.value,
            "executor_ip": payload.miner_address,
            "executor_port": payload.miner_port,
            "container_request_type": str(payload.message_type),
        }

        docker_service = DockerService(
            ssh_service=self.ssh_service,
            redis_service=self.redis_service,
            attestation_service=self.attestation_service,
            backend_client=self.task_service.backend_client,
        )

        try:
            base_url = _miner_base_url(payload.miner_address, payload.miner_port)
            # Generate SSH key and send it to miner
            private_key, public_key = self.ssh_service.generate_ssh_key(my_key.ss58_address)

            upload_nonce = upload_nonce_for_miner(payload.miner_hotkey)
            await first_owner_hotkeys_read()  # DAH-6740: never sign against the empty map of a restart
            ssh_request = SSHPubKeySubmitRequest(
                public_key=public_key,
                validator_signature=self._sign_validator_pubkey(my_key, public_key, nonce=upload_nonce),
                validator_miner_signature=self._sign_validator_pubkey(
                    my_key, public_key, nonce=upload_nonce, miner_hotkey=payload.miner_hotkey
                ),
                owner_hotkey_signatures=self._owner_hotkey_signatures(
                    my_key, public_key, upload_nonce, payload.miner_hotkey
                ),
                executor_id=payload.executor_id,
                is_rental_request=isinstance(payload, ContainerCreateRequest),
                miner_hotkey=payload.miner_hotkey,
                nonce=upload_nonce,
            )

            logger.info(
                _m("Sent SSH key to miner via REST API.", extra=get_extra_info(default_extra)),
            )

            # A restarting miner refuses connections for about a minute. Every request waits that out instead of
            # failing (a create the renter's pod, a backup its hourly slot); a resubmitted key is harmless, the
            # removal drops every copy.
            deadline = time.monotonic() + MINER_RESTART_WAIT_S
            while True:
                # The miner accepts a signed timestamp for 10 s only, so each attempt signs anew.
                headers = self._generate_auth_headers(my_key, payload.miner_hotkey)
                headers["Content-Type"] = "application/json"
                try:
                    status, response_data = await self._make_rest_request(
                        method="POST",
                        url=f"{base_url}/api/validator/ssh-pubkey-submit",
                        json_data=self._serialize_request(ssh_request),
                        headers=headers,
                        timeout=REST_CONTAINER_OP_TIMEOUT,
                        log_extra=default_extra,
                        operation_name="SSH key submit",
                    )
                    # A request held up (a restarting miner, or a busy one at the top of the hour when the hourly
                    # backups start) reaches it after the signature aged out. The miner refused it before acting,
                    # so any request, not only a create, is signed anew and resent.
                    stale = status == 401 and "too old" in str(response_data)
                    if not stale or time.monotonic() >= deadline:
                        break
                except (aiohttp.ClientConnectorError, aiohttp.ConnectionTimeoutError) as exc:
                    # refused, or a connect nobody answered: it never reached the miner, so its rental hook did not
                    # run and a resubmit must run it. A read timeout may have run it, and the hook is not idempotent:
                    # that create fails. A non-public miner address stays non-public, so that one fails at once.
                    if isinstance(getattr(exc, "os_error", None), NonPublicAddressError) or time.monotonic() >= deadline:
                        raise
                await asyncio.sleep(MINER_RESTART_RETRY_S)

            if status != 200 or response_data is None:
                error_msg = "Failed to submit SSH key"
                if response_data:
                    error_msg = f"{error_msg}: {response_data}"
                return self._handle_container_error(
                    payload=payload,
                    msg=error_msg,
                    error_code=FailedContainerErrorCodes.FailedMsgFromMiner,
                )

            msg = _parse_miner_response(response_data)

            # Track whether SSH key was successfully accepted
            ssh_key_accepted = False

            if isinstance(msg, AcceptSSHKeyRequest):
                ssh_key_accepted = True
                logger.info(
                    _m(
                        "Received AcceptSSHKeyRequest via REST API",
                        extra=get_extra_info({**default_extra, "msg": str(msg)}),
                    ),
                )

                try:
                    executor = msg.executors[0]
                except Exception:
                    executor = None

                if executor is None or executor.uuid != payload.executor_id:
                    log_text, error_code = _missing_executor_failure(msg, payload.executor_id, default_extra)

                    # Remove SSH key only if it was accepted
                    if ssh_key_accepted:
                        await self._remove_ssh_key_via_rest(
                            base_url=base_url,
                            my_key=my_key,
                            public_key=public_key,
                            miner_hotkey=payload.miner_hotkey,
                            executor_id=payload.executor_id,
                            log_extra=default_extra,
                        )

                    # the node-left delete's endpoint may be the replacement's by now: the entry keyed by it is
                    # not the left node's (DAH-6531)
                    if executor and not isinstance(payload, ContainerDeleteOnNodeLeftRequest):
                        logger.info(
                            _m(
                                "Remove rented machine from redis",
                                extra=get_extra_info(default_extra),
                            ),
                        )
                        await self.redis_service.remove_rented_machine(executor)

                    return self._handle_container_error(
                        payload=payload,
                        msg=log_text,
                        error_code=error_code,
                    )

                renting_in_progress = await self.redis_service.renting_in_progress(payload.miner_hotkey, payload.executor_id, payload.pod_id)
                if renting_in_progress and not _bypasses_renting_in_progress(payload):
                    log_text = _m(
                        "Decline renting pod request. Renting is still in progress",
                        extra=get_extra_info(default_extra),
                    )

                    # Remove SSH key only if it was accepted
                    if ssh_key_accepted:
                        await self._remove_ssh_key_via_rest(
                            base_url=base_url,
                            my_key=my_key,
                            public_key=public_key,
                            miner_hotkey=payload.miner_hotkey,
                            executor_id=payload.executor_id,
                            log_extra=default_extra,
                        )

                    return self._handle_container_error(
                        payload=payload,
                        msg=log_text,
                        error_code=FailedContainerErrorCodes.RentingInProgress,
                    )

                # Get private key for ssh connection - asyncssh
                ssh_pkey = asyncssh.import_private_key(
                    self.ssh_service.decrypt_payload(
                        my_key.ss58_address, private_key.decode("utf-8")
                    )
                )

                # Handle different container request types
                result = None
                if isinstance(payload, ContainerCreateRequest):
                    # DAH-2272: no pre-flag port-check removal here. The probe
                    # force-remove lives inside create_container (right before
                    # `docker run`, AFTER add_pending_pod sets the pending-pod
                    # flag), so a probe killed by the rental is covered by
                    # PortConnectivityCheck's renting_in_progress tolerate.
                    # Removing a probe here would run while renting_in_progress
                    # is still False and wrongly ding the miner's sysbox score.
                    logger.info(
                        _m(
                            "Creating container",
                            extra=get_extra_info(
                                {**default_extra, "payload": str(payload)}
                            ),
                        ),
                    )
                    # DAH-3436 (review): shared with the rental probe's create, see executor_create_exclusion
                    async with self.redis_service.executor_create_exclusion(payload.executor_id, payload.pod_id):
                        customer_creates.reached_create_container(payload)
                        result = await docker_service.create_container(
                            payload,
                            executor,
                            my_key,
                            private_key.decode("utf-8"),
                        )
                elif isinstance(payload, ContainerDeleteRequest):
                    logger.info(
                        _m(
                            "Deleting container",
                            extra=get_extra_info(
                                {**default_extra, "payload": str(payload)}
                            ),
                        ),
                    )
                    result = await docker_service.delete_container(
                        payload,
                        executor,
                        my_key,
                        private_key.decode("utf-8"),
                    )
                elif isinstance(payload, ContainerStopRequest):
                    # DAH-5510: the platform stops a moved pod's old container on the node it left
                    result = await docker_service.stop_container(payload, executor, my_key, private_key.decode("utf-8"))
                elif isinstance(payload, ContainerStartRequest):
                    result = await docker_service.start_container(payload, executor, my_key, private_key.decode("utf-8"))
                elif isinstance(payload, AddSshPublicKeyRequest):
                    logger.info(
                        _m(
                            "adding ssh key to container",
                            extra=get_extra_info(
                                {**default_extra, "payload": str(payload)}
                            ),
                        ),
                    )
                    result = await docker_service.add_ssh_key(
                        payload,
                        executor,
                        my_key,
                        private_key.decode("utf-8"),
                    )
                elif isinstance(payload, RemoveSshPublicKeysRequest):
                    result = await docker_service.remove_ssh_keys(payload, executor, my_key, private_key.decode("utf-8"))
                elif isinstance(payload, InstallJupyterServerRequest):
                    result = await docker_service.install_jupyter_server(payload, executor, my_key, private_key.decode("utf-8"))
                elif isinstance(payload, ResetPodGpuRequest):
                    result = await docker_service.reset_pod_gpus(payload, executor, my_key, private_key.decode("utf-8"))
                elif isinstance(payload, LockPodGpuClocksRequest):
                    result = await docker_service.lock_pod_gpu_clocks(payload, executor, my_key, private_key.decode("utf-8"))
                elif isinstance(payload, BackupContainerRequest):
                    result = await self.handle_backup_container_req(executor, payload, ssh_pkey, docker_service)
                elif isinstance(payload, RestoreContainerRequest):
                    result = await self.handle_restore_container_req(executor, payload, ssh_pkey, docker_service)
                elif isinstance(payload, CancelStorageOperationRequest):
                    result = await self.handle_cancel_storage_operation_req(executor, payload, ssh_pkey, docker_service)
                else:
                    log_text = _m(
                        "Unexpected request",
                        extra=get_extra_info(
                            {**default_extra, "payload": str(payload)}
                        ),
                    )
                    result = self._handle_container_error(
                        payload=payload,
                        msg=log_text,
                        error_code=FailedContainerErrorCodes.UnknownError,
                    )

                # Remove SSH key after operation only if it was accepted
                if ssh_key_accepted:
                    remove_ssh_key = self._remove_ssh_key_via_rest(
                        base_url=base_url,
                        my_key=my_key,
                        public_key=public_key,
                        miner_hotkey=payload.miner_hotkey,
                        executor_id=payload.executor_id,
                        log_extra=default_extra,
                    )
                    # a failed start's (or edit undo's) background stop retry reconnects with this key
                    stop_retry = half_started_stop_retry(executor.uuid, payload.pod_id)
                    if stop_retry is not None:
                        remove_ssh_key = _remove_ssh_key_after_stop_retry(stop_retry, remove_ssh_key)
                    if isinstance(payload, ContainerCreateRequest):
                        # DAH-3980: a create's reply does not wait for the miner
                        create_steps_after_reply.start(
                            payload.pod_id,
                            executor_key(payload),
                            self._log_ssh_key_removal_after_reply(remove_ssh_key, default_extra),
                        )
                    elif stop_retry is not None:
                        # the reply does not wait out the retry's backoff
                        removal = asyncio.create_task(self._log_ssh_key_removal_after_reply(remove_ssh_key, default_extra))
                        _KEY_REMOVALS_AFTER_STOP_RETRY.add(removal)
                        removal.add_done_callback(_KEY_REMOVALS_AFTER_STOP_RETRY.discard)
                    else:
                        await remove_ssh_key

                return result

            elif isinstance(msg, FailedRequest):
                log_text = _m(
                    "Error: Miner failed job",
                    extra=get_extra_info({**default_extra, "msg": str(msg)}),
                )

                return self._handle_container_error(
                    payload=payload,
                    msg=log_text,
                    error_code=FailedContainerErrorCodes.FailedMsgFromMiner,
                )
            else:
                log_text = _m(
                    "Error: Unexpected msg",
                    extra=get_extra_info({**default_extra, "msg": str(msg)}),
                )

                return self._handle_container_error(
                    payload=payload,
                    msg=log_text,
                    error_code=FailedContainerErrorCodes.UnknownError,
                )
        except Exception as e:
            log_text = _m(
                "Resulted in an exception",
                extra=get_extra_info({**default_extra, "error": _get_error_details(e)}),
            )
            return self._handle_container_error(
                payload=payload,
                msg=log_text,
                error_code=FailedContainerErrorCodes.ExceptionError,
            )

    async def _get_pod_logs(self, payload: GetPodLogsRequestFromServer) -> PodLogsResponseToServer:
        """REST API version of get_pod_logs."""
        my_key: bittensor.Keypair = settings.get_bittensor_wallet().get_hotkey()
        default_extra = {
            "miner_hotkey": payload.miner_hotkey,
            "pod_id": payload.pod_id,
            "executor_id": payload.executor_id,
            "executor_ip": payload.miner_address,
            "executor_port": payload.miner_port,
            "container_name": payload.container_name,
        }

        try:
            base_url = _miner_base_url(payload.miner_address, payload.miner_port)
            headers = self._generate_auth_headers(my_key, payload.miner_hotkey)
            headers["Content-Type"] = "application/json"
            
            logs_request = GetPodLogsRequest(
                container_name=payload.container_name,
                pod_id=payload.pod_id,
                executor_id=payload.executor_id, 
                miner_hotkey=payload.miner_hotkey,
            )

            logger.info(
                _m("Getting logs from executor via REST API", extra=get_extra_info(default_extra)),
            )

            status, response_data = await self._make_rest_request(
                method="POST",
                url=f"{base_url}/api/validator/pod-logs",
                json_data=self._serialize_request(logs_request),
                headers=headers,
                timeout=REST_POD_LOGS_TIMEOUT,
                log_extra=default_extra,
                operation_name="pod logs",
            )

            if status != 200 or response_data is None:
                error_msg = "Failed to get pod logs"
                if response_data:
                    error_msg = f"{error_msg}: {response_data}"
                log_text = _m(
                    "Error: FailedRequest",
                    extra=get_extra_info({**default_extra, "error": error_msg}),
                )
                logger.error(log_text)
                return FailedGetPodLogs(
                    miner_hotkey=payload.miner_hotkey,
                    pod_id=payload.pod_id,
                    executor_id=payload.executor_id,
                    container_name=payload.container_name,
                    msg=str(log_text),
                )

            msg = _parse_miner_response(response_data)

            if isinstance(msg, PodLogsResponse):
                logger.info(
                    _m(
                        "Pod Log result via REST API",
                        extra=get_extra_info({**default_extra, "logs": len(msg.logs)}),
                    )
                )
                return PodLogsResponseToServer(
                    miner_hotkey=payload.miner_hotkey,
                    pod_id=payload.pod_id,
                    executor_id=payload.executor_id,
                    container_name=payload.container_name,
                    logs=msg.logs
                )

            elif isinstance(msg, FailedRequest):
                log_text = _m(
                    "Error: FailedRequest",
                    extra=get_extra_info({**default_extra, "msg": str(msg)}),
                )
                logger.error(log_text)

                return FailedGetPodLogs(
                    miner_hotkey=payload.miner_hotkey,
                    pod_id=payload.pod_id,
                    executor_id=payload.executor_id,
                    container_name=payload.container_name,
                    msg=str(log_text),
                )

            else:
                log_text = _m(
                    "Error: Unexpected msg",
                    extra=get_extra_info({**default_extra, "msg": str(msg)}),
                )
                logger.error(log_text)

                return FailedGetPodLogs(
                    miner_hotkey=payload.miner_hotkey,
                    pod_id=payload.pod_id,
                    executor_id=payload.executor_id,
                    container_name=payload.container_name,
                    msg=str(log_text),
                )

        except Exception as e:
            log_text = _m(
                "Resulted in an exception",
                extra=get_extra_info({**default_extra, "error": _get_error_details(e)}),
            )
            logger.error(log_text)

            return FailedGetPodLogs(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                container_name=payload.container_name,
                msg=str(log_text),
            )

    async def _add_debug_ssh_key(self, payload: AddDebugSshKeyRequest) -> DebugSshKeyAdded:
        """REST API version of add_debug_ssh_key."""
        my_key: bittensor.Keypair = settings.get_bittensor_wallet().get_hotkey()
        default_extra = {
            "miner_hotkey": payload.miner_hotkey,
            "executor_id": payload.executor_id,
            "executor_ip": payload.miner_address,
            "executor_port": payload.miner_port,
        }

        try:
            # DAH-6740: never sign against the empty map of a restart; wait before the 10 s auth headers are made
            await first_owner_hotkeys_read()
            base_url = _miner_base_url(payload.miner_address, payload.miner_port)
            headers = self._generate_auth_headers(my_key, payload.miner_hotkey)
            headers["Content-Type"] = "application/json"

            upload_nonce = upload_nonce_for_miner(payload.miner_hotkey)
            ssh_request = SSHPubKeySubmitRequest(
                public_key=payload.public_key,
                validator_signature=self._sign_validator_pubkey(my_key, payload.public_key, nonce=upload_nonce),
                validator_miner_signature=self._sign_validator_pubkey(
                    my_key, payload.public_key, nonce=upload_nonce, miner_hotkey=payload.miner_hotkey
                ),
                owner_hotkey_signatures=self._owner_hotkey_signatures(
                    my_key, payload.public_key, upload_nonce, payload.miner_hotkey
                ),
                executor_id=payload.executor_id,
                is_rental_request=False,
                miner_hotkey=payload.miner_hotkey,
                nonce=upload_nonce,
            )

            logger.info(
                _m("Sent SSH key to miner via REST API.", extra=get_extra_info(default_extra)),
            )

            status, response_data = await self._make_rest_request(
                method="POST",
                url=f"{base_url}/api/validator/ssh-pubkey-submit",
                json_data=self._serialize_request(ssh_request),
                headers=headers,
                timeout=REST_SSH_SUBMIT_TIMEOUT,
                log_extra=default_extra,
                operation_name="SSH key submit (debug)",
            )

            if status != 200 or response_data is None:
                error_msg = "Failed to add debug public key"
                if response_data:
                    error_msg = f"{error_msg}: {response_data}"
                log_text = _m(
                    "Error: Failed to add debug public key",
                    extra=get_extra_info({**default_extra, "error": error_msg}),
                )
                logger.error(log_text)
                return FailedAddDebugSshKey(
                    miner_hotkey=payload.miner_hotkey,
                    executor_id=payload.executor_id,
                    msg=str(log_text),
                )

            msg = _parse_miner_response(response_data)

            # Track whether SSH key was successfully accepted
            ssh_key_accepted = False

            if isinstance(msg, AcceptSSHKeyRequest):
                ssh_key_accepted = True
                logger.info(
                    _m(
                        "Received AcceptSSHKeyRequest via REST API",
                        extra=get_extra_info({**default_extra, "msg": str(msg)}),
                    ),
                )

                try:
                    executor = msg.executors[0]
                except Exception:
                    executor = None

                if executor is None or executor.uuid != payload.executor_id:
                    log_text = _ssh_key_not_accepted_text(msg.executors, default_extra)
                    logger.error(log_text)

                    # Remove SSH key only if it was accepted
                    if ssh_key_accepted:
                        await self._remove_ssh_key_via_rest(
                            base_url=base_url,
                            my_key=my_key,
                            public_key=payload.public_key,
                            miner_hotkey=payload.miner_hotkey,
                            executor_id=payload.executor_id,
                            log_extra=default_extra,
                        )

                    return FailedAddDebugSshKey(
                        miner_hotkey=payload.miner_hotkey,
                        executor_id=payload.executor_id,
                        msg=str(log_text),
                    )

                logger.info(
                    _m(
                        "Added debug public key",
                        extra=get_extra_info(default_extra),
                    ),
                )

                return DebugSshKeyAdded(
                    miner_hotkey=payload.miner_hotkey,
                    executor_id=payload.executor_id,
                    address=executor.address,
                    port=executor.port,
                    ssh_username=executor.ssh_username,
                    ssh_port=executor.ssh_port,
                )

            else:
                log_text = _m(
                    "Error: Failed to add debug public key",
                    extra=get_extra_info({**default_extra, "msg": str(msg)}),
                )
                logger.error(log_text)

                return FailedAddDebugSshKey(
                    miner_hotkey=payload.miner_hotkey,
                    executor_id=payload.executor_id,
                    msg=str(log_text),
                )

        except Exception as e:
            log_text = _m(
                "Resulted in an exception",
                extra=get_extra_info({**default_extra, "error": _get_error_details(e)}),
            )
            logger.error(log_text, exc_info=True)

            return FailedAddDebugSshKey(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                msg=str(log_text),
            )

    @asynccontextmanager
    async def claim_node_for_scheduler_call(self, executor_id: str) -> AsyncIterator[None]:
        # one scheduler call on one node; raises NodeHeldByLane while the wave or the express lane drives it
        lane = self.in_flight.get(executor_id)
        if lane is not None:
            raise NodeHeldByLane(executor_id, lane)
        if executor_id in self.express_queued:
            raise NodeHeldByLane(executor_id, EXPRESS_LANE)
        self.in_flight[executor_id] = SCHEDULER_LANE
        try:
            yield
        finally:
            if self.in_flight.get(executor_id) == SCHEDULER_LANE:
                del self.in_flight[executor_id]

    async def open_node_ssh_connection_with_key_removed(
        self, miner_hotkey: str, miner_address: str, miner_port: int, executor_id: str
    ) -> NodeSshConnection:
        # one node of one miner: the key is installed for the connect only; the caller closes the connection
        my_key: bittensor.Keypair = settings.get_bittensor_wallet().get_hotkey()
        log_extra = {"miner_hotkey": miner_hotkey, "executor_id": executor_id}
        base_url = _miner_base_url(miner_address, miner_port)
        private_key, public_key = self.ssh_service.generate_ssh_key(my_key.ss58_address)
        is_key_sent = False
        connection: asyncssh.SSHClientConnection | None = None
        is_key_removed = False
        try:
            key_exchange_started = time.perf_counter()
            upload_nonce = upload_nonce_for_miner(miner_hotkey)
            await first_owner_hotkeys_read()  # DAH-6740: never sign against the empty map of a restart
            ssh_request = SSHPubKeySubmitRequest(
                public_key=public_key,
                validator_signature=self._sign_validator_pubkey(my_key, public_key, nonce=upload_nonce),
                validator_miner_signature=self._sign_validator_pubkey(
                    my_key, public_key, nonce=upload_nonce, miner_hotkey=miner_hotkey
                ),
                owner_hotkey_signatures=self._owner_hotkey_signatures(my_key, public_key, upload_nonce, miner_hotkey),
                executor_id=executor_id,
                is_rental_request=False,
                miner_hotkey=miner_hotkey,
                nonce=upload_nonce,
            )
            is_key_sent = True
            status, response_data = await self._make_rest_request(
                method="POST",
                url=f"{base_url}/api/validator/ssh-pubkey-submit",
                json_data=self._serialize_request(ssh_request),
                headers={**self._generate_auth_headers(my_key, miner_hotkey), "Content-Type": "application/json"},
                timeout=REST_SSH_SUBMIT_TIMEOUT,
                log_extra=log_extra,
                operation_name="SSH key submit (scheduler)",
            )
            msg = _parse_miner_response(response_data) if status == 200 and response_data is not None else None
            executor = msg.executors[0] if isinstance(msg, AcceptSSHKeyRequest) and msg.executors else None
            if executor is None or executor.uuid.lower() != executor_id.lower():
                raise NodeSshRefused(f"status={status} answer={str(msg or response_data)[:200]}")
            host_policy = await self.attestation_service.prepare_host_policy(executor)
            known_hosts = host_policy.known_hosts
            key_exchange_ms = int((time.perf_counter() - key_exchange_started) * 1000)
            ssh_connect_started = time.perf_counter()
            connection = await node_ssh_connect(
                host=executor.address,
                port=executor.ssh_port,
                username=executor.ssh_username,
                client_keys=[
                    asyncssh.import_private_key(
                        self.ssh_service.decrypt_payload(my_key.ss58_address, private_key.decode("utf-8"))
                    )
                ],
                known_hosts=known_hosts,
                keepalive_interval=SCHEDULER_SSH_KEEPALIVE_INTERVAL_SECONDS,
                keepalive_count_max=SCHEDULER_SSH_KEEPALIVE_COUNT_MAX,
            )
            ssh_connect_ms = int((time.perf_counter() - ssh_connect_started) * 1000)
        finally:
            if is_key_sent:
                # sshd does not re-check an established session against authorized_keys, so the key goes now;
                # a submit that timed out may still have installed it, a cancelled call still removes it
                try:
                    is_key_removed = await _cleanup_to_completion(
                        self._remove_ssh_key_via_rest(
                            base_url=base_url,
                            my_key=my_key,
                            public_key=public_key,
                            miner_hotkey=miner_hotkey,
                            executor_id=executor_id,
                            log_extra=log_extra,
                        )
                    )
                except BaseException:
                    if connection is not None:
                        connection.close()
                    raise
        if not is_key_removed:
            # a connection is kept only while its key is known to be gone from the node
            connection.close()
            raise NodeSshKeyNotRemoved(executor_id)
        registration = None
        if settings.VALIDATION_COMPARISON_ENABLED:
            registration = {
                "observed_at": time.time(), "executor_ip": executor.address, "executor_port": executor.port,
                "executor_ssh_port": executor.ssh_port, "executor_ssh_username": executor.ssh_username,
                "declared_ports": {"port_range": executor.port_range, "port_mappings": executor.port_mappings},
                "price_per_gpu": executor.price_per_gpu,
                "ssh_host_key": executor.ssh_host_key if known_hosts is not None else None,
                "account_host_key_matches": registered_host_key_matches_session(executor, connection),
                "account_binding_required": bool(executor.expected_node_hotkeys),
                "tdx_quote_present": bool(executor.tdx_quote),
                "attestation_digest": host_policy.attestation_digest, "tee_type": host_policy.tee_type,
                "tdx_attestation_passed": host_policy.attestation_passed,
                "gpu_attestation_passed": host_policy.gpu_attestation_passed,
            }
        return NodeSshConnection(connection=connection, key_exchange_ms=key_exchange_ms,
                                 ssh_connect_ms=ssh_connect_ms, observed_registration=registration)

MinerServiceDep = Annotated[MinerService, Depends(MinerService)]
