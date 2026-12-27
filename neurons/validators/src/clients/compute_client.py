import asyncio
import functools
import itertools
import json
import logging
import os
import signal
import time
from contextlib import asynccontextmanager, suppress
from contextvars import ContextVar
from typing import Awaitable, Callable, NoReturn, TypeVar
from uuid import UUID, uuid4

import aiohttp
import bittensor
import pydantic
import redis.asyncio as aioredis
import redis.exceptions
import tenacity
import websockets
from payload_models.payloads import (
    BackupContainerRequest,
    DeliveryStamps,
    CancelStorageOperationRequest,
    RestoreContainerRequest,
    BaseServerRequest,
    BaseValidatorResponse,
    ContainerCreateRequest,
    ContainerDeleteOnNodeLeftRequest,
    ContainerDeleteRequest,
    ContainerStartRequest,
    ContainerStopRequest,
    AddSshPublicKeyRequest,
    RemoveSshPublicKeysRequest,
    ContainerCreated,
    ContainerRequestType,
    ContainerStarted,
    ContainerStopped,
    SshPubKeyAdded,
    SshPubKeyRemoved,
    ContainerDeleted,
    DuplicateExecutorsResponse,
    FailedContainerErrorCodes,
    FailedContainerErrorTypes,
    FailedContainerRequest,
    ExecutorRentFinishedRequest,
    GpuResetErrorCode,
    GpuResetResultReceipt,
    AwaitedGpuResets,
    ForcedValidationCycleRequest,
    RecheckExecutorRequest,
    GetEstimateRequest,
    GetPodLogsRequestFromServer,
    PodLogsResponseToServer,
    FailedGetPodLogs,
    AddDebugSshKeyRequest,
    DebugSshKeyAdded,
    FailedAddDebugSshKey,
    InstallJupyterServerRequest,
    LockPodGpuClocksRequest,
    PodGpuClocksResult,
    PodGpuResetResult,
    ResetPodGpuRequest,
    JupyterServerInstalled,
    JupyterInstallationFailed,
)
from protocol.vc_protocol.compute_requests import (
    Error,
    ExecutorUptimeResponse,
    RentedMachineResponse,
    Response,
    RevenuePerGpuTypeResponse,
)
from protocol.vc_protocol.validator_requests import (
    AuthenticateRequest,
    DuplicateExecutorsRequest,
    EstimateResponse,
    ExecutorSpecRequest,
    GpuEstimatesRequest,
    InspectorEventRequest,
    LogStreamRequest,
    PodStatesReport,
    RentedMachineRequest,
    ResetVerifiedJobEvidence,
    ResetVerifiedJobRequest,
    ResumedCreatesReport,
    NormalizedScoreRequest,
    RevenuePerGpuTypeRequest,
    ScorePortionPerGpuTypeRequest,
)
from websockets.asyncio.client import ClientConnection

from core.config import settings
from core.utils import _m, get_extra_info
from clients.subtensor_client import SubtensorClient
from incentive.estimates import estimate_executor
from incentive.rental_models import ExecutorEstimateParams, RentalPriceSnapshot
from services.docker_service import create_steps_after_reply, executor_key, inflight_creates
from services.gpu_reset import ResetRunCheck, renter_gpu_reset_in_progress, renter_gpu_reset_recent, reset_caused
from services.container_service import _KEY_REMOVALS_AFTER_STOP_RETRY, ContainerService, InterruptedResetCheck
from services.task.event_report_fit import MAX_FRAME_BYTES
from services.redis_service import (
    BACKEND_COMMAND_PREFIX,
    BackendCommand,
    ConnectorLeadLapsed,
    ConnectorLeadLost,
    CUT_OFF_OWNER,
    DUPLICATED_MACHINE_SET,
    EXECUTORS_UPTIME_PREFIX,
    GPU_ESTIMATES_CHANNEL,
    InflightBackendCreate,
    INSPECTOR_EVENT_CHANNEL,
    RENTAL_SUCCEED_MACHINE_SET,
    MACHINE_SPEC_CHANNEL,
    POD_STATES_CHANNEL,
    RECORD_CONNECTOR_LEAD,
    RESET_VERIFIED_JOB_CHANNEL,
    RETAKE_CONNECTOR_LEAD,
    STREAMING_LOG_CHANNEL,
    NORMALIZED_SCORE_CHANNEL,
    command_accepted_ns,
    renter_create_id,
    resumed_create,
)
from clients.handlers.backup_handler import BackupHandler
from services.node_host import trusted_session

logger = logging.getLogger(__name__)
T = TypeVar("T")

# DAH-2792: the keepalive pong queues behind a scoring-cycle burst and missed the 20 s default;
# mirrors ws_ping_* in compute-app apps/server/src/core/uvicorn_worker.py, which holds the burst.
WS_PING_INTERVAL = 20
WS_PING_TIMEOUT = 40
# not an executor step, so the backend never counts it against the host
CREATE_CUT_OFF_BY_RESTART_STEP = "validator_restarted"
BACKEND_CREATE_TRACKING_RETRY_SECONDS = 5
# F-291: how often a socket re-reads the kept host-fault failures for ones another connector kept after it connected;
# short enough that one failed read still delivers well inside a minute while the pod bills
HOST_FAULT_RECONCILE_SECONDS = 10
# a create record's removal retried after its create ended, held so the task is not collected
_retiring_backend_create_records: set[asyncio.Task] = set()
# DAH-5437: a create cut off by a connector restart runs again this many times; past it (say the create itself
# kills the connector) it is reported failed
MAX_CREATE_RESUMES = 1
# a record older than the longest create (the custom-build budget, past the backend's 1 h PENDING limit with the
# margin) is one whose removal failed: the create ended long ago, so it is dropped, never run again or reported
INFLIGHT_CREATE_MAX_AGE_SECONDS = settings.CUSTOM_DOCKERFILE_TOTAL_BUDGET_SECONDS + 600


# DAH-5177: one connector leads (talks to the backend, runs the restart sweep) at a time. A rollout starts the new
# pod beside the old one; it does its ~60 s of startup, marks itself ready, then waits here until the old one is gone,
# so the backend loses the validator for seconds, not the whole startup.
CONNECTOR_LEAD_LOCK_KEY = "lock:connector-lead"
# The old pod is SIGKILLed holding the lock, so the backend loses the validator for what is left of the TTL plus the
# reconnect (12-14 s at 15 s, 29 Oct); 6 s keeps that under the backend's 10 s rent wait (lium-platform DAH-5174).
CONNECTOR_LEAD_LOCK_TTL_SECONDS = 6
CONNECTOR_LAST_LEAD_KEY = "connector-last-lead"  # the lead token of the connector that led last
CONNECTOR_READY_FILE = "/tmp/connector-ready"  # the deployment's readinessProbe
# the lead lock is renewed this often; it also bounds the release at SIGTERM: a release slower than that is a Redis
# fault, and the lock then just expires in its TTL
LEAD_RENEWAL_INTERVAL_SECONDS = CONNECTOR_LEAD_LOCK_TTL_SECONDS / 3
# after a rollout's SIGTERM, in-flight creates, deletes and GPU resets and their replies finish up to this: above a
# delete's 30 s container stop grace plus the volume wipe (~33 s), and inside the deployment's 60 s termination grace
SIGTERM_DRAIN_SECONDS = 50
# exit status after a lost lead's drain: a fault, so an on-failure restart brings the connector back; a SIGTERM exits 0
LEAD_LOST_EXIT_CODE = 3
# the SIGTERM handler's task, held so it is not collected before it exits
_sigterm_exits: set[asyncio.Task] = set()


def mark_connector_unready() -> None:
    with suppress(FileNotFoundError):
        os.remove(CONNECTOR_READY_FILE)


command_responses: ContextVar[list[str] | None] = ContextVar("command_responses", default=None)
# a create's terminal result, held until the create left the in-flight registry: the backend's delete answering it
# must not find that create still running (see ComputeClient._create_result_after_registry)
_held_create_results: ContextVar[list | None] = ContextVar("held_create_results", default=None)
# every list of held results, by holder: the reconnect replay's dedup counts these as queued
_held_create_result_lists: dict[int, list] = {}
# a command's finished state, stored by the frame holding its create's result just before it queues that result:
# a duplicate replays the finished state, so it must not come while the create is still registered
_finishes_after_held_results: ContextVar[list | None] = ContextVar("finishes_after_held_results", default=None)
# a reset's answers kept until the receipt, held until stored (see ComputeClient.miner_driver)
_held_kept_answers: ContextVar[list | None] = ContextVar("held_kept_answers", default=None)


# lium-io#1952: retries of a create's dispatch record that failed in the receive loop, before the create gives up
CREATE_DISPATCH_RECORD_RETRY_DELAYS = (1, 2, 4, 8, 15, 30)


def _terminal_create_reply(reply) -> bool:
    return isinstance(reply, ContainerCreated) or (
        isinstance(reply, FailedContainerRequest) and reply.error_code != FailedContainerErrorCodes.RentingInProgress
    )


class OutgoingMessages(list[DeliveryStamps]):
    # every append wakes the send loop, so a reply leaves at once instead of on the next 1 s poll
    def __init__(self) -> None:
        super().__init__()
        self.appended = asyncio.Event()

    def append(self, message: DeliveryStamps) -> None:
        if (responses := command_responses.get()) is not None:
            responses.append(message.model_dump_json())
        if (held := _held_kept_answers.get()) is not None:
            held.append(message)
            return
        super().append(message)
        self.appended.set()


# DAH-5592: the backend's billing exemption for a failed reboot (its PROVIDER_ERROR_CODES), and DAH-6737's pod our own
# step left down: each stops the renter's billing, so a reply the backend lost is kept and sent again on a new socket
HOST_FAULT_ERROR_CODES = frozenset(
    {
        FailedContainerErrorCodes.ExecutorUnreachable.value,
        FailedContainerErrorCodes.InvalidExecutorId.value,
        FailedContainerErrorCodes.PodDownNotHostFault.value,
    }
)


# requests the driver handles without calling the miner, so without its axon lookup
_NO_MINER_CALL_REQUESTS = (ExecutorRentFinishedRequest, GpuResetResultReceipt)
_STORAGE_REQUESTS = (BackupContainerRequest, RestoreContainerRequest, CancelStorageOperationRequest)


def _is_host_fault_failure(raw: str) -> bool:
    try:
        reply = json.loads(raw)
    except ValueError:
        return False
    return (
        reply.get("message_type") == FailedContainerRequest.model_fields["message_type"].default.value
        and bool(reply.get("command_id"))
        and reply.get("error_code") in HOST_FAULT_ERROR_CODES
    )


class FrameTooBig(Exception):
    def __init__(self, size: int):
        super().__init__(f"frame of {size} bytes exceeds {MAX_FRAME_BYTES}")
        self.size = size


class AuthenticationError(Exception):
    def __init__(self, reason: str, errors: list[Error]):
        self.reason = reason
        self.errors = errors


class ComputeClient:
    HEARTBEAT_PERIOD = 60
    draining: bool = False
    startup_create_scan_pending: bool = False
    # loop time until which this process is known to lead; set by _keep_connector_lead
    _lease_ends: float = float("inf")

    def __init__(
        self, keypair: bittensor.Keypair, compute_app_uri: str, container_service: ContainerService
    ):
        self.keypair = keypair
        self.ws: ClientConnection | None = None
        self.compute_app_uri = compute_app_uri
        self.compute_app_rest_api_uri = compute_app_uri.replace("wss", "https").replace("ws", "http")
        self.miner_drivers = asyncio.Queue()
        # the drivers not yet done, which a rollout's SIGTERM lets finish
        self.in_flight_drivers: set[asyncio.Future] = set()
        # command_id -> when this process accepted it (kept after it finishes, for the answer's lifetime): during the
        # drain, a command accepted here is answered only by its own run, whether still queued, running or done
        self.accepted_command_ids: dict[str, tuple[int, float]] = {}  # command id -> (runs still going, last end)
        # a reply popped from the queue whose send has not ended
        self.is_reply_being_sent = False
        # set by a rollout's SIGTERM: storage operations arriving now are left to the new leader (DAH-7696)
        self.draining = False
        # set by take_connector_lead; a SIGTERM before it has no lead to release
        self._lead_lock: aioredis.lock.Lock | None = None
        self._lead_task: asyncio.Task | None = None
        self.miner_driver_awaiter_task = asyncio.create_task(self.miner_driver_awaiter())
        # self.heartbeat_task = asyncio.create_task(self.heartbeat())
        self.container_service = container_service
        self.message_queue = OutgoingMessages()
        self.lock = asyncio.Lock()
        # pod id -> (resume count, create id) of a create the restart sweep runs again, read when that create is tracked
        self.resume_by_pod_id: dict[str, tuple[int, str]] = {}
        self._restart_reported_create_ids: dict[str, list[str]] = {}
        # (pod, executor) deleted while a create of theirs runs there: that create's late restart record is not written
        self.deleted_pod_ids: set[tuple[str, tuple[str, str]]] = set()
        # lium-io#1952: (pod_id, command_id) -> the first acceptance time of a create whose record has not landed yet,
        # reused by its retries and redeliveries so a redelivery never ranks an older dispatch above a newer one.
        # shortcut: only failed records leave an entry here (kept for a later redelivery); cap it if Redis outages grow it
        self.unrecorded_create_acceptances: dict[tuple[str, str], int] = {}
        # set by a start sweep that read the in-flight records; sent once, first on the next authenticated socket
        self.resumed_creates_report: ResumedCreatesReport | None = None
        # pod id -> command_id of each success replayed ahead of the report and not yet answered by its receipt
        self.report_awaiting: dict[str, str] = {}
        # a create the backend sent while the report waited: a later socket's report would fail it as lost
        self.create_accepted_while_report_pending = False
        # command_id -> the host check answering a kept reset a connector start cut off
        self.interrupted_reset_checks: dict[str, asyncio.Task] = {}

        self.logging_extra = {
            "validator_hotkey": self.my_hotkey(),
            "compute_app_uri": compute_app_uri,
        }

        # initiate handlers
        self.backup_handler = BackupHandler(self)

    def accepted_request_type(self) -> type[BaseServerRequest]:
        return BaseServerRequest

    def connect(self):
        """Create an awaitable/async-iterable websockets.connect() object"""
        logger.info(
            _m(
                "Connecting to backend app",
                extra=get_extra_info(self.logging_extra)
            )
        )
        return websockets.connect(
            self.compute_app_uri,
            ping_interval=WS_PING_INTERVAL,
            ping_timeout=WS_PING_TIMEOUT,
        )

    async def miner_driver_awaiter(self):
        """avoid memory leak by awaiting miner driver tasks"""
        while True:
            task = await self.miner_drivers.get()
            if task is None:
                return

            try:
                await task
            except Exception as exc:
                logger.error(
                    _m(
                        "Error occurred during driving a miner client",
                        extra=get_extra_info({
                            **self.logging_extra,
                            "error": str(exc)
                        }),
                    )
                )

    async def __aenter__(self):
        pass

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.miner_drivers.put(None)
        await self.miner_driver_awaiter_task
        # the drivers' creates replied before their key removal and session close; finish those too
        await create_steps_after_reply.wait_until_all_done()

        # Cleanup subtensor client
        if hasattr(self, 'subtensor_client'):
            await SubtensorClient.shutdown()

    def my_hotkey(self) -> str:
        return self.keypair.ss58_address

    async def run_forever(self) -> NoReturn:
        self.subtensor_client = await SubtensorClient.initialize(chain_reads_in_thread=True)
        await self.take_connector_lead()

        # before any command is accepted: a running claim no sweep handled would hold its command for good
        await self.check_interrupted_resets()
        self.startup_create_scan_pending = True
        asyncio.create_task(self.handle_send_messages())
        asyncio.create_task(self.subscribe_mesages_from_redis())
        asyncio.create_task(self.poll_rented_machines())
        asyncio.create_task(self.poll_executors_uptime())
        asyncio.create_task(self.poll_revenue_per_gpu_type())

        max_delay = 60

        while True:
            reconnect_delay = 1
            try:
                async for ws in self.connect():
                    try:
                        logger.info(
                            _m(
                                "Connected to backend app",
                                extra=get_extra_info(self.logging_extra),
                            )
                        )
                        await self.handle_connection(ws)
                    except websockets.ConnectionClosed as exc:
                        self.ws = None
                        logger.warning(
                            _m(
                                f"validator connection to backend app closed, reconnecting in {reconnect_delay}s...",
                                extra=get_extra_info(
                                    {
                                        **self.logging_extra,
                                        "retry_in": reconnect_delay,
                                        "error": str(exc),
                                    }
                                ),
                            )
                        )
                    except asyncio.CancelledError:
                        self.ws = None
                        logger.warning(
                            _m(
                                "Facilitator client received cancel, stopping",
                                extra=get_extra_info(self.logging_extra),
                            )
                        )
                        raise
                    except Exception as exc:
                        self.ws = None
                        logger.error(
                            _m(
                                "Error connecting to compute app, retrying...",
                                extra=get_extra_info(
                                    {
                                        **self.logging_extra,
                                        "error": str(exc),
                                        "retry_in": reconnect_delay,
                                    }
                                ),
                            ),
                            exc_info=True,
                        )
                        await asyncio.sleep(reconnect_delay)
                        reconnect_delay = min(reconnect_delay * 2, max_delay)
            except Exception:
                logger.error(
                    _m(
                        "Error connecting to compute app, retrying...",
                        extra=get_extra_info(self.logging_extra),
                    ),
                    exc_info=True,
                )

                await asyncio.sleep(reconnect_delay)
                reconnect_delay = min(reconnect_delay * 2, max_delay)

    async def handle_connection(self, ws: ClientConnection):
        """handle a single websocket connection"""
        await ws.send(AuthenticateRequest.from_keypair(self.keypair).model_dump_json())

        raw_msg = await ws.recv()
        try:
            response = Response.model_validate_json(raw_msg)
        except pydantic.ValidationError as exc:
            raise AuthenticationError(
                "did not receive Response for AuthenticationRequest", []
            ) from exc
        if response.status != "success":
            raise AuthenticationError("auth request received failed response", response.errors)

        # The old connector can still record a create until this socket authenticates.
        # Scan once, before handling any new work. A reconnect must not resume live creates.
        if self.startup_create_scan_pending:
            await self.fail_creates_cut_off_by_restart_until_done()
            self.startup_create_scan_pending = False

        if self.resumed_creates_report is not None and self.create_accepted_while_report_pending:
            # the backend fails a waiting create sent before THIS socket authenticated that is not listed, and listing
            # one still running would start it twice; unsent, the cut-off creates wait for retry_failed_pods as before
            logger.error(
                _m(
                    "Dropping the resumed-creates report: its socket closed before the receipts it waited on",
                    extra=get_extra_info({**self.logging_extra, "awaiting": sorted(self.report_awaiting)}),
                )
            )
            self.resumed_creates_report = None
        if (report := self.resumed_creates_report) is not None:
            # DAH-5380: saved successes go first. A delivered frame is not a handled one: a success whose handling
            # failed would leave its pod waiting and unlisted, so the report goes only once each one's receipt says
            # the backend applied it. No timeout: unsent, no pod is failed and retry_failed_pods is the backstop.
            self.report_awaiting = await self.resend_unacked_container_created(ws)
            await self._send_resumed_creates_report_once_answered(ws)

        self.ws = ws
        if report is None:
            await self.resend_unacked_container_created()
        sent_host_faults: set[str] = set()
        await self._resend_host_fault_failures(sent_host_faults)
        reconcile = asyncio.create_task(self._reconcile_host_fault_failures(sent_host_faults))
        try:
            async for raw_msg in ws:
                await self.handle_message(raw_msg)
                if self.resumed_creates_report is not None and self._answers_a_replayed_success(raw_msg):
                    await self._send_resumed_creates_report_once_answered(ws)
        finally:
            reconcile.cancel()

    def _answers_a_replayed_success(self, raw_msg: str | bytes) -> bool:
        """pops the success a rent-finished answers; one naming another dispatch of the pod answers nothing"""
        try:
            receipt = ExecutorRentFinishedRequest.model_validate_json(raw_msg)
        except pydantic.ValidationError:
            return False
        if receipt.message_type != ContainerRequestType.ExecutorRentFinished or receipt.create_command_id not in (
            "",
            self.report_awaiting.get(receipt.pod_id),
        ):
            return False
        return self.report_awaiting.pop(receipt.pod_id, None) is not None

    async def _send_resumed_creates_report_once_answered(self, ws: ClientConnection) -> None:
        if self.report_awaiting or (report := self.resumed_creates_report) is None:
            return
        report.sent_at = time.time()
        await ws.send(report.model_dump_json())
        self.resumed_creates_report = None
        self.create_accepted_while_report_pending = False

    async def _resend_host_fault_failures(self, sent: set[str] | None = None) -> None:
        """DAH-5592: the host-fault create failures of the last HOST_FAULT_FAILURE_RESEND_SECONDS, again on this socket.
        With `sent` (this socket's), only those not yet queued on it, and each is added.
        A failed Redis read raises: run_forever then reconnects and reads again, since nothing else would resend them."""
        raws = await self.container_service.redis_service.recent_host_fault_failures(
            settings.HOST_FAULT_FAILURE_RESEND_SECONDS
        )
        if sent is not None:
            sent.intersection_update(raws)  # an aged-out record is never read again, so the set stays bounded
        replies = []
        for raw in raws:
            if sent is not None:
                if raw in sent:
                    continue
                sent.add(raw)  # also an unreadable one: skipped once, not logged again each round
            try:
                replies.append(BaseValidatorResponse.parse(raw))
            except Exception:  # one unreadable record is skipped, not retried by reconnecting forever
                logger.exception(_m("Skipped an unreadable kept host-fault create failure", extra=self.logging_extra))
        if not replies:
            return
        async with self.lock:
            for reply in replies:
                if reply not in self.message_queue:
                    self.message_queue.append(reply)

    async def _reconcile_host_fault_failures(self, sent: set[str]) -> None:
        """F-287/F-291: a host-fault failure kept after this socket's connect-time resend (a draining connector's
        reboot) goes out on this socket within HOST_FAULT_RECONCILE_SECONDS, read from the kept record itself, not
        after the backend's reboot timeout left the pod billed. A failed read is retried next round."""
        while True:
            # shorter than the time a failure is kept, so none ages out between two re-reads
            await asyncio.sleep(min(HOST_FAULT_RECONCILE_SECONDS, settings.HOST_FAULT_FAILURE_RESEND_SECONDS / 2))
            try:
                await self._resend_host_fault_failures(sent)
            except Exception:
                logger.exception(_m("Could not re-read kept host-fault create failures", extra=self.logging_extra))

    async def subscribe_mesages_from_redis(self):
        validator_hotkey = self.my_hotkey()

        while True:
            pubsub = None
            try:
                pubsub = await self.container_service.redis_service.subscribe(
                    MACHINE_SPEC_CHANNEL,
                    STREAMING_LOG_CHANNEL,
                    INSPECTOR_EVENT_CHANNEL,
                    RESET_VERIFIED_JOB_CHANNEL,
                    NORMALIZED_SCORE_CHANNEL,
                    GPU_ESTIMATES_CHANNEL,
                    POD_STATES_CHANNEL,
                )
                async for message in pubsub.listen():
                    try:
                        channel = message['channel'].decode('utf-8')
                        data = json.loads(message['data'])
                    except Exception:
                        continue

                    logger.info(
                        _m(
                            'Received message from redis',
                            extra=get_extra_info({
                                **self.logging_extra,
                                "channel": channel,
                            }),
                        )
                    )

                    if channel == MACHINE_SPEC_CHANNEL:
                        logger.info(
                            _m(
                                "Received machine specs from redis",
                                extra=get_extra_info({
                                    **self.logging_extra,
                                    "job_batch_id": data['job_batch_id'],
                                    "miner_hotkey": data["miner_hotkey"],
                                    "executor_uuid": data["executor_uuid"],
                                    "actual_score": data["score"],
                                    "synthetic_job_score": data["synthetic_job_score"],
                                }),
                            )
                        )
                        specs = ExecutorSpecRequest(
                            specs=data["specs"],
                            score=data["score"],
                            synthetic_job_score=data["synthetic_job_score"],
                            log_status=data["log_status"],
                            job_batch_id=data['job_batch_id'],
                            netuid=data.get("netuid"),
                            scored_at=data.get("scored_at"),
                            incentive=data.get("incentive"),
                            incentive_rented=data.get("incentive_rented"),
                            incentive_idle=data.get("incentive_idle"),
                            incentive_source=data.get("incentive_source"),
                            node_state_at_cycle=data.get("node_state_at_cycle"),
                            incentive_formula_version=data.get("incentive_formula_version"),
                            incentive_formula_inputs=data.get("incentive_formula_inputs"),
                            log_text=data["log_text"],
                            validation_event=data.get("validation_event"),
                            incentive_reasons=data.get("incentive_reasons"),
                            miner_hotkey=data["miner_hotkey"],
                            miner_coldkey=data["miner_coldkey"],
                            validator_hotkey=validator_hotkey,
                            executor_uuid=data["executor_uuid"],
                            executor_ip=data["executor_ip"],
                            executor_port=data["executor_port"],
                            executor_ssh_port=data["executor_ssh_port"],
                            price_per_gpu=data["price_per_gpu"],
                            collateral_deposited=data["collateral_deposited"],
                            ssh_pub_keys=data["ssh_pub_keys"],
                            tee_type=data.get("tee_type"),
                            attestation_digest=data.get("attestation_digest"),
                            tdx_attestation_passed=data.get("tdx_attestation_passed"),
                            gpu_attestation_passed=data.get("gpu_attestation_passed"),
                            executor_image=data.get("executor_image"),
                            sent_at=data.get("sent_at"),
                            batch_total=data.get("batch_total"),
                            availability_errors=data.get("availability_errors"),
                            pod_states=data.get("pod_states"),
                            pod_ssh=data.get("pod_ssh"),
                            host_runtime_fault=data.get("host_runtime_fault"),
                            kernel_gpu_uuids_read=data.get("kernel_gpu_uuids_read"),
                            sysbox_daemon_down=data.get("sysbox_daemon_down"),
                            rented_pod_faults=data.get("rented_pod_faults"),
                            rental_held_failures=data.get("rental_held_failures"),
                            idle_checks_passed=data.get("idle_checks_passed"),
                            check_started_at=data.get("check_started_at"),
                            ssh_host_key=data.get("ssh_host_key"),
                        )

                        async with self.lock:
                            self.message_queue.append(specs)
                    elif channel == POD_STATES_CHANNEL:
                        # DAH-3338: one chunk of the cycle's container states, published after the spec
                        report = PodStatesReport(
                            validator_hotkey=validator_hotkey,
                            miner_hotkey=data["miner_hotkey"],
                            executor_uuid=data["executor_uuid"],
                            job_batch_id=data["job_batch_id"],
                            chunk_index=data["chunk_index"],
                            chunk_total=data["chunk_total"],
                            pod_states=data["pod_states"],
                            check_started_at=data.get("check_started_at"),
                            sent_at=data.get("sent_at"),
                        )

                        async with self.lock:
                            self.message_queue.append(report)
                    elif channel == STREAMING_LOG_CHANNEL:
                        log_stream = LogStreamRequest(
                            logs=data["logs"],
                            miner_hotkey=data["miner_hotkey"],
                            validator_hotkey=validator_hotkey,
                            executor_uuid=data["executor_uuid"],
                            pod_id=data["pod_id"],
                        )

                        async with self.lock:
                            self.message_queue.append(log_stream)
                    elif channel == INSPECTOR_EVENT_CHANNEL:
                        inspector_event = InspectorEventRequest(
                            validator_hotkey=validator_hotkey,
                            miner_hotkey=data["miner_hotkey"],
                            executor_id=data["executor_id"],
                            job_batch_id=data["job_batch_id"],
                            pod_ids=data["pod_ids"],
                            outcome=data["outcome"],
                            reason_code=data["reason_code"],
                            report=data.get("report"),
                            error=data.get("error"),
                            context=data.get("context") or {},
                            pipeline_id=data.get("pipeline_id"),
                            trace_id=data.get("trace_id"),
                            when=data["when"],
                        )

                        async with self.lock:
                            self.message_queue.append(inspector_event)
                    elif channel == RESET_VERIFIED_JOB_CHANNEL:
                        # DAH-4658: the renter is resetting the node's GPUs, or did a moment ago; what a reset can
                        # cause is the renter's doing, never the provider's fault (an unreadable mark sends it)
                        evidence = ResetVerifiedJobEvidence.model_validate(data.get("evidence") or {})
                        reset_marks = (
                            self.container_service.redis_service,
                            data["miner_hotkey"],
                            data["executor_uuid"],
                            evidence.pod_id,
                        )
                        if reset_caused(data.get("check_id"), data.get("reason_code"), evidence) and (
                            await renter_gpu_reset_in_progress(*reset_marks)
                            or await renter_gpu_reset_recent(*reset_marks)
                        ):
                            logger.info(
                                _m(
                                    "Verified-job reset not sent: renter GPU reset in progress",
                                    extra=get_extra_info({
                                        **self.logging_extra,
                                        "miner_hotkey": data["miner_hotkey"],
                                        "executor_uuid": data["executor_uuid"],
                                        "check_id": data.get("check_id"),
                                    }),
                                )
                            )
                            continue
                        reset_request = ResetVerifiedJobRequest(
                            miner_hotkey=data["miner_hotkey"],
                            validator_hotkey=validator_hotkey,
                            executor_uuid=data["executor_uuid"],
                            reason=data["reason"],
                            reason_code=data.get("reason_code"),
                            check_id=data.get("check_id"),
                            evidence=data.get("evidence"),
                            unrented_only=data.get("unrented_only") is True,
                        )

                        async with self.lock:
                            self.message_queue.append(reset_request)
                    elif channel == NORMALIZED_SCORE_CHANNEL:
                        normalized_score = NormalizedScoreRequest(
                            normalized_scores=data["normalized_scores"],
                        )

                        async with self.lock:
                            self.message_queue.append(normalized_score)
                    elif channel == GPU_ESTIMATES_CHANNEL:
                        redis_service = self.container_service.redis_service
                        estimates = await redis_service.get_gpu_estimates()
                        if estimates:
                            async with self.lock:
                                self.message_queue.append(GpuEstimatesRequest(estimates=estimates))

            except Exception as exc:
                logger.error(
                    _m(
                        "Error: unknown",
                        extra=get_extra_info({
                            **self.logging_extra,
                            "error": str(exc),
                        }),
                    )
                )
            finally:
                # The connection goes back to the (bounded) pubsub pool only on aclose(); without
                # this every reconnect round leaked one, and the pool would drain within the hour.
                if pubsub is not None:
                    try:
                        await pubsub.aclose()
                    except Exception:
                        pass

            await asyncio.sleep(1)

    async def heartbeat(self):
        pass
        # while True:
        #     if self.ws is not None:
        #         try:
        #             await self.send_model(Heartbeat())
        #         except Exception as exc:
        #             msg = f"Error occurred while sending heartbeat: {exc}"
        #             logger.warning(msg)
        #     await asyncio.sleep(self.HEARTBEAT_PERIOD)

    @tenacity.retry(
        stop=tenacity.stop_after_attempt(3),
        wait=tenacity.wait_exponential(multiplier=1, exp_base=2, min=1, max=10),
        retry=tenacity.retry_if_exception_type(websockets.ConnectionClosed),
    )
    async def send_model(self, msg: DeliveryStamps):
        # stamped inside the retry so a message resent after a reconnect reports its own delay
        msg.forwarded_at = time.time()
        msg.queue_depth = len(self.message_queue)
        payload = msg.model_dump_json()
        size = len(payload.encode())
        if size > MAX_FRAME_BYTES:
            raise FrameTooBig(size)
        await self.ws.send(payload)

    async def handle_send_messages(self):
        while True:
            if self.ws is None:
                await asyncio.sleep(1)
                continue

            if len(self.message_queue) > 0:
                async with self.lock:
                    log_to_send = self.message_queue.pop(0)

                if log_to_send:
                    try:
                        self.is_reply_being_sent = True
                        await self.send_model(log_to_send)
                        # Registration and even a cached reply precede delivery. A rented pod's
                        # in-flight record alone never gets a reply from the restart sweep.
                        if _terminal_create_reply(log_to_send) and log_to_send.command_id:
                            if isinstance(log_to_send, FailedContainerRequest):
                                # A failure before dispatch never entered _run_create_job's cleanup.
                                self._queue_create_retirement(log_to_send.pod_id, f"create:{log_to_send.command_id}")
                                self._queue_create_retirement(log_to_send.pod_id, f"reboot:{log_to_send.command_id}")
                            else:
                                # Socket delivery is not the receipt. Only successes without
                                # a saved report (e.g. filler jobs) can retire at send time.
                                self._retire_create_in_background(
                                    log_to_send.pod_id,
                                    functools.partial(
                                        self.container_service.redis_service.retire_unsaved_reboot,
                                        log_to_send.pod_id, log_to_send.command_id,
                                    ),
                                )
                        elif isinstance(log_to_send, FailedContainerRequest) and log_to_send.command_id:
                            # RentingInProgress still needs restart recovery while the dispatch order lives.
                            self._retire_create_in_background(
                                log_to_send.pod_id,
                                functools.partial(
                                    self.container_service.redis_service.expire_declined_reboot,
                                    log_to_send.pod_id, log_to_send.command_id,
                                ),
                            )
                        elif getattr(log_to_send, "failure_step", None) == CREATE_CUT_OFF_BY_RESTART_STEP:
                            for create_id in self._restart_reported_create_ids.pop(log_to_send.pod_id, ()):
                                self._queue_create_retirement(log_to_send.pod_id, create_id)
                    except Exception as exc:
                        if isinstance(exc, FrameTooBig):
                            # checked before the send: requeued, it went first on every reconnect and closed each new
                            # socket with 1009. A 1009 close itself is not judged: it fails every later send too.
                            logger.error(
                                _m(
                                    "Dropped a message the backend refuses as too big",
                                    extra=get_extra_info({
                                        **self.logging_extra,
                                        "message_type": type(log_to_send).__name__,
                                        "executor_id": getattr(log_to_send, "executor_id", None),
                                        "miner_hotkey": getattr(log_to_send, "miner_hotkey", None),
                                        "size": exc.size,
                                    }),
                                )
                            )
                            continue
                        async with self.lock:
                            self.message_queue.insert(0, log_to_send)
                        logger.error(
                            _m(
                                "Error: message sent error",
                                extra=get_extra_info({
                                    **self.logging_extra,
                                    "error": str(exc),
                                }),
                            )
                        )
                    finally:
                        self.is_reply_being_sent = False
            else:
                self.message_queue.appended.clear()
                await self.message_queue.appended.wait()

    async def poll_rented_machines(self):
        while True:
            async with self.lock:
                logger.info(
                    _m(
                        "Request rented machines",
                        extra=get_extra_info(self.logging_extra),
                    )
                )
                self.message_queue.append(RentedMachineRequest())

                logger.info(
                    _m(
                        "Request duplicated machines",
                        extra=get_extra_info(self.logging_extra),
                    )
                )
                self.message_queue.append(DuplicateExecutorsRequest())

            await asyncio.sleep(10 * 60)

    async def poll_executors_uptime(self):
        while True:
            try:
                await self.get_executors_uptime()
            except Exception as exc:
                logger.error(
                    _m("Exception during get executors uptime from compute app", extra={**self.logging_extra, "error": str(exc)}),
                    exc_info=True
                )
            finally:
                await asyncio.sleep(20 * 60)

    async def poll_revenue_per_gpu_type(self):
        while True:
            async with self.lock:
                logger.info(
                    _m(
                        "Request revenue per gpu type",
                        extra=get_extra_info(self.logging_extra),
                    )
                )
                self.message_queue.append(RevenuePerGpuTypeRequest())

            await asyncio.sleep(10 * 60)  # poll every 10 mins

    async def get_executors_uptime(self):
        """Get executors uptime from compute app."""
        default_log_info = get_extra_info(self.logging_extra)
        start_time = time.time()
        async with trusted_session() as session:
            try:
                url = f"{self.compute_app_rest_api_uri}/executors"
                headers = {
                    'X-Validator-Signature': f"0x{self.keypair.sign(self.my_hotkey()).hex()}"
                }
                async with session.post(url, headers=headers, timeout=aiohttp.ClientTimeout(total=60)) as response:
                    if response.status != 200:
                        error_msg = await response.text()
                        logger.error(
                            _m("Failed to get executors uptime from compute app", extra={**default_log_info, "status": response.status, "response": error_msg}),
                        )
                        return

                    executors_json = await response.json()
                    executors = [ExecutorUptimeResponse(**executor) for executor in executors_json]
                    logger.info(
                        _m("Successfully got response from compute app", extra={**default_log_info, "status": len(executors), "time_cost": time.time() - start_time}),
                    )
                    # clean up old redis data
                    redis_service = self.container_service.redis_service
                    await redis_service.delete(EXECUTORS_UPTIME_PREFIX)
                    # need to store them into redis db.
                    for executor in executors:
                        await redis_service.add_executor_uptime(executor)

                    logger.info(
                        _m("Successfully stored executors uptime into redis", extra={**default_log_info, "time_cost": time.time() - start_time}),
                    )
            except Exception as exc:
                logger.error(
                    _m("Exception during get executors uptime from compute app", extra={**default_log_info, "error": str(exc)}),
                    exc_info=True
                )

    async def handle_message(self, raw_msg: str | bytes):
        """handle message received from facilitator"""
        try:
            response = Response.model_validate_json(raw_msg)
        except pydantic.ValidationError:
            pass
        else:
            if response.status != "success":
                logger.error(
                    _m(
                        "received error response from compute app",
                        extra=get_extra_info({
                            **self.logging_extra,
                            "response": str(response)
                        }),
                    )
                )
            return

        try:
            response: RentedMachineResponse = pydantic.TypeAdapter(RentedMachineResponse).validate_json(raw_msg)
        except pydantic.ValidationError:
            pass
        else:
            logger.info(
                _m(
                    "Rented machines",
                    extra=get_extra_info({
                        **self.logging_extra,
                        "machines": len(response.machines),
                        "banned_guids": len(response.banned_guids)
                    }),
                )
            )
            redis_service = self.container_service.redis_service
            await redis_service.replace_rented_machines(response.machines)
            await redis_service.set_banned_guids(response.banned_guids)
            return

        try:
            response: DuplicateExecutorsResponse = pydantic.TypeAdapter(DuplicateExecutorsResponse).validate_json(raw_msg)
        except pydantic.ValidationError:
            pass
        else:
            logger.info(
                _m(
                    "Duplicated executors",
                    extra=get_extra_info({
                        **self.logging_extra,
                        "executors": len(response.executors),
                        "rental_succeed_executors": len(response.rental_succeed_executors) if response.rental_succeed_executors else 0
                    }),
                )
            )

            # Reset duplicated machines
            redis_service = self.container_service.redis_service
            await redis_service.delete(DUPLICATED_MACHINE_SET)

            for _, details_list in response.executors.items():
                for detail in details_list:
                    executor_id = detail.get("executor_id")
                    miner_hotkey = detail.get("miner_hotkey")
                    await redis_service.sadd(
                        DUPLICATED_MACHINE_SET, f"{miner_hotkey}:{executor_id}"
                    )

            # Reset rental failed machines
            await redis_service.delete(RENTAL_SUCCEED_MACHINE_SET)
            if response.rental_succeed_executors:
                for executor_uuid in response.rental_succeed_executors:
                    await redis_service.sadd(
                        RENTAL_SUCCEED_MACHINE_SET, executor_uuid
                    )

            return

        try:
            response: RevenuePerGpuTypeResponse = pydantic.TypeAdapter(RevenuePerGpuTypeResponse).validate_json(raw_msg)
        except pydantic.ValidationError:
            pass
        else:
            logger.info(
                _m(
                    "RevenuePerGpuTypeResponse",
                    extra=get_extra_info({
                        **self.logging_extra,
                        "revenues": response.revenues
                    }),
                )
            )

            portions = {}
            redis_service = self.container_service.redis_service
            for gpu_type, revenue in response.revenues.items():
                prev_portion = await redis_service.get_portion_per_gpu_type(gpu_type)
                portion = prev_portion + settings.TIME_DELTA_FOR_EMISSION * (revenue - prev_portion)
                portions[gpu_type] = portion
                await redis_service.set_portion_per_gpu_type(gpu_type, portion)

            async with self.lock:
                self.message_queue.append(ScorePortionPerGpuTypeRequest(portions=portions))
            return

        try:
            req: GetEstimateRequest = pydantic.TypeAdapter(GetEstimateRequest).validate_json(raw_msg)
        except pydantic.ValidationError:
            pass
        else:
            await self._handle_get_estimate(req)
            return

        try:
            pydantic.TypeAdapter(ForcedValidationCycleRequest).validate_json(raw_msg)
        except pydantic.ValidationError:
            pass
        else:
            await self.handle_forced_validation_cycle()
            return

        try:
            recheck = pydantic.TypeAdapter(RecheckExecutorRequest).validate_json(raw_msg)
        except pydantic.ValidationError:
            pass
        else:
            await self.handle_recheck_executor(recheck)
            return

        try:
            awaited = pydantic.TypeAdapter(AwaitedGpuResets).validate_json(raw_msg)
        except pydantic.ValidationError:
            pass
        else:
            # awaited here, not in a task: the backend sends it before any reset on this socket, so it never races one
            with suppress(ConnectorLeadLost):  # what is left goes with the next connect's list
                await self.container_service.redis_service.keep_only_awaited_reset_answers(
                    frozenset(awaited.reset_command_ids), CONNECTOR_LEAD_LOCK_KEY, self._lead_lock.local.token
                )
            return

        try:
            job_request = self.accepted_request_type().parse(raw_msg)
        except Exception as ex:
            error_msg = "Invalid message received from backend"
            logger.error(
                _m(
                    error_msg,
                    extra=get_extra_info(
                        {
                            **self.logging_extra,
                            "error_type": type(ex).__name__,
                            "raw_message_length": len(raw_msg),
                        }
                    ),
                )
            )
            pass
        else:
            # past the lease another connector may lead: the renewal under way decides who runs this command
            loop = asyncio.get_running_loop()
            if not self.draining and loop.time() >= self._lease_ends:
                lead_settled = loop.create_future()
                self.track_in_flight_driver(lead_settled)  # a drain waits for this command, so the exit never drops it
                try:
                    while not self.draining and loop.time() >= self._lease_ends:
                        await asyncio.sleep(0.05)
                finally:
                    lead_settled.set_result(None)  # no await from here to the hand-back's own tracking
            if self.draining and isinstance(job_request, (BackupContainerRequest, RestoreContainerRequest)):
                # DAH-7696: a storage dispatch (SSH, then the helper start) may outlast what is left of the drain and be
                # cut halfway; left unstarted, the backend sends it again once the new leader authenticates
                logger.info(
                    _m(
                        "SIGTERM drain: storage operation left for the new leader",
                        extra=get_extra_info({**self.logging_extra, "request": type(job_request).__name__}),
                    )
                )
                return
            if self.draining and not isinstance(job_request, _NO_MINER_CALL_REQUESTS):
                # started now, it may outlast the drain and be cut with no reply; the new leader runs it instead. Tracked,
                # so the drain waits for its Redis reads and writes and the exit never cuts the hand-back
                self.track_in_flight_driver(asyncio.create_task(self._handle_during_drain(job_request)))
                return
            if isinstance(job_request, ContainerCreateRequest) and self.resumed_creates_report is not None:
                self.create_accepted_while_report_pending = True
            if job_request.command_id:
                self._note_accepted_command(job_request.command_id)
            command_accepted_ns.set(time.time_ns())  # the task below copies it
            task = None
            try:
                driver = self.miner_driver(job_request)
                if isinstance(job_request, ContainerCreateRequest) and job_request.command_id:
                    key = (job_request.pod_id, job_request.command_id)
                    accepted_ns = self.unrecorded_create_acceptances.setdefault(key, time.time_ns())
                    try:
                        recorded = await self._accept_create_dispatch(job_request, accepted_ns)
                    except ConnectorLeadLost:
                        driver.close()
                        driver = self._unstarted_after_lead_loss(job_request, None)
                    else:
                        if not recorded:
                            driver = self._accept_then_drive(job_request, accepted_ns, driver)
                        else:
                            self.unrecorded_create_acceptances.pop(key, None)
                task = asyncio.create_task(driver)
            finally:
                if task is None and job_request.command_id:  # cancelled before any run started: this is its end
                    self._end_accepted_command(job_request.command_id)
            if job_request.command_id:
                # every end of the run passes here: miner_driver's own end, a create given up or cancelled before it ran
                task.add_done_callback(lambda _t, cid=job_request.command_id: self._end_accepted_command(cid))
            self.track_in_flight_driver(task)
            await self.miner_drivers.put(task)
            return

    async def _handle_get_estimate(self, req: GetEstimateRequest):
        started_at = time.perf_counter()
        redis_service = self.container_service.redis_service
        snapshot_started_at = time.perf_counter()
        snapshot_data = await redis_service.get_incentive_snapshot()
        if snapshot_data is None:
            logger.warning(
                _m(
                    "No incentive snapshot available for estimate request",
                    extra=get_extra_info({**self.logging_extra, "request_id": req.request_id}),
                )
            )
            return
        try:
            snapshot = RentalPriceSnapshot.model_validate(snapshot_data)
        except Exception as exc:
            logger.error(
                _m(
                    "Failed to parse incentive snapshot for estimate request",
                    extra=get_extra_info({**self.logging_extra, "error": str(exc)}),
                )
            )
            return
        snapshot_extraction_ms = round((time.perf_counter() - snapshot_started_at) * 1000, 2)
        result = await estimate_executor(
            config=settings.incentive,
            redis_service=redis_service,
            snapshot=snapshot,
            params=ExecutorEstimateParams(
                gpu_model=req.gpu_model,
                gpu_count=req.gpu_count,
                is_rented=req.is_rented,
                gpu_splitting=req.gpu_splitting,
                gpu_splitting_min_count=req.gpu_splitting_min_count,
                sysbox_runtime=req.sysbox_runtime,
                collateral_deposited=req.collateral_deposited,
            ),
        )
        async with self.lock:
            self.message_queue.append(
                EstimateResponse(
                    request_id=req.request_id,
                    estimate=result.model_dump(),
                )
            )
        logger.info(
            _m(
                "Processed estimate request",
                extra=get_extra_info(
                    {
                        **self.logging_extra,
                        "request_id": req.request_id,
                        "gpu_model": req.gpu_model,
                        "snapshot_extraction_ms": snapshot_extraction_ms,
                        "total_processing_ms": round((time.perf_counter() - started_at) * 1000, 2),
                        "is_rented": req.is_rented,
                    }
                ),
            )
        )

    async def handle_forced_validation_cycle(self) -> None:
        """Start a validation cycle now instead of waiting for the next block window.

        Staging only. The backend gates the request too; this is the second gate, so a message
        that reaches a production validator does nothing.
        """
        if settings.DEPLOY_ENV == "PROD":
            logger.warning(
                _m(
                    "Forced validation cycle is disabled in production",
                    extra=get_extra_info(self.logging_extra),
                ),
            )
            return

        await self.container_service.redis_service.request_forced_validation_cycle()
        logger.info(_m("Forced validation cycle requested", extra=get_extra_info({})))

    async def handle_recheck_executor(self, req: RecheckExecutorRequest) -> None:
        """Queue a single-node check of one executor; the express lane picks it up."""
        extra = {**self.logging_extra, "executor_uuid": req.executor_id}
        try:
            executor_id = str(UUID(req.executor_id))
        except ValueError:
            logger.warning(_m("Recheck request with an invalid executor id", extra=get_extra_info(extra)))
            return
        await self.container_service.redis_service.request_executor_recheck(executor_id)
        logger.info(_m("Executor recheck queued", extra=get_extra_info(extra)))

    async def get_miner_axon_info(self, hotkey: str) -> bittensor.AxonInfo:
        # a cold cache reads the chain, which can hang: its expiry raises, and the caller answers the request with it
        miner = await self.subtensor_client.get_miner(hotkey, settings.MINER_LOOKUP_CHAIN_READ_TIMEOUT_SECONDS)
        return miner.axon_info

    def _note_accepted_command(self, command_id: str) -> None:
        """Recorded at acceptance, before any await, and kept while any run of it lasts and then as long as Redis
        keeps its answer: then a resend whose state read fails during the drain is known to be this process's own,
        from queued through done, however long the run takes."""
        horizon = time.monotonic() - settings.BACKEND_COMMAND_ANSWER_TTL_SECONDS
        for old in [cid for cid, (live, ended) in self.accepted_command_ids.items() if not live and ended < horizon]:
            del self.accepted_command_ids[old]
        live, _ = self.accepted_command_ids.get(command_id, (0, 0.0))
        self.accepted_command_ids[command_id] = (live + 1, 0.0)

    def _end_accepted_command(self, command_id: str) -> None:
        """Stamped when a run ends, however it ends: its answer lives from then on."""
        if command_id in self.accepted_command_ids:
            live, _ = self.accepted_command_ids[command_id]
            self.accepted_command_ids[command_id] = (live - 1, time.monotonic())

    async def _can_resume_create(self, request: ContainerCreateRequest) -> bool:
        if request.resume_on_restart is not None:
            return request.resume_on_restart
        # Older backends did not send the locked pod's dispatch intent.
        return not request.local_volume and request.pod_id not in await self.container_service.redis_service.rented_pod_ids()

    async def _unstarted_after_lead_loss(self, request: BaseServerRequest, claim: str | None) -> None:
        # The backend resends a pending create, but never a reboot/edit of an existing pod.
        # A previous claim attempt may have landed before its reply was lost. Release only our
        # unstarted claim, and leave any other run or cached answer to the normal duplicate path.
        service = self.container_service.redis_service
        command_id = request.command_id
        if claim is not None:
            await self._until_stored(
                f"release unstarted backend command {command_id}",
                lambda: service.update_backend_command(command_id, claim, "", 0),
            )
        if not isinstance(request, (ContainerCreateRequest, AddSshPublicKeyRequest)):
            return
        if isinstance(request, ContainerCreateRequest) and await self._until_stored(
            "identify an unstarted create", lambda: self._can_resume_create(request)
        ):
            return
        existing = await self._until_stored(
            f"check superseded command {command_id}", lambda: service.get_backend_command(command_id)
        )
        if existing is not None:
            await self._handle_backend_command_duplicate(request, existing)
            return
        await self._reply_drain_failure(request)

    async def miner_driver(self, job_request: BaseServerRequest):
        if not job_request.command_id:
            return await self._run_miner_job(job_request)
        if not isinstance(job_request, ContainerCreateRequest):
            return await self._run_backend_command(job_request)
        # A delete must find the create even while the claim or reboot lookup is retrying.
        pod_id, executor = job_request.pod_id, executor_key(job_request)
        async with self._create_result_after_registry():
            with inflight_creates.track(pod_id, executor, job_request.command_id):
                try:
                    return await self._run_backend_command(job_request)
                finally:
                    if inflight_creates.is_only_create(pod_id, executor):
                        self.deleted_pod_ids.discard((pod_id, executor))

    async def _run_backend_command(self, job_request: BaseServerRequest):
        command_id = job_request.command_id
        redis_service = self.container_service.redis_service
        # kept until the backend's receipt or the pod's delete: a resend after any outage replays, never re-runs
        kept = isinstance(job_request, ResetPodGpuRequest) and job_request.answer_until_receipt
        claim = BackendCommand(
            # kept so that a run a connector start cuts off can still be checked on its host and answered
            state="finished" if kept else "running", owner=uuid4().hex, kept=kept, active_reset=kept,
            request=job_request.model_dump_json() if kept else None,
        ).model_dump_json()
        while True:
            try:
                existing = await redis_service.claim_backend_command(
                    command_id, claim, CONNECTOR_LEAD_LOCK_KEY, self._lead_lock.local.token,
                    job_request.pod_id if kept else None,
                )
                break
            except ConnectorLeadLost as exc:
                if not self._may_retake_lead(exc):
                    logger.warning(_m(
                        "Backend command not run: this connector does not hold the lead",
                        extra=get_extra_info({**self.logging_extra, "command_id": command_id}),
                    ))
                    await self._unstarted_after_lead_loss(job_request, claim)
                    return None
            except (redis.exceptions.RedisError, ConnectionError, TimeoutError):
                # any Redis failure, a server rejection (OOM, busy, read-only) included, is recoverable: never answered
                # here, since a resend would then run what was answered not run. Retried with the same claim and owner
                # token: one that landed with its reply lost is found this run's, so its answer is stored for a resend
                logger.exception("Failed to claim backend command %s; retrying", command_id)
            except Exception:
                # a fault in the claim's own code fails the same way on every resend: not retried and not run, but
                # answered, so the backend never waits on a command with no outcome
                logger.exception("Backend command %s not run: its claim failed", command_id)
                await self._reply_not_started(
                    job_request, "The validator could not record the request; nothing was changed. Please try again.",
                    FailedContainerErrorCodes.ExceptionError,
                )
                return None
            await asyncio.sleep(BACKEND_CREATE_TRACKING_RETRY_SECONDS)
        if existing is not None:
            return await self._handle_backend_command_duplicate(job_request, existing)
        if kept and command_id in redis_service.retired_resets:
            # a copy that waited here until even the retired answer expired: the backend has the result, so no run and
            # no reply
            await self._unstarted_after_lead_loss(job_request, claim)
            return None
        # A retry can outlast the lease. Check ownership after the lookup, before dispatch.
        reboot = False
        if isinstance(job_request, ContainerCreateRequest):
            async def lookup() -> bool:
                if inflight_creates.is_cancelled(job_request.pod_id, executor_key(job_request)):
                    return False
                return await redis_service.accepted_reboot(job_request.pod_id, command_id)

            reboot = await self._until_stored(f"read accepted reboot {command_id}", lookup)
        # a connector that lost the lead, or a claim a new leader's start cut off, runs nothing: the run is the new
        # leader's to answer
        while True:
            lead_lasts_until = await self._until_stored(
                f"check the claim of backend command {command_id}", lambda: self._holds_command(command_id, claim)
            )
            if lead_lasts_until is None or time.monotonic() < lead_lasts_until:
                break
            # a held reply that arrived after the lead it read could lapse proves neither: the keeper may have renewed
            # the lead meanwhile, so only a fresh answer runs or releases the command
        if lead_lasts_until is None:
            logger.warning(_m(
                "Backend command superseded before its run: not run",
                extra=get_extra_info({**self.logging_extra, "command_id": command_id}),
            ))
            await self._unstarted_after_lead_loss(job_request, claim)
            return None

        responses: list[str] = []
        token = command_responses.set(responses)
        # a kept answer is published only once stored: a receipt for it must never find the claim still running
        held: list | None = [] if kept else None
        held_token = _held_kept_answers.set(held)
        succeeded = False
        try:
            if isinstance(job_request, ContainerCreateRequest) and inflight_creates.is_cancelled(
                job_request.pod_id, executor_key(job_request)
            ):
                # Cache the cancellation so a resend cannot recreate the deleted pod.
                await self._reply_not_started(
                    job_request, "The pod was deleted before creation started.", FailedContainerErrorCodes.ExceptionError
                )
                succeeded = True
                return None
            result = await self._run_miner_job(job_request, reboot=reboot)
            succeeded = True
            return result
        finally:
            _held_kept_answers.reset(held_token)
            command_responses.reset(token)
            # A failure without any answer releases the claim so a retry can run.
            value = (
                BackendCommand(state="finished", responses=responses).model_dump_json()
                if succeeded or responses
                else ""
            )

            async def finish() -> None:
                # a claim left running holds its command for good, so the end is stored before the command counts as
                # done
                # Reuse the interrupted-run path for an indeterminate stop.
                # It opens a fresh trusted connection and never repeats the reset.
                pending = (
                    held and isinstance(held[-1], PodGpuResetResult)
                    and held[-1].pod_stopped is not False
                    and not held[-1].ok and not held[-1].container_restarted and not held[-1].stopped_by_reset
                    and await self._until_stored(
                        f"check pending stop {command_id}", lambda: redis_service.get(f"reset_stop_pending:{command_id}")
                    )
                )
                final = value
                if pending:
                    final = BackendCommand(
                        state="finished", owner=CUT_OFF_OWNER, kept=True, request=job_request.model_dump_json()
                    ).model_dump_json()
                stored = await self._until_stored(
                    f"finish backend command {command_id}",
                    lambda: redis_service.update_backend_command(
                        command_id, claim, final, 0 if kept else settings.BACKEND_COMMAND_ANSWER_TTL_SECONDS
                    ),
                )
                # a claim taken from this run (a connector start cut it off) has its answer from the new leader only
                if pending and stored:
                    self._check_interrupted_reset(command_id, job_request)
                elif held and stored:
                    async with self.lock:
                        for message in held:
                            self.message_queue.append(message)

            # an outer frame still holds this create's result: it stores finished once the create left the registry
            if (finishes := _finishes_after_held_results.get()) is not None:
                finishes.append(finish)
            else:
                await finish()

    def _may_retake_lead(self, exc: ConnectorLeadLost) -> bool:
        """Nobody leads and the lead keeper has not given up: it takes the lead again or hands it back."""
        return isinstance(exc, ConnectorLeadLapsed) and not self.draining

    async def _holds_command(self, command_id: str, value: str) -> float | None:
        """holds_backend_command under this connector's lead; raises, to be asked again, while it may be retaken."""
        try:
            return await self.container_service.redis_service.holds_backend_command(
                command_id, value, CONNECTOR_LEAD_LOCK_KEY, self._lead_lock.local.token
            )
        except ConnectorLeadLapsed as exc:
            if self._may_retake_lead(exc):
                raise
            return None

    async def _until_stored(self, what: str, store: Callable[[], Awaitable[T]]) -> T:
        """Retries an owner-checked Redis write until it lands; a repeat after a lost reply changes nothing."""
        while True:
            try:
                return await store()
            except Exception:
                logger.exception("Failed to %s; retrying", what)
                await asyncio.sleep(BACKEND_CREATE_TRACKING_RETRY_SECONDS)

    def _check_interrupted_reset(self, command_id: str, request: ResetPodGpuRequest) -> None:
        """One host check per interrupted reset in this process, kept referenced until it ends."""
        if command_id in self.interrupted_reset_checks:
            return
        task = asyncio.create_task(self._answer_interrupted_reset(command_id, request))
        self.interrupted_reset_checks[command_id] = task
        task.add_done_callback(lambda _: self.interrupted_reset_checks.pop(command_id, None))

    async def _answer_interrupted_reset(self, command_id: str, request: ResetPodGpuRequest) -> None:
        """Store and send one replayable answer: the finished reset, else a failure with the settled host state or, on
        timeout, an unknown outcome."""
        redis_service = self.container_service.redis_service
        lead = (CONNECTOR_LEAD_LOCK_KEY, self._lead_lock.local.token)
        check = InterruptedResetCheck.model_validate(request.model_dump())
        extra = get_extra_info({**self.logging_extra, "command_id": command_id, "pod_id": request.pod_id})
        # Bound each host check. Once a stop may have been sent, only a settled
        # host read can complete recovery. A receipt or delete ends the wait.
        while True:
            try:
                async with asyncio.timeout(settings.INTERRUPTED_RESET_CHECK_TIMEOUT_SECONDS):
                    while True:
                        raw = await self._until_stored(
                            f"read interrupted reset {command_id}",
                            lambda: redis_service.get(f"{BACKEND_COMMAND_PREFIX}{command_id}"),
                        )
                        held = BackendCommand.model_validate_json(raw) if raw else None
                        if held is None or held.owner != CUT_OFF_OWNER or held.responses:
                            return  # answered, or dropped by its receipt or the pod's delete
                        # Successive leaders can hold byte-identical interrupted records.
                        until = await self._until_stored(
                            "check recovery ownership",
                            lambda: self._holds_command(command_id, raw),
                        )
                        if until is None:
                            return
                        if time.monotonic() >= until:
                            continue
                        try:
                            miner = await self.get_miner_axon_info(check.miner_hotkey)
                            check.miner_address, check.miner_port = miner.ip, miner.port
                            result = await self.container_service.handle_container(check)
                        except Exception:
                            logger.exception(_m("Interrupted GPU reset check failed", extra=extra))
                            result = None
                        if isinstance(result, ResetRunCheck):
                            break
                        logger.info(_m("Interrupted GPU reset not confirmed ended on the host: checked again", extra=extra))
                        await asyncio.sleep(BACKEND_CREATE_TRACKING_RETRY_SECONDS)
            except TimeoutError:
                result = None
            # Only a confirmed stop writes progress. A running host alone cannot prove a restart.
            progress = await self._until_stored(
                f"read reset progress {command_id}", lambda: redis_service.get(f"reset_progress:{command_id}")
            )
            if result is not None:
                # Progress may have arrived after the mount check. Recheck with
                # that evidence rather than counting an unmounted pod as restarted.
                if result.mount_missing and progress is not None:
                    await asyncio.sleep(BACKEND_CREATE_TRACKING_RETRY_SECONDS)
                    continue
                break
            if progress is None and not await self._until_stored(
                f"check pending stop {command_id}", lambda: redis_service.get(f"reset_stop_pending:{command_id}")
            ):
                break
            await asyncio.sleep(BACKEND_CREATE_TRACKING_RETRY_SECONDS)
        stopped = progress is not None or (result is not None and result.stopped_by_reset)
        saved = json.loads(progress) if progress is not None else {"gpus": [], "restarted": False}
        gpus = saved["gpus"]
        # saved after the start of a reset that went well: only the run's answer was cut off
        finished = saved["restarted"] and result is not None and result.container_running
        answer = PodGpuResetResult(
            miner_hotkey=request.miner_hotkey,
            executor_id=request.executor_id,
            pod_id=request.pod_id,
            workload_kind=request.workload_kind,
            request_id=request.request_id,
            ok=finished,
            # the code an old validator and the backend already read as "the reset's effect on the pod is not known"
            error_code=None if finished else GpuResetErrorCode.ExecutorUnreachable,
            # A confirmed stop followed by a running host proves a restart. So does a saved one: a pod down since then
            # stopped for another reason, and is not billed as left down by this reset.
            container_restarted=saved["restarted"] or (stopped and result is not None and result.container_running),
            detail=None if finished else "reset interrupted and not run again; " + (
                "the outcome is unknown because the host check timed out"
                if result is None else "the container is now " + ("running" if result.container_running else "stopped")
            ),
            # Saved progress proves a stop, but a timeout cannot establish whether the pod stayed down.
            pod_stopped=True if stopped and result is not None else None,
            stopped_by_reset=stopped,
            gpus=gpus,
        ).model_dump_json()
        stored = await self._until_stored(
            f"answer interrupted reset {command_id}", lambda: redis_service.answer_cut_off_reset(command_id, answer, *lead)
        )
        if stored is None:
            return  # dropped or superseded during the check
        replies = [BaseValidatorResponse.parse(raw) for raw in stored.responses]
        while True:
            until = await self._until_stored(
                "check recovery publication",
                lambda: self._holds_command(command_id, stored.model_dump_json()),
            )
            if until is None:
                return
            async with self.lock:
                # A renewal can outlast the lease observed before a slow reply or lock wait.
                if time.monotonic() < until:
                    for reply in replies:
                        self.message_queue.append(reply)
                    return

    async def _handle_backend_command_duplicate(
        self, job_request: BaseServerRequest, existing: BackendCommand
    ) -> None:
        """A finished command is never run again: its cached answer is replayed, and one that cannot be decoded is
        answered with a failure that does not claim nothing changed (the command ran)."""
        command_id = job_request.command_id
        if existing.owner == CUT_OFF_OWNER and not existing.responses:
            # never run again: answered by its host check (this resend's request serves a record stored without one),
            # and that stored answer is what later resends replay
            if isinstance(job_request, ResetPodGpuRequest):
                self._check_interrupted_reset(command_id, job_request)
            return
        if not existing.running:
            try:
                replies = [BaseValidatorResponse.parse(raw) for raw in existing.responses]
            except Exception:
                logger.exception(_m(
                    "Backend command reply replay failed; answered as failed, not run again",
                    extra=get_extra_info({**self.logging_extra, "command_id": command_id}),
                ))
                await self._reply_not_started(
                    job_request,
                    "The command already ran, but its answer could not be read; it was not run again",
                    FailedContainerErrorCodes.ExceptionError,
                )
                return
            for reply in replies:
                if isinstance(reply, FailedContainerRequest | ContainerDeleted):
                    # the cache key is the send it answers; a reply cached before the echo has none (DAH-7216, DAH-7723)
                    reply.command_id = command_id
            async with self.lock:
                for reply in replies:
                    self.message_queue.append(reply)
        else:
            logger.info(
                _m(
                    "Ignoring running backend command duplicate",
                    extra=get_extra_info({
                        **self.logging_extra,
                        "command_id": command_id,
                        "request_type": job_request.message_type.value,
                    }),
                )
            )

    async def _run_miner_job(
        self,
        job_request: ContainerCreateRequest
        | ContainerDeleteRequest
        | ContainerStopRequest
        | ContainerStartRequest
        | AddSshPublicKeyRequest
        | RemoveSshPublicKeysRequest
        | ExecutorRentFinishedRequest
        | GetPodLogsRequestFromServer
        | AddDebugSshKeyRequest
        | BackupContainerRequest
        | RestoreContainerRequest
        | InstallJupyterServerRequest
        | ResetPodGpuRequest
        | LockPodGpuClocksRequest,
        *,
        reboot: bool = False,
    ):
        # DAH-2728: track the create from the moment this task picks it up. The axon lookup below
        # fetches the whole miner set on a cold cache, so a delete arriving seconds later can sail
        # past it and find nothing to cancel — and the create it raced then orphans its container.
        # DAH-6531: a node-left delete may be refused (another host, or a create of the pod running), so it leaves the
        # source create's records alone; that create retires its own record on exit
        if isinstance(job_request, ContainerDeleteRequest) and not isinstance(
            job_request, ContainerDeleteOnNodeLeftRequest
        ):
            try:
                await self.container_service.redis_service.drop_kept_reset_answers_of_pod(job_request.pod_id)
            except Exception:
                logger.exception("Failed to drop the kept GPU reset answers of pod %s", job_request.pod_id)
            # DAH-5437: the renter deleted this pod; a connector restart must not resume its in-flight create
            executor = executor_key(job_request)
            if inflight_creates.is_running(job_request.pod_id, executor):
                self.deleted_pod_ids.add((job_request.pod_id, executor))
            await self._retire_backend_create_records_of_pod(job_request.pod_id, executor)
        if not isinstance(job_request, ContainerCreateRequest):
            return await self._drive_miner_job(job_request)
        executor = executor_key(job_request)
        async with self._create_result_after_registry():
            return await self._run_create_job(job_request, executor, reboot=reboot)

    @asynccontextmanager
    async def _create_result_after_registry(self):
        """Queues the create's result once its in-flight record is gone (the outermost tracking frame flushes). The
        backend answers a late create from a node the pod left with a delete there, which a create of the pod still
        registered on that node refuses; its record retirement alone took long enough for that."""
        if _held_create_results.get() is not None:
            yield
            return
        held: list = []
        token = _held_create_results.set(held)
        finishes: list = []
        finishes_token = _finishes_after_held_results.set(finishes)
        _held_create_result_lists[id(held)] = held
        try:
            yield
        finally:
            _held_create_results.reset(token)
            _finishes_after_held_results.reset(finishes_token)
            try:
                # finished is stored before the result can be sent, and only now that the create left the registry:
                # a restart after the send never runs the create again, and a duplicate never replays it while tracked
                for finish in finishes:
                    await finish()
                if held:
                    recorded = command_responses.set(None)  # kept for replay when held
                    try:
                        async with self.lock:
                            for message in held:
                                self.message_queue.append(message)  # append wakes the send loop
                    finally:
                        command_responses.reset(recorded)
            finally:
                # no await since the lock was released: the dedup always finds the result in the queue or here
                _held_create_result_lists.pop(id(held), None)

    async def _run_create_job(self, job_request: ContainerCreateRequest, executor, *, reboot: bool = False):
        with inflight_creates.track(job_request.pod_id, executor):
            redis_service = self.container_service.redis_service
            pod_id = job_request.pod_id
            fresh_id = f"create:{job_request.command_id}" if job_request.command_id else uuid4().hex
            resumes, create_id = self.resume_by_pod_id.pop(pod_id, (0, fresh_id))
            if reboot:
                create_id = f"reboot:{job_request.command_id}"

            async def add() -> None:
                if (pod_id, executor) in self.deleted_pod_ids:
                    return  # a delete that landed first already removed the record; writing it now would undo that
                await redis_service.add_inflight_backend_create(
                    pod_id,
                    job_request.miner_hotkey,
                    job_request.executor_id,
                    job_request.workload_kind,
                    create_id,
                    resumes=resumes,
                    resume_on_restart=job_request.resume_on_restart,
                )

            retrying = None
            if not reboot and not await self._write_backend_create_record(pod_id, add):
                retrying = asyncio.ensure_future(self._retry_backend_create_record(pod_id, add))
            create_id_token = renter_create_id.set(create_id)  # the create lock's owner, see executor_create_exclusion
            resumed_token = resumed_create.set(resumes > 0)
            try:
                return await self._drive_miner_job(job_request)
            finally:
                resumed_create.reset(resumed_token)
                renter_create_id.reset(create_id_token)
                if retrying is not None:
                    retrying.cancel()
                    await asyncio.wait({retrying})
                if not reboot:
                    await self._retire_backend_create_record(pod_id, create_id)
                if inflight_creates.is_only_create(pod_id):
                    self.deleted_pod_ids.discard((pod_id, executor))

    async def _accept_create_dispatch(self, job_request: ContainerCreateRequest, accepted_ns: int) -> bool:
        """lium-io#1952: placed by the time its message was taken, before the create runs, so an older dispatch delayed
        on its way to its mark can neither drop nor overwrite a newer one's saved success. False when Redis failed."""
        try:
            service = self.container_service.redis_service
            reboot = not await self._can_resume_create(job_request)
            # Register before claiming the command. A resumed create already has a counted record.
            create = None
            if reboot or job_request.pod_id not in self.resume_by_pod_id:
                create = InflightBackendCreate(
                    miner_hotkey=job_request.miner_hotkey, executor_id=job_request.executor_id,
                    workload_kind=job_request.workload_kind, started_at_unix_seconds=accepted_ns // 1_000_000_000,
                    resume_on_restart=job_request.resume_on_restart,
                    create_id=f"reboot:{job_request.command_id}" if reboot else f"create:{job_request.command_id}",
                )
            await service.accept_create_dispatch(
                job_request.pod_id, job_request.command_id, accepted_ns, create,
                # A resumable create must still reach the successor's startup report.
                (CONNECTOR_LEAD_LOCK_KEY, self._lead_lock.local.token) if reboot else None,
            )
            return True
        except ConnectorLeadLost as exc:
            if self._may_retake_lead(exc):
                return False  # recorded once the lead is retaken, see _accept_then_drive
            self.unrecorded_create_acceptances.pop((job_request.pod_id, job_request.command_id), None)
            raise
        except Exception as exc:
            logger.warning(
                _m(
                    "Could not record the pod's current create dispatch",
                    extra=get_extra_info({**self.logging_extra, "pod_id": job_request.pod_id, "error": str(exc)}),
                )
            )
            return False

    async def _accept_then_drive(self, job_request: ContainerCreateRequest, accepted_ns: int, driver):
        """The create runs only once its acceptance is recorded: unrecorded, its success could never be saved over the
        older dispatch still current. Still failing, the create does not run and takes no command claim, so the
        backend's resend of it runs. Tracked as in flight from the start, so a delete during the waits cancels it
        instead of answering "deleted" before the create runs and recreates the container."""
        pod_id = job_request.pod_id
        # this frame's tracking outlives the driver's: the result is queued once it ends too
        async with self._create_result_after_registry():
            with inflight_creates.track(pod_id, executor_key(job_request), job_request.command_id):
                for delay in CREATE_DISPATCH_RECORD_RETRY_DELAYS:
                    with suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(inflight_creates.wait_cancelled(pod_id), delay)
                    if inflight_creates.is_cancelled(pod_id):
                        driver.close()
                        logger.info(
                            _m(
                                "Create not run: the pod was deleted while its dispatch was being recorded",
                                extra=get_extra_info({**self.logging_extra, "pod_id": pod_id}),
                            )
                        )
                        return None
                    try:
                        recorded = await self._accept_create_dispatch(job_request, accepted_ns)
                    except ConnectorLeadLost:
                        driver.close()
                        return await self._unstarted_after_lead_loss(job_request, None)
                    if recorded:
                        self.unrecorded_create_acceptances.pop((pod_id, job_request.command_id), None)
                        return await driver
        driver.close()
        raise RuntimeError(f"create of pod {pod_id} not run: its dispatch could not be recorded")

    async def _keep_until_rent_finished(self, created: ContainerCreated) -> None:
        """DAH-5380: a backend restart can close the socket right after the send, losing the report and leaving the
        pod PENDING; kept until rent-finished (remove_pending_pod) so the next connection resends it."""
        redis_service = self.container_service.redis_service
        try:
            # a filler's flag is already cleared here: the backend sends it no rent-finished
            if await redis_service.renting_in_progress(created.miner_hotkey, created.executor_id, created.pod_id):
                await redis_service.save_container_created_of_current_dispatch(
                    created.miner_hotkey, created.executor_id, created.pod_id, created.command_id, created.model_dump_json()
                )
        except Exception as exc:  # best-effort: losing it only loses the resend
            self._log_unacked_container_created_error(created.pod_id, exc)

    async def _replayable_success(self, pod_id: str, message_json: str, command_id: str | None = None) -> bool:
        """a saved ContainerCreated the next reconnect will resend: readable and its pod still pending"""
        try:
            created = ContainerCreated.model_validate_json(message_json)
        except pydantic.ValidationError:
            return False
        if command_id is not None and created.command_id != command_id:
            return False
        return await self.container_service.redis_service.renting_in_progress(created.miner_hotkey, created.executor_id, pod_id)

    async def resend_unacked_container_created(self, ws=None) -> dict[str, str]:
        """ws given: each one is sent on it now, not queued, ahead of the ResumedCreatesReport; a Redis error then
        raises, so the report waits for the next socket instead of failing a create whose replay could not be read.
        Returns pod id -> command_id of each one sent or queued."""
        redis_service = self.container_service.redis_service
        try:
            unacked = await redis_service.unacked_container_created()
        except Exception as exc:
            self._log_unacked_container_created_error(None, exc)
            if ws is not None:
                raise
            return {}
        sent: dict[str, str] = {}
        for pod_id, message_json in unacked.items():
            try:
                created = ContainerCreated.model_validate_json(message_json)
            except pydantic.ValidationError as exc:
                # unreadable: the startup sweep did not count it as a replay either, so the report lists the create
                self._log_unacked_container_created_error(pod_id, exc)
                continue
            try:
                if not await redis_service.renting_in_progress(created.miner_hotkey, created.executor_id, pod_id):
                    # Keep the saved result for the restart sweep to restore after a startup wipe.
                    if (
                        created.command_id and created.pod_id == pod_id
                        and await redis_service.accepted_reboot(pod_id, created.command_id)
                        and await redis_service.current_create_dispatch(pod_id) == created.command_id
                    ):
                        continue
                    # the pending flag expired or was wiped: the backend no longer waits on this create
                    await redis_service.remove_unacked_container_created(pod_id, message_json)
                    continue
            except Exception as exc:
                self._log_unacked_container_created_error(pod_id, exc)
                if ws is not None:
                    raise
                continue
            if ws is not None:
                await ws.send(created.model_dump_json())
            else:
                async with self.lock:
                    # the same dispatch only: an older create's queued report would not stand in for this one
                    # a result its create still holds is queued when that create leaves the registry
                    if any(
                        isinstance(m, ContainerCreated) and m.pod_id == pod_id and m.command_id == created.command_id
                        for m in itertools.chain(self.message_queue, *_held_create_result_lists.values())
                    ):
                        continue  # never left: the queue sends it
                    self.message_queue.append(created)
            sent[pod_id] = created.command_id
            logger.warning(
                _m(
                    "Resending a created-container report the backend did not answer",
                    extra=get_extra_info({**self.logging_extra, "pod_id": pod_id}),
                )
            )
        return sent

    def _log_unacked_container_created_error(self, pod_id: str | None, exc: Exception) -> None:
        logger.error(
            _m(
                "Failed to keep or resend an unanswered created-container report",
                extra=get_extra_info({**self.logging_extra, "pod_id": pod_id, "error": str(exc)}),
            )
        )

    def _queue_create_retirement(self, pod_id: str, create_id: str) -> None:
        # Once sent, a Redis stall must not delay unrelated WebSocket replies.
        self._retire_create_in_background(
            pod_id, functools.partial(self.container_service.redis_service.remove_inflight_backend_create, pod_id, create_id)
        )

    async def _retire_backend_create_record(
        self, pod_id: str, create_id: str, lead: tuple[str, bytes | str] | None = None
    ) -> None:
        # only that create's own record, so a late removal never erases a newer create's; a failed
        # removal is retried in the background once Redis answers
        remove = functools.partial(
            self.container_service.redis_service.remove_inflight_backend_create, pod_id, create_id,
            lead=lead,
        )
        if not await self._write_backend_create_record(pod_id, remove):
            self._retire_create_in_background(pod_id, remove)

    def _retire_create_in_background(self, pod_id: str, remove: Callable[[], Awaitable[None]]) -> None:
        retiring = asyncio.ensure_future(self._retry_backend_create_record(pod_id, remove))
        _retiring_backend_create_records.add(retiring)
        retiring.add_done_callback(_retiring_backend_create_records.discard)

    async def _retire_backend_create_records_of_pod(self, pod_id: str, executor: tuple[str, str]) -> None:
        # DAH-5437: every recorded create of the pod on this executor, so a connector restart resumes none of them;
        # DAH-6540: a move's create on another node keeps its record
        try:
            pod_creates = (await self.container_service.redis_service.inflight_backend_creates()).get(pod_id, [])
        except Exception as exc:
            self._log_backend_create_tracking_error(pod_id, exc)
            return
        for create in pod_creates:
            if (create.miner_hotkey, create.executor_id) == executor:
                await self._retire_backend_create_record(pod_id, create.create_id)

    async def _write_backend_create_record(self, pod_id: str, write: Callable[[], Awaitable[None]]) -> bool:
        try:
            await write()
            return True
        except ConnectorLeadLost:
            raise
        except Exception as exc:
            self._log_backend_create_tracking_error(pod_id, exc)
            return False

    async def _retry_backend_create_record(self, pod_id: str, write: Callable[[], Awaitable[None]]) -> None:
        # a Redis error never holds up the create, but the record must land and then go: besides the
        # restart report, the rented-pod recovery reads it to stay off a pod whose create still runs
        # after its pending mark and create lock expired, and a leftover one would veto it for good
        while True:
            try:
                if await self._write_backend_create_record(pod_id, write):
                    return
            except ConnectorLeadLost as exc:
                if not self._may_retake_lead(exc):
                    return  # the record is the new leader's now
            await asyncio.sleep(BACKEND_CREATE_TRACKING_RETRY_SECONDS)

    def _log_backend_create_tracking_error(self, pod_id: str, exc: Exception) -> None:
        logger.error(
            _m(
                "Failed to track a backend create for the restart report",
                extra=get_extra_info({**self.logging_extra, "pod_id": pod_id, "error": str(exc)}),
            )
        )

    async def take_connector_lead(self) -> None:
        """Wait until no other connector leads, then lead while this process lives (DAH-5177).

        Ready (the deployment lets the old pod go) only while waiting on the lock or leading: a Redis error retries
        here, unready, instead of unwinding into start_process's full restart with the probe still passing."""
        lock = aioredis.lock.Lock(
            self.container_service.redis_service.redis,
            CONNECTOR_LEAD_LOCK_KEY,
            timeout=CONNECTOR_LEAD_LOCK_TTL_SECONDS,
            sleep=0.5,
            thread_local=False,
        )
        extra = get_extra_info(self.logging_extra)
        while True:
            with open(CONNECTOR_READY_FILE, "w"):
                pass
            logger.info(_m("Waiting to lead the backend connection", extra=extra))
            try:
                await lock.acquire()
                # A stall since acquire must not erase a successor's token and let us retake without a sweep.
                if await lock.redis.eval(
                    RECORD_CONNECTOR_LEAD, 2, lock.name, CONNECTOR_LAST_LEAD_KEY, lock.local.token
                ):
                    break
            except redis.exceptions.RedisError as exc:
                mark_connector_unready()
                logger.warning(_m("Could not take the connector lead", extra={**extra, "error": str(exc)}))
                await asyncio.sleep(1)
        self._lead_lock = lock
        logger.info(_m("Leading the backend connection", extra=extra))
        self._lead_task = asyncio.create_task(self._keep_connector_lead(lock))

    def track_in_flight_driver(self, task: asyncio.Future) -> None:
        self.in_flight_drivers.add(task)
        task.add_done_callback(self.in_flight_drivers.discard)

    def exit_on_sigterm(self, loop: asyncio.AbstractEventLoop) -> None:
        """A rollout's SIGTERM lets the in-flight work finish while this pod still leads, then hands the lead to the
        new pod and exits 0, instead of being SIGKILLed at the end of the grace holding the lock."""

        def on_sigterm() -> None:
            if self.draining:  # already draining after a lost lead: one drain, one exit
                return
            task = loop.create_task(self._release_lead_and_exit())
            _sigterm_exits.add(task)
            task.add_done_callback(_sigterm_exits.discard)

        loop.add_signal_handler(signal.SIGTERM, on_sigterm)

    def _hand_back_lead(self, reason: str, exc: BaseException | None = None) -> None:
        """The lead may be lost (or lapse before it is renewed): another connector can lead now, so this one takes no
        new command from here on, and lets the commands already running finish and report before it exits."""
        if self.draining:
            return
        self.draining = True  # at once: a command received from here on is never run here
        logger.error(
            _m(
                "Connector lead not renewed; taking no new command and handing the lead back",
                extra={**get_extra_info(self.logging_extra), "reason": reason, "error": str(exc) if exc else None},
            )
        )
        task = asyncio.get_running_loop().create_task(
            self._release_lead_and_exit("Lead not renewed", LEAD_LOST_EXIT_CODE)
        )
        _sigterm_exits.add(task)
        task.add_done_callback(_sigterm_exits.discard)

    async def _release_lead_and_exit(self, cause: str = "SIGTERM", exit_code: int = 0) -> None:
        extra = get_extra_info(self.logging_extra)
        logger.info(_m(f"{cause}: finishing in-flight work, then releasing the connector lead", extra=extra))
        mark_connector_unready()
        self.draining = True
        # the lead is kept through the drain: the new pod's restart sweep, which resumes every recorded create, starts
        # only once this pod no longer drives one
        await self._finish_in_flight_work(asyncio.get_running_loop().time() + SIGTERM_DRAIN_SECONDS)
        if self._lead_task is not None:
            self._lead_task.cancel()
        if self._lead_lock is not None:
            try:
                await asyncio.wait_for(self._lead_lock.release(), LEAD_RENEWAL_INTERVAL_SECONDS)
            except Exception as exc:
                logger.warning(
                    _m("Could not release the connector lead; it expires", extra={**extra, "error": str(exc)})
                )
        os._exit(exit_code)

    async def _finish_in_flight_work(self, deadline: float) -> None:
        """The drivers, their steps after the reply, the SSH key removals after a stop retry and the replies still
        queued, until the deadline; what is left then is cut as the SIGKILL would cut it, and the new leader's restart
        sweep resends a cut create (DAH-5437)."""
        loop = asyncio.get_running_loop()
        # one loop over all of them: commands keep arriving on the socket during the drain, and a reply queued for one
        # (handed back, see _hand_back_during_drain) or a Redis-only receipt's driver is waited for too
        while loop.time() < deadline:
            work = self.in_flight_drivers | create_steps_after_reply.pending() | _KEY_REMOVALS_AFTER_STOP_RETRY
            if work:
                await asyncio.wait(work, timeout=deadline - loop.time(), return_when=asyncio.FIRST_COMPLETED)
            elif self.message_queue or self.is_reply_being_sent:
                await asyncio.sleep(min(0.1, deadline - loop.time()))
            else:
                return
        logger.warning(
            _m(
                "SIGTERM: exiting with work still in flight",
                extra={
                    **get_extra_info(self.logging_extra),
                    "drivers": len(self.in_flight_drivers),
                    "unsent": len(self.message_queue),
                },
            )
        )

    async def _keep_connector_lead(self, lock: aioredis.lock.Lock) -> None:
        """Fails closed: once another connector took the lead, or Redis does not answer within the lease, this one hands
        the lead back (_hand_back_lead) instead of leading on with a lease it cannot prove. A lease that lapsed while
        the loop was slow (a chain redial) and that nobody took meanwhile is taken again: a restart would stop rents for
        minutes.
        Until that is settled handle_message starts no command."""
        loop = asyncio.get_running_loop()
        # from the lead's acquire (just before this task starts); each renewal restarts the lease from its own start
        self._lease_ends = loop.time() + CONNECTOR_LEAD_LOCK_TTL_SECONDS
        while True:
            # sooner after a late renewal, so its lease does not lapse before the next one
            next_renewal = self._lease_ends - LEAD_RENEWAL_INTERVAL_SECONDS - loop.time()
            await asyncio.sleep(max(0, min(LEAD_RENEWAL_INTERVAL_SECONDS, next_renewal)))
            started = loop.time()
            try:
                left = max(self._lease_ends - started, LEAD_RENEWAL_INTERVAL_SECONDS)
                try:
                    await asyncio.wait_for(self._renew_or_retake_lead(lock), left)
                except TimeoutError:
                    # a stalled loop times out an answer that has already arrived: ask once more before giving up
                    started = loop.time()
                    await asyncio.wait_for(self._renew_or_retake_lead(lock), LEAD_RENEWAL_INTERVAL_SECONDS)
            except Exception as exc:
                return self._hand_back_lead("the renewal failed", exc)
            self._lease_ends = started + CONNECTOR_LEAD_LOCK_TTL_SECONDS

    async def _renew_or_retake_lead(self, lock: aioredis.lock.Lock) -> None:
        try:
            await lock.reacquire()
        except redis.exceptions.LockNotOwnedError:
            # the same token: this lock's later renewals and its release check it
            if not await lock.redis.eval(
                RETAKE_CONNECTOR_LEAD, 2, lock.name, CONNECTOR_LAST_LEAD_KEY,
                lock.local.token, int(lock.timeout * 1000),
            ):
                raise
            logger.warning(
                _m("Connector lead lapsed and nobody took it; leading on", extra=get_extra_info(self.logging_extra))
            )

    async def check_interrupted_resets(self) -> None:
        """A connector start: every kept reset cut off and not answered yet gets its host check (one stored without its
        request waits for a resend to bring it)."""
        interrupted = await self._until_stored(
            "clear running backend commands on connector start",
            lambda: self.container_service.redis_service.clear_running_backend_commands(
                CONNECTOR_LEAD_LOCK_KEY, self._lead_lock.local.token
            ),
        )
        for command_id, request in interrupted.items():
            self._check_interrupted_reset(command_id, ResetPodGpuRequest.model_validate_json(request))

    async def fail_creates_cut_off_by_restart_until_done(self) -> None:
        # retried before any new create is accepted: a record left by a failed sweep would keep the
        # rented-pod recovery off its pod for good
        while True:
            try:
                await self.fail_creates_cut_off_by_restart()
                return
            except ConnectorLeadLost as exc:
                if not self._may_retake_lead(exc):
                    self._hand_back_lead("lost the lead during restart settlement", exc)
                    raise
                await asyncio.sleep(BACKEND_CREATE_TRACKING_RETRY_SECONDS)
            except Exception as exc:
                logger.error(
                    _m(
                        "Failed to report creates cut off by a connector restart; retrying",
                        extra=get_extra_info({**self.logging_extra, "error": str(exc)}),
                    )
                )
                await asyncio.sleep(BACKEND_CREATE_TRACKING_RETRY_SECONDS)

    async def fail_creates_cut_off_by_restart(self) -> None:
        """DAH-4698: a create the previous connector was running when it died (every lium-io deploy recreates it) never
        replied, so the backend kept the pod PENDING / the filler STARTING, and its pending-pod flag refused the
        delete for 30 min. DAH-5437: each one is listed in the ResumedCreatesReport and the backend sends it again from
        its own records (Redis holds no request: it carries the renter's environment and credentials); a re-run
        replaces what the cut-off attempt left under the pod's names, so the backend still gets one reply. One already
        resumed MAX_CREATE_RESUMES times is reported failed, which frees the node. Every one's flag is cleared.
        Reports are queued only once the whole sweep succeeded, so a retried sweep never sends one twice."""
        redis_service = self.container_service.redis_service
        # every write below needs it: after a handoff the marks, ports and records can be the new leader's
        lead = (CONNECTOR_LEAD_LOCK_KEY, self._lead_lock.local.token)
        creates = await redis_service.inflight_backend_creates()
        unacked = await redis_service.unacked_container_created() if creates else {}
        rented = await redis_service.rented_pod_executors() if creates else {}
        resumed: list[str] = []
        to_resume: list[tuple[str, InflightBackendCreate]] = []
        reports: list[tuple[FailedContainerRequest | ContainerCreated, InflightBackendCreate]] = []
        reported_create_ids: dict[str, list[str]] = {}
        for pod_id, pod_creates in creates.items():
            if pod_id in self.resume_by_pod_id:
                resumed.append(pod_id)  # resumed by an earlier attempt of this sweep, its record already counted
                continue
            # A reboot is recorded at acceptance, before the claim. Only the current command
            # can still be owed an answer. Never ask the backend to resume a reboot as a create.
            if any(c.reboot_command for c in pod_creates):
                current = await redis_service.current_create_dispatch(pod_id)
                for item in pod_creates[:]:
                    if item.reboot_command and item.reboot_command != current:
                        await self._retire_backend_create_record(pod_id, item.create_id, lead)
                        pod_creates.remove(item)
                if not pod_creates:
                    continue
            create = max(pod_creates, key=lambda c: (bool(c.reboot_command), c.resumes))
            command_id = create.reboot_command
            if command_id and pod_id in unacked:
                try:
                    saved = ContainerCreated.model_validate_json(unacked[pod_id])
                except pydantic.ValidationError:
                    pass
                else:
                    if (
                        saved.command_id == command_id and saved.pod_id == pod_id
                        and saved.executor_id == create.executor_id and saved.miner_hotkey == create.miner_hotkey
                    ):
                        await redis_service.restore_reboot_pending(
                            create.miner_hotkey, create.executor_id, pod_id, command_id, unacked[pod_id],
                            lead,
                        )
            if pod_id in unacked and await self._replayable_success(pod_id, unacked[pod_id], command_id or None):
                # DAH-5380: it was created, only the report is unanswered; the reconnect replays it ahead of the
                # ResumedCreatesReport. Keep this reboot so another startup can restore the
                # pending mark again if the backend has not acknowledged the success.
                for stale in pod_creates:
                    if not command_id or stale.reboot_command != command_id:
                        await self._retire_backend_create_record(pod_id, stale.create_id, lead)
                continue
            if not command_id and (
                # Only a known mismatch proves a cached rental is on the old node.
                # Legacy records can lack either half of the executor key.
                any(
                    create.resume_on_restart is not True
                    or ((not miner or miner == create.miner_hotkey) and (not executor or executor == create.executor_id))
                    for miner, executor in rented.get(pod_id, ())
                )
                or time.time() - create.started_at_unix_seconds > INFLIGHT_CREATE_MAX_AGE_SECONDS
            ):
                # DAH-5437: a create that ended but whose record removal failed; its container runs (or may, past
                # the longest create), and a re-run would replace it by name
                for stale in pod_creates:
                    await self._retire_backend_create_record(pod_id, stale.create_id, lead)
                continue
            # the validator wipes these flags on its own start; this covers a connector that restarted alone
            if not command_id:
                await redis_service.remove_pending_pod(create.miner_hotkey, create.executor_id, pod_id, lead=lead)
            for cut_off in pod_creates:  # whichever of the pod's cut-off creates held it
                await redis_service.release_cut_off_create_lock(
                    cut_off.executor_id, pod_id, cut_off.create_id, *lead
                )
            if not command_id and create.resumes < MAX_CREATE_RESUMES:
                for other in pod_creates:
                    if other.create_id != create.create_id:
                        await self._retire_backend_create_record(pod_id, other.create_id, lead)
                to_resume.append((pod_id, create))
                continue
            if command_id:
                for other in pod_creates:
                    if other.create_id != create.create_id:
                        await self._retire_backend_create_record(pod_id, other.create_id, lead)
                cached = await redis_service.get_backend_command(command_id)
                if cached and cached.responses:
                    try:
                        reply = BaseValidatorResponse.parse(cached.responses[-1])
                        if _terminal_create_reply(reply) and reply.command_id == command_id:
                            reports.append((reply, create))
                            continue
                    except Exception:
                        logger.exception("Could not replay reboot answer for %s", command_id)
                # The durable failure can precede command completion. Prefer its exact
                # result to a synthetic interruption for the same dispatch.
                for raw in await redis_service.saved_command_failures(
                    command_id, settings.HOST_FAULT_FAILURE_RESEND_SECONDS
                ):
                    try:
                        failure = FailedContainerRequest.model_validate_json(raw)
                    except pydantic.ValidationError:
                        continue
                    if failure.command_id == command_id and failure.pod_id == pod_id and _is_host_fault_failure(raw):
                        reports.append((failure, create))
                        break
                else:
                    # The previous connector may still be draining. Keep the dispatch
                    # replayable and let the backend time out a truly unanswered reboot.
                    # A failure it keeps later reaches this socket via _reconcile_host_fault_failures.
                    self._retire_create_in_background(
                        pod_id, functools.partial(redis_service.expire_declined_reboot, pod_id, command_id)
                    )
                continue
            else:
                reported_create_ids[pod_id] = [c.create_id for c in pod_creates]
            reports.append((
                FailedContainerRequest(
                    miner_hotkey=create.miner_hotkey,
                    executor_id=create.executor_id,
                    pod_id=pod_id,
                    workload_kind=create.workload_kind,
                    error_type=FailedContainerErrorTypes.ContainerCreationFailed,
                    error_code=FailedContainerErrorCodes.UnknownError,
                    command_id=command_id,
                    msg="The create was interrupted by a validator restart. Please try again.",
                    detail=f"validator connector restarted during the create (started {create.started_at_unix_seconds})",
                    failure_step=CREATE_CUT_OFF_BY_RESTART_STEP,
                ),
                create,
            ))
        for report, create in reports:
            if create.reboot_command and isinstance(report, FailedContainerRequest):
                await redis_service.clear_failed_reboot_marker(
                    create.miner_hotkey, create.executor_id, report.pod_id, create.reboot_command,
                    *lead,
                )
        # A failed reboot cleanup can hand the sweep to another connector.
        # Only count resumes after that cleanup succeeds.
        for pod_id, create in to_resume:
            # the count survives another restart before the backend's re-send arrives; the re-sent create
            # takes over this record (its create id), so the pod keeps one
            if not await redis_service.resume_backend_create(pod_id, create, *lead):
                continue
            resumed.append(pod_id)
            self.resume_by_pod_id[pod_id] = (create.resumes + 1, create.create_id)
            logger.warning(
                _m(
                    "Create cut off by a connector restart, asking the backend to send it again",
                    extra=get_extra_info({**self.logging_extra, "pod_id": pod_id, "resumes": create.resumes + 1}),
                )
            )
        # pod id -> the interrupted creates' ids, retired once the pod's report is sent
        self._restart_reported_create_ids = reported_create_ids
        for report, create in reports:
            self.message_queue.append(report)
            logger.warning(
                _m(
                    "Queued create result after connector restart",
                    extra=get_extra_info({**self.logging_extra, "pod_id": report.pod_id, **create.model_dump(mode="json")}),
                )
            )
        # DAH-5437: only a sweep that read the records reports; an empty list is the point (Redis lost them)
        self.resumed_creates_report = ResumedCreatesReport(pod_ids=resumed)

    async def _handle_during_drain(self, job_request: BaseServerRequest) -> None:
        """A resend of a command that already ran or is running gets its cached answer (never a run); anything else is
        handed back. When the state read fails, this process's own acceptances decide: it keeps the lead through the
        drain (one connector leads at a time), so a command it did not accept was accepted nowhere. One it accepted,
        whether still being accepted, running or already answered, is answered only by that run and this copy is
        dropped; any other is a first delivery and is handed back (the backend never resends a dropped reboot)."""
        existing = None
        # taken before the read: a run that ends while it is pending has answered too
        running_here = self.accepted_command_ids.get(job_request.command_id, (0, 0.0))[0] > 0
        if job_request.command_id:
            try:
                existing = await self.container_service.redis_service.get_backend_command(job_request.command_id)
            except Exception:
                left = job_request.command_id in self.accepted_command_ids
                logger.exception(_m(
                    "Backend command read failed during the drain; "
                    + ("left to its own run" if left else "not accepted here, handed back"),
                    extra=get_extra_info({**self.logging_extra, "command_id": job_request.command_id}),
                ))
                if left:
                    return
        if existing is not None:
            await self._handle_backend_command_duplicate(job_request, existing)
            return
        if running_here:
            return  # its claim is not stored yet, and it may still run
        await self._hand_back_during_drain(job_request)

    async def _hand_back_during_drain(self, job_request: BaseServerRequest) -> None:
        """A command received after the rollout SIGTERM is never started here. No backend command claim is taken, so
        the backend's resend runs on the new leader. A create of a new pod goes to the in-flight create record, which
        the new leader's restart sweep asks the backend to send again. A reboot or edit is answered as not started:
        the backend resends only a PENDING create from the sweep's report. A delete is left
        unanswered: the backend re-sends an unanswered delete without counting it as a retry. So is a reset kept until
        its receipt: the backend sends it again on every connect, and a refusal from here could arrive during the next
        leader's run of it. A key add is refused with NoSshKeys, the code that settles only that unstarted add, so a later
        removal is not held. Anything else is answered as not started."""
        logger.info(
            _m(
                "SIGTERM drain: command left for the new leader",
                extra=get_extra_info({**self.logging_extra, "request": type(job_request).__name__}),
            )
        )
        if isinstance(job_request, ContainerDeleteRequest) or (
            isinstance(job_request, ResetPodGpuRequest) and job_request.answer_until_receipt
        ):
            return
        if isinstance(job_request, ContainerCreateRequest):
            pod_id = job_request.pod_id
            # a resent resumed create keeps its count, so restarts never resume it forever
            resumes, create_id = self.resume_by_pod_id.pop(pod_id, (0, uuid4().hex))
            try:
                if await self._can_resume_create(job_request):
                    await self.container_service.redis_service.add_inflight_backend_create(
                        pod_id,
                        job_request.miner_hotkey,
                        job_request.executor_id,
                        job_request.workload_kind,
                        create_id,
                        resumes=resumes,
                        resume_on_restart=job_request.resume_on_restart,
                    )
                    return
            except Exception as exc:
                self._log_backend_create_tracking_error(pod_id, exc)  # unrecorded: answered as not started below
        await self._reply_drain_failure(job_request)

    async def _reply_drain_failure(self, job_request: BaseServerRequest) -> None:
        error_code = (
            FailedContainerErrorCodes.NoSshKeys
            if isinstance(job_request, AddSshPublicKeyRequest)
            else FailedContainerErrorCodes.ExceptionError
        )
        await self._reply_not_started(
            job_request, "The validator is restarting; nothing was changed. Please try again.", error_code
        )

    async def _reply_miner_lookup_failed(self, job_request: BaseServerRequest, exc: Exception) -> None:
        """The request's own failure reply: unanswered, the backend kept waiting on it (a GPU reset held its pod's
        lock) until something else ended the wait."""
        logger.error(
            _m(
                "Miner lookup failed, request answered as failed",
                extra=get_extra_info({
                    **self.logging_extra,
                    "miner_hotkey": job_request.miner_hotkey,
                    "request_type": job_request.message_type.value,
                    "executor_id": str(job_request.executor_id),
                    "error": str(exc),
                }),
            )
        )
        await self._reply_not_started(
            job_request, "The provider could not be reached", FailedContainerErrorCodes.ExceptionError
        )

    async def _reply_not_started(
        self, job_request: BaseServerRequest, msg: str, error_code: FailedContainerErrorCodes
    ) -> None:
        """The request's own failure reply, built without reaching the executor."""
        if isinstance(job_request, GetPodLogsRequestFromServer):
            reply = FailedGetPodLogs(
                miner_hotkey=job_request.miner_hotkey,
                executor_id=job_request.executor_id,
                pod_id=job_request.pod_id,
                workload_kind=job_request.workload_kind,
                container_name=job_request.container_name,
                msg=msg,
            )
        elif isinstance(job_request, AddDebugSshKeyRequest):
            reply = FailedAddDebugSshKey(
                miner_hotkey=job_request.miner_hotkey, executor_id=job_request.executor_id, msg=msg
            )
        else:
            # not a host fault: nothing reached the executor
            reply = self.container_service.container_error_reply(job_request, msg, error_code)
            if isinstance(job_request, _STORAGE_REQUESTS):
                # a storage outcome goes to its own report, never the reply queue, as a miner-side failure does
                await self.container_service.storage.report_dispatch_failure(job_request, reply)
                return
            if isinstance(
                job_request,
                (ContainerCreateRequest, ContainerDeleteRequest, AddSshPublicKeyRequest, RemoveSshPublicKeysRequest),
            ):
                reply.command_id = job_request.command_id  # matched to its send, as the miner's own failure is
        async with self.lock:
            self.message_queue.append(reply)

    async def _drive_miner_job(
        self,
        job_request: ContainerCreateRequest
        | ContainerDeleteRequest
        | ContainerStopRequest
        | ContainerStartRequest
        | AddSshPublicKeyRequest
        | RemoveSshPublicKeysRequest
        | ExecutorRentFinishedRequest
        | GetPodLogsRequestFromServer
        | AddDebugSshKeyRequest
        | BackupContainerRequest
        | RestoreContainerRequest
        | InstallJupyterServerRequest
        | ResetPodGpuRequest
        | LockPodGpuClocksRequest
    ):
        """drive a miner client from job start to completion, then close miner connection"""
        if isinstance(job_request, _NO_MINER_CALL_REQUESTS):
            miner_axon_info = None  # never calls the miner, so never waits on or fails with its lookup
        else:
            logger.info(
                _m(
                    f"Getting miner axon info for {job_request.miner_hotkey}",
                    extra=get_extra_info(self.logging_extra),
                )
            )
            try:
                miner_axon_info = await self.get_miner_axon_info(job_request.miner_hotkey)
            except Exception as exc:
                await self._reply_miner_lookup_failed(job_request, exc)
                return
            job_request.miner_address = miner_axon_info.ip
            job_request.miner_port = miner_axon_info.port
        logging_extra = {
            **self.logging_extra,
            "miner_hotkey": job_request.miner_hotkey,
            "miner_ip": job_request.miner_address,
            "miner_port": job_request.miner_port,
            "request_type": job_request.message_type.value,
            "executor_id": str(job_request.executor_id),
        }
        logger.info(
            _m(
                "Miner driver to miner",
                extra=get_extra_info(logging_extra),
            )
        )

        if isinstance(job_request, ContainerCreateRequest):
            logger.info(
                _m(
                    "Creating container for executor.",
                    extra=get_extra_info({**logging_extra, "job_request": str(job_request)}),
                )
            )
            response: (
                ContainerCreated | FailedContainerRequest
            ) = await self.container_service.handle_container(job_request)
            if isinstance(response, FailedContainerRequest):
                # the backend fences a failure on the create it answers: a late failure of an earlier create (a
                # reboot the backend already gave up on) must not fail or exempt the one that replaced it
                response.command_id = job_request.command_id
                # kept before it is queued: a socket that replaces this one mid-command must already find it
                if _is_host_fault_failure(raw := response.model_dump_json()):
                    try:
                        await self.container_service.redis_service.keep_host_fault_failure(job_request.command_id, [raw])
                    except Exception:
                        logger.exception("Failed to keep a host-fault create failure: %s", job_request.command_id)

            logger.info(
                _m(
                    "Sending back created container info to compute app",
                    extra=get_extra_info({**logging_extra, "response": str(response)}),
                )
            )

            if isinstance(response, ContainerCreated):
                await self._keep_until_rent_finished(response)
            if (held := _held_create_results.get()) is not None:
                held.append(response)
                # kept for the command's duplicate replay now: the command may end before the result is queued
                if (responses := command_responses.get()) is not None:
                    responses.append(response.model_dump_json())
            else:
                async with self.lock:
                    self.message_queue.append(response)
        elif isinstance(job_request, ContainerDeleteRequest):
            response: (
                ContainerDeleted | FailedContainerRequest
            ) = await self.container_service.handle_container(job_request)
            # the backend matches either answer to the delete send it answers (a duplicated or late reply must not
            # answer a later send, DAH-7216, DAH-7723); a node-left delete is a ContainerDeleteRequest too
            response.command_id = job_request.command_id

            logger.info(
                _m(
                    "Sending back deleted container info to compute app",
                    extra=get_extra_info({**logging_extra, "response": str(response)}),
                )
            )

            async with self.lock:
                self.message_queue.append(response)
        elif isinstance(job_request, ContainerStopRequest):
            response: (
                ContainerStopped | FailedContainerRequest
            ) = await self.container_service.handle_container(job_request)

            logger.info(
                _m(
                    "Sending back stopped container info to compute app",
                    extra=get_extra_info({**logging_extra, "response": str(response)}),
                )
            )

            async with self.lock:
                self.message_queue.append(response)
        elif isinstance(job_request, ContainerStartRequest):
            response: (
                ContainerStarted | FailedContainerRequest
            ) = await self.container_service.handle_container(job_request)

            logger.info(
                _m(
                    "Sending back started container info to compute app",
                    extra=get_extra_info({**logging_extra, "response": str(response)}),
                )
            )

            async with self.lock:
                self.message_queue.append(response)
        elif isinstance(job_request, AddSshPublicKeyRequest):
            response: (
                SshPubKeyAdded | FailedContainerRequest
            ) = await self.container_service.handle_container(job_request)
            # the backend matches the answer to its send by this id (a delayed answer must not confirm a later send)
            response.command_id = job_request.command_id

            logger.info(
                _m(
                    "Sending back ssh key add result to compute app",
                    extra=get_extra_info({**logging_extra, "response": str(response)}),
                )
            )

            async with self.lock:
                self.message_queue.append(response)
        elif isinstance(job_request, RemoveSshPublicKeysRequest):
            response: (
                SshPubKeyRemoved | FailedContainerRequest
            ) = await self.container_service.handle_container(job_request)
            # as for an add: a delayed answer to an earlier removal must not confirm a later one
            response.command_id = job_request.command_id

            logger.info(
                _m(
                    "Sending back ssh key remove result to compute app",
                    extra=get_extra_info({**logging_extra, "response": str(response)}),
                )
            )

            async with self.lock:
                self.message_queue.append(response)
        elif isinstance(job_request, ExecutorRentFinishedRequest):
            logger.info(
                _m(
                    "Rent finished. Clear Pending flag",
                    extra=get_extra_info(logging_extra),
                )
            )

            # DAH-5380: a receipt names the dispatch it answers; a late one for an older create keeps a reboot's state
            await self.container_service.redis_service.remove_pending_pod(
                job_request.miner_hotkey,
                job_request.executor_id,
                job_request.pod_id,
                command_id=job_request.create_command_id,
                created=True,
            )
        elif isinstance(job_request, GpuResetResultReceipt):
            await self.container_service.redis_service.drop_kept_reset_answer(
                job_request.pod_id, job_request.reset_command_id
            )
        elif isinstance(job_request, GetPodLogsRequestFromServer):
            response: (
                PodLogsResponseToServer | FailedGetPodLogs
            ) = await self.container_service.get_pod_logs(job_request)

            async with self.lock:
                self.message_queue.append(response)
        elif isinstance(job_request, AddDebugSshKeyRequest):
            response: (
                DebugSshKeyAdded | FailedAddDebugSshKey
            ) = await self.container_service.add_debug_ssh_key(job_request)

            async with self.lock:
                self.message_queue.append(response)
        elif isinstance(job_request, InstallJupyterServerRequest):
            response: (
                JupyterServerInstalled | JupyterInstallationFailed
            ) = await self.container_service.handle_container(job_request)

            async with self.lock:
                self.message_queue.append(response)
        elif isinstance(job_request, ResetPodGpuRequest):
            response: PodGpuResetResult = await self.container_service.handle_container(job_request)

            async with self.lock:
                self.message_queue.append(response)
        elif isinstance(job_request, LockPodGpuClocksRequest):
            response: PodGpuClocksResult = await self.container_service.handle_container(job_request)

            async with self.lock:
                self.message_queue.append(response)
        elif isinstance(job_request, BackupContainerRequest):
            await self.backup_handler.handle_backup_container_req(job_request)
        elif isinstance(job_request, RestoreContainerRequest):
            await self.backup_handler.handle_restore_container_req(job_request)
        elif isinstance(job_request, CancelStorageOperationRequest):
            await self.backup_handler.handle_cancel_storage_operation_req(job_request)
