import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Annotated

import asyncssh
import bittensor
import redis.exceptions
from clients.backend_client import BackendClient
from datura.requests.miner_requests import ExecutorSSHInfo
from fastapi import Depends
from payload_models.payloads import MinerJobEnryptedFiles, MinerJobRequestPayload
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.attestation_service import AttestationError, AttestationNonce, AttestationService, HostPolicyResult
from services.executor_connectivity_service import ExecutorConnectivityService
from services.executor_image_policy import ExpectedImageSnapshot
from services.interactive_shell_service import InteractiveShellService
from services.matrix_validation_service import ValidationService
from services.node_check_locks import NodeOfMiner
from services.redis_service import ReadChanged, RedisService
from services.verifyx_validation_service import VerifyXValidationService

from core.config import settings
from core.utils import _m, _StructuredMessage, get_extra_info
from services.ssh_service import SSHService

from .checks.nvlink_fault import NvlinkFaultCheck
from .checks.port_connectivity import PortConnectivityCheck
from .checks.post_rental_gpu_recheck import PostRentalGpuRecheckCheck
from .checks.rental_owner import rental_owned_by
from .checks.rental_probe import with_the_hold_when_free, with_the_unproven_hold
from .availability import (
    MAX_PEER_TEXT_LENGTH,
    REASONS_THAT_KEEP_STORED,
    AvailabilityErrorCode,
    ReachSource,
    ReachTarget,
    availability_errors,
    build_ssh_unreachable_event,
    run_availability_errors,
)
from .messages import (
    CYCLE_END_READ_REASONS,
    REASON_CODE_DOCS_URL,
    ZEROED_BEFORE_THE_BUDGET_STOP,
    GpuAttestationIdentityMessages,
    GpuLossHoldMessages,
    NodeAccountMessages,
    PostRentalGpuRecheckMessages,
    TenantEnforcementMessages,
    render_message,
)
from .models import VALIDATOR_REDIS_UNAVAILABLE, JobResult, ValidationEvent, build_msg
from .pipeline import TRANSPORT_REASONS, Check, Context, PodRecoverer
from .pipeline_factory import PipelineFactory
from .result_handler import ResultHandler
from .score_calculator import calculate_scores, zero_score_gate_failed

logger = logging.getLogger(__name__)


def budget_stop_reason(reason: str | None, events: list[ValidationEvent], ctx) -> str | None:
    """A budget stop after a check that already zeroed this cycle's score is that check's failure, not a result
    the rollout may hold back or replace with the last scored one. The check's own event stays in `events`; the
    reason is never the last earlier event, which can be one a rollout withholds (review at ea74f37)."""
    # a rented-since-the-snapshot hold is carried the same way, so it too must not carry over a zero this run found
    if reason not in CYCLE_END_READ_REASONS or not zero_score_gate_failed(ctx):
        return reason
    return ZEROED_BEFORE_THE_BUDGET_STOP


def budget_stop_event(events: list[ValidationEvent], ctx) -> ValidationEvent:
    """What the provider is shown for a ZEROED_BEFORE_THE_BUDGET_STOP result: the zeroing check's own failure (the last
    error before the stop), else the score's own warning for a gate with no event (a price over the cap), never the
    no-time event that says the last score stands (review at a8afce8)."""
    failed = [event for event in events[:-1] if event.severity == "error"]
    if failed:
        return failed[-1]
    warning = calculate_scores(ctx, ctx.rented, verifyx_ema_required=False)[2].replace("WARNING:", "").strip()
    return build_msg(
        event="Score zeroed before the task time ran out",
        reason=ZEROED_BEFORE_THE_BUDGET_STOP,
        severity="error",
        impact=warning or "This cycle's score is zero",
    )


def _is_ssh_transport_failure(error: BaseException) -> bool:
    """The pair the rented-machine check uses; OSError also covers a hung handshake since 3.11.

    Only the KIND of error. The caller must also confirm WHERE it came from: the attestation
    verifier's HTTP call raises the same types and says nothing about the node's own SSH.
    """
    return isinstance(error, (asyncssh.Error, OSError))


def _transport_unreachable_event(*, executor_uuid: str, error: BaseException) -> ValidationEvent:
    """The structured event of a run whose shell died after the connect.

    The rented-machine check's template; no check_id, since the error does not say which check
    was running when the shell died.
    """
    template = TenantEnforcementMessages.EXECUTOR_TRANSPORT_UNREACHABLE
    return build_msg(
        event=template.event,
        reason=template.reason,
        severity=template.severity,
        category=template.category,
        impact=template.impact,
        remediation=template.remediation,
        help_uri=template.help_uri or REASON_CODE_DOCS_URL,
        what={
            "executor_uuid": executor_uuid,
            "transport_error": repr(error)[:MAX_PEER_TEXT_LENGTH],
        },
    )


@dataclass(eq=False)
class HeldReset:
    """DAH-3405: one verified-job reset held for its cycle's end, with its run's result: handle_result's, or the error
    result when the run raised after the reset was held (DAH-6951). None only while the run is still going."""

    executor_id: str
    reset: dict
    result: JobResult | None = None


@dataclass
class TaskRunProgress:
    """How far one create_task run got; its error path reads it to tell what the failure says about the node."""

    host_policy: HostPolicyResult = field(default_factory=HostPolicyResult)
    # DAH-2748: true only while the SSH connection is being opened, so a network error from
    # the attestation verifier or from a pipeline check is never blamed on the node's sshd.
    is_opening_ssh_connection: bool = False
    # Once the shell is open the node is proven reachable, whatever fails afterwards.
    has_reached_the_node: bool = False
    # the run's held resets; the error path below attaches its result to them too
    held: list[HeldReset] = field(default_factory=list)


@dataclass(frozen=True)
class RunFailure:
    """What a run that raised says about the node: its log line, event, reason code and availability errors."""

    log_text: _StructuredMessage
    event: ValidationEvent | None
    failure_reason_code: str | None
    availability_errors: list[dict] | None


def ssh_unreachable_failure(error: BaseException, executor_info: ExecutorSSHInfo) -> RunFailure:
    # DAH-2748: SSH we could not open is an availability error, not a verdict on the
    # machine. One is enough to hide the node until a cycle succeeds.
    event = build_ssh_unreachable_event(
        executor_uuid=executor_info.uuid,
        host=executor_info.address,
        port=executor_info.ssh_port,
        error=str(error),
        host_key_mismatch=isinstance(error, asyncssh.HostKeyNotVerifiable),
    )
    return RunFailure(
        log_text=_m(event.event, extra=event.model_dump()),
        event=event,
        failure_reason_code=event.reason_code,
        availability_errors=[entry.model_dump(mode="json") for entry in availability_errors([event])],
    )


def run_error_failure(
    error: BaseException,
    has_reached_the_node: bool,
    miner_info: MinerJobRequestPayload,
    executor_info: ExecutorSSHInfo,
) -> RunFailure:
    # a run that raised anywhere but while opening the node's SSH
    failure_reason_code = None
    event = None
    # DAH-3405: a shell that died under a check that lets asyncssh raise (a watchtower
    # recreate mid-run) ends here; name it the way the rented-machine check names the
    # same death so the rollout classifier sees it. Not an availability error: the
    # connect succeeded, and the code says nothing about the machine's own sshd. Any
    # OSError after the connect takes the name too (an aiohttp connection error from a
    # backend call included): inside a rollout window that withholds a verdict for two
    # cycles at most, outside it the name changes nothing.
    if has_reached_the_node and _is_ssh_transport_failure(error):
        event = _transport_unreachable_event(executor_uuid=executor_info.uuid, error=error)
        failure_reason_code = event.reason_code
    elif isinstance(error, (redis.exceptions.ConnectionError, redis.exceptions.TimeoutError, ReadChanged)):
        # the validator's own Redis ended the run, also a watched write whose keys kept changing
        # past its retries; the cycle withholds it instead of scoring 0
        failure_reason_code = VALIDATOR_REDIS_UNAVAILABLE
    log_text = _m(
        "Pipeline validation error",
        extra=get_extra_info({
            "job_batch_id": miner_info.job_batch_id,
            "miner_hotkey": miner_info.miner_hotkey,
            "executor_uuid": executor_info.uuid,
            "executor_ip_address": executor_info.address,
            "executor_port": executor_info.port,
            "ssh_user": executor_info.ssh_username,
            "ssh_port": executor_info.ssh_port,
            "error": str(error),
        })
    )
    # A cycle that opened the shell proves the node is reachable, so it reports an
    # empty list and re-lists a node an earlier cycle hid. A cycle that never got
    # there says nothing, and must not clear what the cycle before it found.
    return RunFailure(
        log_text=log_text,
        event=event,
        failure_reason_code=failure_reason_code,
        availability_errors=(
            [] if has_reached_the_node and failure_reason_code != VALIDATOR_REDIS_UNAVAILABLE else None
        ),
    )


def reconnect_through(shell: InteractiveShellService) -> Callable[[], Awaitable[asyncssh.SSHClientConnection]]:
    async def reconnect() -> asyncssh.SSHClientConnection:
        # the dead connection is replaced on the shell, so leaving the block closes the new one
        await shell.connect_asyncssh()
        return shell.ssh_client

    return reconnect


async def finish_pipeline_result(
    result: JobResult,
    ok: bool,
    events: list[ValidationEvent],
    last_context: Context,
    checks: list[Check],
    host_policy: HostPolicyResult,
    executor_info: ExecutorSSHInfo,
) -> None:
    # the result's attestation fields, availability errors and failure reason, read from the whole run
    result.attestation_digest = host_policy.attestation_digest
    result.tee_type = host_policy.tee_type
    result.gpu_attestation_passed = host_policy.gpu_attestation_passed
    result.ssh_host_key_verified = host_policy.known_hosts is not None
    result.node_account_passed = last_context.node_account_passed and any(
        event.reason_code in (NodeAccountMessages.MATCH.reason, NodeAccountMessages.SKIPPED.reason)
        for event in events
    )
    result.node_account_mismatched = any(
        event.reason_code == NodeAccountMessages.MISMATCH.reason for event in events
    )
    await settle_availability_errors(result, ok, events, last_context, checks, executor_info.uuid)
    last_event = events[-1]
    success = False if not ok else last_context.success
    # DAH-3405: the last event is the one that ended the run — the failed fatal check,
    # the finalize event of a run that completed without a score, or the rented halt
    # (success=True, score 0 when the image is OUTDATED).
    if not success or result.score <= 0:
        result.failure_reason_code = last_event.reason_code
    result.failure_reason_code = budget_stop_reason(result.failure_reason_code, events, last_context)
    if result.failure_reason_code == ZEROED_BEFORE_THE_BUDGET_STOP:
        # the rollout reads the reason; the provider reads the event, which names the zeroing check
        result.validation_event = budget_stop_event(events, last_context)


async def settle_availability_errors(
    result: JobResult,
    ok: bool,
    events: list[ValidationEvent],
    last_context: Context,
    checks: list[Check],
    executor_uuid: str,
) -> None:
    # the node's availability errors after its run, and whether the run counts as having reached it
    # DAH-2748: any check that could not reach something hides the node. The whole
    # event list is read, so a new reachability check needs no change here.
    # DAH-5395: a run ended by a failure in REASONS_THAT_HIDE_AT_ONCE hides the node too
    result.availability_errors = run_availability_errors(ok, events)
    last_event = events[-1]
    # the executor's session or the filler's, under any check: the pipeline's one list of transport losses
    session_lost = not ok and last_event.reason_code in TRANSPORT_REASONS
    if session_lost:
        result.session_lost_in_port_check = last_event.check_id == PortConnectivityCheck.check_id
    else:
        # a run that ended before the rental probe still holds a node no probe has passed on. Decided
        # before an early stop keeps the stored list below, which would drop it
        result.availability_errors = await with_the_unproven_hold(
            last_context, checks, events, result.availability_errors
        )
    # every pipeline ends its hold re-reads (model mismatch, GPU-loss load test, NVLink) with this check
    stopped_before_the_rereads = not ok and not any(
        event.check_id == NvlinkFaultCheck.check_id for event in events
    )
    if session_lost or stopped_before_the_rereads:
        # the checks after the one that ended the run never ran, so [] would clear holds only they
        # re-read (a GPU-loss hold the scrape cleared waits for its recheck); None leaves the stored ones
        # alone. A session lost at any check, or any fatal failure before the re-reads (VerifyX, the disk
        # floor): only a run that re-read a hold may clear it
        result.availability_errors = (
            with_gpu_loss_wait(result.availability_errors, events, last_context, executor_uuid, session_lost)
            or None
        )
    if session_lost and result.availability_errors:
        # a lost session with nothing to send keeps the stored list as is. One that sends entries, its own
        # or the GPU-loss wait above, replaces it, so the hold goes with them
        result.availability_errors = await with_the_unproven_hold(
            last_context, checks, events, result.availability_errors
        )
    # only on a full report: a partial one (a lost session, an early stop, a keep-stored ending) replaces just the codes
    # it names, so the marked entry would replace a stored hold of its code, and an early stop's None must stay None
    if not (session_lost or stopped_before_the_rereads or last_event.reason_code in REASONS_THAT_KEEP_STORED):
        result.availability_errors = with_the_hold_when_free(last_context, checks, result.availability_errors)
    # the validator reached the node and its run ended on a check of its own: a None here still counts as
    # a reading in the cycle's outage share. A lost session is left out, as it may be the outage itself
    result.reached_the_node = not session_lost


def with_gpu_loss_wait(
    errors: list[dict] | None,
    events: list[ValidationEvent],
    last_context: Context,
    executor_uuid: str,
    session_lost: bool,
) -> list[dict] | None:
    # the errors plus a GPU-loss wait when this run ended a GPU-loss hold but stopped before its load test
    reasons = {event.reason_code for event in events}
    # a recheck that already passed cleared the marker: nothing is waiting for a load test. One that
    # failed already reported the GPU loss with its result
    if not (
        GpuLossHoldMessages.CLEAN_AGAIN.reason in reasons
        and events[-1].reason_code != GpuAttestationIdentityMessages.REANCHOR_REFUSED.reason
        and PostRentalGpuRecheckMessages.PASSED.reason not in reasons
        and not any(error.get("reason_code") == AvailabilityErrorCode.GPU_LOST for error in errors or [])
    ):
        return errors
    # review 4469609761: this scrape ended a GPU-loss hold but its load test never ran, so the
    # hold is published from here, not from the last published list a restart has emptied
    waiting = render_message(
        PostRentalGpuRecheckMessages.WAITING_AFTER_GPU_LOSS,
        ctx=last_context,
        check_id=PostRentalGpuRecheckCheck.check_id,
        what={
            "reach_source": str(ReachSource.VALIDATOR),
            "reach_target": str(ReachTarget.GPU),
            "executor_uuid": executor_uuid,
            "load_test": "not run: the SSH session closed first"
            if session_lost
            else "not run: validation stopped before the GPU load test",
        },
    )
    # a run ended on a REASONS_THAT_KEEP_STORED reason arrives here with None
    return [
        *(errors or []),
        *(error.model_dump(mode="json") for error in availability_errors([waiting])),
    ]


class TaskService:
    def __init__(
        self,
        ssh_service: Annotated[SSHService, Depends(SSHService)],
        redis_service: Annotated[RedisService, Depends(RedisService)],
        validation_service: Annotated[ValidationService, Depends(ValidationService)],
        verifyx_validation_service: Annotated[VerifyXValidationService, Depends(VerifyXValidationService)],
        executor_connectivity_service: Annotated[ExecutorConnectivityService, Depends(ExecutorConnectivityService)],
        backend_client: Annotated[BackendClient, Depends(BackendClient)],
        attestation_service: Annotated[AttestationService, Depends(AttestationService)],
        pod_recovery: PodRecoverer,
    ):
        self.ssh_service = ssh_service
        self.redis_service = redis_service
        self.attestation_service = attestation_service
        self.backend_client = backend_client
        self.wallet = settings.get_bittensor_wallet()
        # DAH-3019: the start reports run in the background; the set keeps them referenced until done.
        self._start_reports: set[asyncio.Task] = set()
        # DAH-3405: the verified-job resets the wave held, by job_batch_id, for that cycle's end to decide; kept here,
        # not on the miner's job, so a job that times out before the cycle end still has its resets decided
        self.held_resets: dict[str, list[HeldReset]] = {}
        # DAH-6951: the one cycle whose resets may still be held; a reset of any other (decided) cycle is sent at once
        self.open_hold_batch: str | None = None

        # Initialize pipeline factory with all required services
        self.pipeline_factory = PipelineFactory(
            ssh_service=ssh_service,
            redis_service=redis_service,
            validation_service=validation_service,
            verifyx_validation_service=verifyx_validation_service,
            executor_connectivity_service=executor_connectivity_service,
            backend_client=backend_client,
            pod_recovery=pod_recovery,
        )

    def report_verification_started(
        self,
        miner_info: MinerJobRequestPayload,
        executors: list[ExecutorSSHInfo],
    ) -> None:
        """Tell the backend this miner's executors are starting their pipelines (DAH-3019), off the hot path.

        Called once per miner by MinerService, right where it launches one `create_task` per executor,
        so the whole batch shares one start time and one request. Scheduled, not awaited: the report
        must not add its round trip (or a slow backend's 10-s timeout) to the miner's pipelines. The
        client method swallows every error.
        """
        task = asyncio.create_task(
            self.backend_client.report_verification_started(
                job_batch_id=miner_info.job_batch_id,
                miner_hotkey=miner_info.miner_hotkey,
                executor_uuids=[executor.uuid for executor in executors],
                started_at=datetime.now(UTC),
            )
        )
        self._start_reports.add(task)
        task.add_done_callback(self._start_reports.discard)

    def take_held_resets(self, job_batch_id: str) -> list[HeldReset]:
        """The cycle's held resets, for its end to decide; from here on that cycle holds none (sent at once)."""
        if self.open_hold_batch == job_batch_id:
            self.open_hold_batch = None
        return self.held_resets.pop(job_batch_id, [])

    def drop_held_resets_of_node(self, job_batch_id: str, node: NodeOfMiner) -> None:
        # the node passed a later check this cycle: the failure its reset was held for no longer stands
        held_resets = self.held_resets.get(job_batch_id, [])
        held_resets[:] = [
            held for held in held_resets if NodeOfMiner.of(held.reset["miner_hotkey"], held.executor_id) != node
        ]

    async def create_task(
        self,
        miner_info: MinerJobRequestPayload,
        executor_info: ExecutorSSHInfo,
        keypair: bittensor.Keypair,
        private_key: str,
        public_key: str,
        encrypted_files: MinerJobEnryptedFiles,
        rented_data: RentedExecutorsResponse,
        default_docker_image_digests: dict[str, str],
        executor_image_snapshot: ExpectedImageSnapshot | None = None,
        attestation_nonce: AttestationNonce | None = None,
        first_pass: bool = False,
        hold_rollout_resets: bool = False,
        deadline_monotonic: float | None = None,
        check_started_at: datetime | None = None,
    ) -> JobResult:
        """New pipeline-based validation task implementation.

        `first_pass` (DAH-3011): the caller knows this is the executor's first, unscored verification
        (the express lane, DAH-2958). The wave never sets it.
        `hold_rollout_resets` (DAH-6951): the cycle's wave asks for it (MinerWave.request_wave_job); a verified-job
        reset the rollout window may explain is kept in `held_resets` for the cycle end, not sent now.
        """
        task_started_at = time.monotonic()
        progress = TaskRunProgress()

        try:
            # Decrypt private key. The encrypted form is kept for the rental probe (DAH-3436), whose
            # create_container / delete_container calls decrypt it themselves like a backend request.
            encrypted_private_key = private_key
            private_key = self.ssh_service.decrypt_payload(keypair.ss58_address, private_key)

            progress.host_policy = await self.attestate(miner_info, executor_info, attestation_nonce, rented_data)

            progress.is_opening_ssh_connection = True
            async with InteractiveShellService(
                host=executor_info.address,
                username=executor_info.ssh_username,
                private_key=private_key,
                port=executor_info.ssh_port,
                known_hosts=progress.host_policy.known_hosts,
            ) as shell:
                progress.is_opening_ssh_connection = False
                progress.has_reached_the_node = True

                base_ctx = await self.pipeline_factory.build_context(
                    shell=shell,
                    miner_info=miner_info,
                    executor_info=executor_info,
                    keypair=keypair,
                    private_key=private_key,
                    public_key=public_key,
                    encrypted_files=encrypted_files,
                    rented_data=rented_data,
                    default_docker_image_digests=default_docker_image_digests,
                    executor_image_snapshot=executor_image_snapshot,
                    tdx_attestation_passed=progress.host_policy.attestation_passed,
                    gpu_attestation_passed=progress.host_policy.gpu_attestation_passed,
                    first_pass=first_pass,
                    encrypted_private_key=encrypted_private_key,
                    task_started_at=task_started_at,
                    deadline_monotonic=deadline_monotonic,
                    check_started_at=check_started_at,
                )
                checks = self.build_checks_for_run(first_pass, executor_info.uuid, rented_data)
                pipeline = self.pipeline_factory.build_pipeline(checks, reconnect=reconnect_through(shell))
                ok, events, last_context = await pipeline.run(base_ctx)

                result = await self.handle_pipeline_result(
                    ok, events, last_context, base_ctx, miner_info, executor_info, hold_rollout_resets, progress
                )
                await finish_pipeline_result(result, ok, events, last_context, checks, progress.host_policy, executor_info)
                return result

        except Exception as e:
            return self.build_error_result(e, progress, miner_info, executor_info)

    async def attestate(
        self,
        miner_info: MinerJobRequestPayload,
        executor_info: ExecutorSSHInfo,
        attestation_nonce: AttestationNonce | None,
        rented_data: RentedExecutorsResponse | None,
    ) -> HostPolicyResult:
        # the SSH known-hosts policy and TDX/GPU attestation of the node, prepared before the SSH connection
        rental = rental_owned_by(
            rented_data.executors.get(executor_info.uuid) if rented_data else None,
            miner_info.miner_hotkey, executor_info.address, executor_info.port,
        )
        try:
            return await self.attestation_service.prepare_host_policy(
                executor_info,
                nonce=attestation_nonce,
                # NodeAccountCheck compares the key the node presents and reports NODE_ACCOUNT_MISMATCH
                check_registered_key=False,
                # a running rental never ends over the TCB status: the check applies once the node is free
                teardown=bool(rental and rental.pods),
            )
        except AttestationError as exc:
            log_text = _m(
                "Attestation failed",
                extra=get_extra_info({
                    "job_batch_id": miner_info.job_batch_id,
                    "miner_hotkey": miner_info.miner_hotkey,
                    "executor_uuid": executor_info.uuid,
                    "error": str(exc),
                }),
            )
            logger.error(log_text)
            raise

    def build_checks_for_run(
        self, first_pass: bool, executor_uuid: str, rented_data: RentedExecutorsResponse
    ) -> list[Check]:
        # Use dry run pipeline if DRY_RUN mode is enabled to avoid state changes
        if settings.DRY_RUN:
            return self.pipeline_factory.build_dry_run_checks()
        # Validation fast path: a never-validated idle node's first pass runs the
        # same checks arranged to wait less (flag-gated); the wave never does.
        if PipelineFactory.takes_fast_path(first_pass, executor_uuid, rented_data):
            return self.pipeline_factory.build_checks(fast_path=True)
        return self.pipeline_factory.build_checks()

    async def handle_pipeline_result(
        self,
        ok: bool,
        events: list[ValidationEvent],
        last_context: Context,
        base_ctx: Context,
        miner_info: MinerJobRequestPayload,
        executor_info: ExecutorSSHInfo,
        hold_rollout_resets: bool,
        progress: TaskRunProgress,
    ) -> JobResult:
        # the finished run persisted and turned into its JobResult; a reset the rollout may explain is held
        # Always use the last event for structured logging (Grafana consumption)
        last_event = events[-1]
        log_text = _m(last_event.event, extra=last_event.model_dump())
        success = False if not ok else last_context.success

        # executor_rollout imports services.task, so it is imported here and not at the top
        from services.executor_rollout import a_rollout_may_withhold_the_reset

        def hold_reset(reset: dict) -> bool:
            """DAH-3405: filed before any further await, so neither a cancel nor an error can lose it."""
            if not (
                hold_rollout_resets
                and miner_info.job_batch_id == self.open_hold_batch
                and a_rollout_may_withhold_the_reset(
                    reset.get("evidence") or {},
                    last_context.score,
                    last_event.reason_code,
                )
            ):
                return False
            progress.held.append(HeldReset(executor_info.uuid, reset))
            self.held_resets.setdefault(miner_info.job_batch_id, []).append(progress.held[-1])
            return True

        result_handler = ResultHandler(self.redis_service, dry_run=settings.DRY_RUN)
        result = await result_handler.handle_result(
            context=last_context,
            miner_info=miner_info,
            executor_info=executor_info,
            verified_job_info=base_ctx.verified,  # From original context
            log_text=log_text.to_full_string(),
            success=success,
            validation_event=last_event,
            # DAH-3405: a wave reset the rollout window could withhold waits for the cycle end; every other
            # reset, and every reset of the express lane and the CLI, is sent now
            hold_reset=hold_reset,
        )
        for entry in progress.held:
            entry.result = result
        return result

    def build_error_result(
        self,
        error: Exception,
        progress: TaskRunProgress,
        miner_info: MinerJobRequestPayload,
        executor_info: ExecutorSSHInfo,
    ) -> JobResult:
        # the zero-score result of a run that raised, with what the error says about the node's reachability
        if progress.is_opening_ssh_connection and _is_ssh_transport_failure(error):
            failure = ssh_unreachable_failure(error, executor_info)
        else:
            failure = run_error_failure(error, progress.has_reached_the_node, miner_info, executor_info)
        logger.error(failure.log_text, exc_info=True)
        error_result = JobResult(
            spec=None,
            executor_info=executor_info,
            score=0,
            job_score=0,
            collateral_deposited=False,
            job_batch_id=miner_info.job_batch_id,
            log_status="error",
            log_text=failure.log_text.to_full_string(),
            gpu_model=None,
            gpu_count=0,
            sysbox_runtime=False,
            attestation_digest=progress.host_policy.attestation_digest,
            tee_type=progress.host_policy.tee_type,
            gpu_attestation_passed=progress.host_policy.gpu_attestation_passed,
            availability_errors=failure.availability_errors,
            failure_reason_code=failure.failure_reason_code,
            validation_event=failure.event,
        )
        # DAH-6951: a run that raised after holding its reset (a Redis write in handle_result) is decided on this
        # result at the cycle end, so a reset Redis cannot take withholds it instead of scoring it unreset
        # every held entry, also one handle_result already attached its (now discarded) result to
        for entry in progress.held:
            entry.result = error_result
        return error_result

TaskServiceDep = Annotated[TaskService, Depends(TaskService)]
