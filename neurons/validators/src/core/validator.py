import asyncio
import contextlib
import dataclasses
import json
import os
import time
from datetime import UTC, datetime

from clients.backend_client import BackendClient, BackendRejected
from clients.subtensor_client import ProviderPortalDataUnavailable, SubtensorClient
from core.loop_sampler import start_loop_sampler
from core.settlement import cycle_node_shares, share_moved, tempo_index
from incentive.burn_service import verified_burner_hotkey
from incentive.eligibility import earns_spot_rental_incentive, is_missing_discord_after_cutoff
from incentive.factory import IncentiveFactory
from incentive.rental_price import precompute_all_estimates
from payload_models.payloads import MinerJobRequestPayload
import redis.exceptions
from services.attestation_service import AttestationService
from services.default_docker_image_digest_service import (
    fetch_default_image_digests,
    fetch_executor_image_digest,
)
from services.docker_service import DockerService
from services.executor_image_policy import build_expected_image_snapshot, normalize_sha256_digest
from services.executor_rollout import (
    ROLLOUT_GRACE,
    ExecutorRolloutTracker,
    RolloutWindow,
    rollout_grace_reason,
    WithheldVerdict,
    carry_rental_change_passes,
    log_would_credit,
    carry_renter_gpu_reset_results,
    has_renter_gpu_reset_holds,
    remember_rented_scored_results,
    has_rental_change_candidates,
    withhold_rental_change_verdicts,
    withhold_renter_gpu_reset_verdicts,
    withhold_rollout_verdicts,
    session_kept_hotkeys,
    withhold_session_lost_verdicts,
)
from services.executor_connectivity.container_runner import ContainerRunner
from services.executor_connectivity.dind_probe import DindProbe, DindVerifier
from services.executor_connectivity.orchestrator import ConnectivityOrchestrator
from services.executor_connectivity.port_probe import PortProbe
from services.executor_connectivity.port_selector import PortSelector
from services.executor_connectivity.port_tester import PortTester
from services.executor_connectivity.external_probe import external_port_probe
from services.executor_connectivity.port_verifiers import BatchVerifier, FallbackVerifier, SemiBatchVerifier
from services.executor_connectivity_service import ExecutorConnectivityService
from services.file_encrypt_service import FileEncryptService
from services.matrix_validation_service import ValidationService
from services.miner_service import MinerService
from services.redis_service import (
    GPU_ESTIMATES_CHANNEL,
    PENDING_PODS_PREFIX,
    RedisService,
)
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.pod_ssh_probe import attach_pod_ssh, pod_ssh_only_results, probe_rented_pods
from services.rented_pod_watch import RentedPodWatch
from services.task.availability import RunningOutageTally, silence_availability_errors_on_our_own_outage
from services.task.checks.duplicate_executor import keep_one_executor_per_gpu, keep_one_miner_per_executor
from services.task.checks.verifyx import MIN_VERIFYX_EMA_DOWNLOAD_SPEED_MBPS
from services.task.models import VALIDATOR_REDIS_UNAVAILABLE
from services.task_service import JobResult, TaskService
from services.verifyx_validation_service import NETWORK_GATE_TALLY, VerifyXValidationService

from core.config import settings
from core.express_lane import CycleInputs, ExpressLane
from core.utils import _m, get_extra_info, get_logger
from services.ssh_service import SSHService

logger = get_logger(__name__)

SYNC_CYCLE = 12
# DAH-6011: on a rollout's SIGTERM the running cycle may finish for this long; the pod's
# terminationGracePeriodSeconds must be longer, or the kubelet's SIGKILL still cuts the cycle.
STOP_CYCLE_WAIT_SECONDS = 25 * 60
WEIGHT_MAX_COUNTER = 6
MINER_SCORES_KEY = "miner_scores"
# accepted submissions whose inclusion the backend has not acknowledged yet, {tempo_index: block}, each retried
# every cycle until its own acknowledgement, so the attribution has the block every vector went in at
PENDING_INCLUSION_KEY = "settlement_pending_inclusion"
# settled windows whose submission was never accepted, {tempo_index: [first_attempt_block, last_attempt_block]}: once
# the tempo is over, a chain read tells the backend whether the vector landed after all or never did
UNLANDED_WINDOWS_KEY = "settlement_unlanded_windows"
# a failed attempt's extrinsic can still land until its era runs out (64 blocks at most): the chain is read after it
UNLANDED_SETTLE_BLOCKS = 64
# cycle reports the backend has not acknowledged yet, replayed every cycle until it does
UNACKED_CYCLE_REPORTS_KEY = "settlement_unacked_cycle_reports"
# DAH-4001: the cycles summed into miner_scores since the last live submission, and live submissions not yet
# acknowledged by the backend
LIVE_CYCLE_IDS_KEY = "settlement_live_cycle_ids"
UNACKED_LIVE_WEIGHTS_KEY = "settlement_unacked_live_weights"
UNACKED_CYCLE_REPORTS_MAX = 200
# one cycle's settlement HTTP (kept reports, pending inclusions, this cycle's report) is cut off past this, retries
# included, so a slow backend cannot hold up the cycle; what was not delivered stays in Redis for the next cycle
SETTLEMENT_REPORTING_BUDGET_SECONDS = 60
# the shadow comparison runs after the live weights; this caps how long it can hold up the rest of the tick
SHADOW_COMPARISON_BUDGET_SECONDS = 30
SETTLEMENT_OFF = "off"
SETTLEMENT_SHADOW = "shadow"
SETTLEMENT_ENFORCE = "enforce"
# Executor uuid request_job_to_miner reports a miner-level failure under (no real executor).
FAILED_MINER_EXECUTOR_UUID = "11111111-1111-1111-1111-111111111111"


def settle_cycle_results(
    all_job_results: dict[str, list[JobResult]],
    default_extra: dict,
    rented_executors: RentedExecutorsResponse | None = None,
) -> dict[str, int]:
    """Settle machines scored under more than one hotkey, then count the scored GPUs per model.

    The count comes after: a copy zeroed there must not count in its tier. A failure of the
    duplicate pass is logged and the cycle scores its results as they are.
    """
    try:
        rental_hotkeys = {
            str(executor_id).lower(): rented.miner_hotkey
            for executor_id, rented in (rented_executors.executors if rented_executors else {}).items()
        }
        keep_one_miner_per_executor(all_job_results, default_extra, rental_hotkeys)
        keep_one_executor_per_gpu(all_job_results, default_extra)
    except Exception as exc:
        logger.error(
            _m("[sync] Duplicate-executor pass failed; results left as they are", extra=get_extra_info({**default_extra, "error": str(exc)})),
            exc_info=True,
        )
    total_gpu_model_count_map: dict[str, int] = {}
    for job_results in all_job_results.values():
        for job_result in job_results:
            if (
                job_result.gpu_model
                and job_result.gpu_count
                and (job_result.score > 0 or job_result.job_score > 0)
                and (not job_result.is_spot or earns_spot_rental_incentive(job_result))
                and not is_missing_discord_after_cutoff(job_result)
                and not (
                    job_result.is_new_rentals_paused and not job_result.is_rented
                )
                and not (job_result.is_filler_low_output and not job_result.is_rented)
                and not job_result.is_in_maintenance
            ):
                total_gpu_model_count_map[job_result.gpu_model] = total_gpu_model_count_map.get(job_result.gpu_model, 0) + job_result.gpu_count
    return total_gpu_model_count_map


def specs_to_publish(results: list[JobResult]) -> list[JobResult]:
    """All but a zeroed duplicate under the keeper's own executor UUID (that backend row hears the keeper) and a
    result carried over a renter GPU reset or a Lium filler start (the backend keeps the row it has)."""
    return [
        result
        for result in results
        if not result.duplicate_shares_kept_row
        and not result.carried_for_renter_gpu_reset
        and not result.carried_for_rental_change
    ]


class Validator:
    def __init__(self):

        self.should_exit = False
        # DAH-6951: the wave's early unreachable publishes, run off the miner jobs' path
        self.early_publishes: set[asyncio.Task] = set()
        self.last_job_run_blocks = 0
        self.default_extra = {}
        # DAH-2958: the current cycle's job files / digests / image snapshot, reused by the
        # express lane so its verifications are the cycle's pipeline. None before the first cycle.
        self.cycle_inputs: CycleInputs | None = None
        # When the first cycle since start began (CycleInputs.fleet_known_since).
        self.first_cycle_started_at: datetime | None = None

        self.miner_scores = {}
        self.live_cycle_ids: list[str] = []
        # Hotkeys with at least one live executor in the last completed cycle. Rebuilt
        # every cycle, never persisted — set_weights floors them to u16=1.
        self.active_hotkeys: set[str] = set()
        # Number of fully-completed sync cycles since this process started.
        # Used to skip the first post-restart set_weights when the in-memory
        # accumulator may have been re-built from a partial cycle.
        self.completed_cycles_since_start = 0

        # set incentive algorithm from setting
        self.incentive = settings.incentive

    async def initiate_services(self):
        # initiate subtensor client
        self.subtensor_client = await SubtensorClient.initialize()

        ssh_service = SSHService()
        self.redis_service = RedisService()
        self.file_encrypt_service = FileEncryptService(ssh_service=ssh_service)
        self.validation_service = ValidationService()
        self.verifyx_validation_service = VerifyXValidationService()
        self.attestation_service = AttestationService(redis_service=self.redis_service)
        # DAH-3405: remembers the authorized executor digest and when it last changed.
        self.rollout_tracker = ExecutorRolloutTracker(redis_service=self.redis_service)

        # Backend client for API requests
        keypair = settings.get_bittensor_wallet().get_hotkey()
        self.backend_client = BackendClient(
            base_url=settings.COMPUTE_REST_API_URL or "",
            keypair=keypair,
        )
        port_tester = PortTester()
        runner = ContainerRunner()
        self.executor_connectivity_service = ExecutorConnectivityService(
            orchestrator=ConnectivityOrchestrator(
                PortSelector(),
                PortProbe(
                    BatchVerifier(port_tester, runner, external_port_probe()),
                    SemiBatchVerifier(port_tester, runner),
                    FallbackVerifier(port_tester, runner),
                ),
                DindProbe(DindVerifier(ssh_service)),
            ),
        )

        self.docker_service = DockerService(
            ssh_service=ssh_service,
            redis_service=self.redis_service,
            attestation_service=self.attestation_service,
            backend_client=self.backend_client,
        )
        task_service = TaskService(
            ssh_service=ssh_service,
            redis_service=self.redis_service,
            validation_service=self.validation_service,
            verifyx_validation_service=self.verifyx_validation_service,
            executor_connectivity_service=self.executor_connectivity_service,
            backend_client=self.backend_client,
            attestation_service=self.attestation_service,
            pod_recovery=self.docker_service,
        )
        self.miner_service = MinerService(
            ssh_service=ssh_service,
            task_service=task_service,
            redis_service=self.redis_service,
            attestation_service=self.attestation_service,
        )
        self.express_lane = ExpressLane(
            miner_service=self.miner_service,
            redis_service=self.redis_service,
            backend_client=self.backend_client,
            subtensor_client=self.subtensor_client,
            cycle_inputs=self.express_lane_cycle_inputs,
            registry_digest=self.fetch_executor_digest_or_none,
        )
        # DAH-5215: re-probes rented pods' SSH between cycles; observe only.
        self.rented_pod_watch = RentedPodWatch(backend_client=self.backend_client)

        # the tempo index already submitted (or read, in shadow, or found empty): should_set_weights stays true for a
        # tick or two after a submission, and a second attempt for the same frozen window would be rejected as too fast
        self._settled_tempo_done: int | None = None
        # inclusions not acknowledged yet, also held here: a Redis down at both keeps must not lose one
        self._unacknowledged_inclusions: dict[str, int] = {}
        self._unlanded: dict[str, list[int]] = {}
        # init miner_scores: always load from Redis if present so accumulated
        # scores survive an unclean restart (SIGKILL / OOM / liveness preempt).
        try:
            miner_scores_json = await self.redis_service.get(MINER_SCORES_KEY)
            if miner_scores_json is None:
                logger.info(
                    _m(
                        "[initiate_services] No data found in Redis for MINER_SCORES_KEY, initializing empty miner_scores.",
                        extra=get_extra_info(self.default_extra),
                    ),
                )
                self.miner_scores = {}
            else:
                self.miner_scores = json.loads(miner_scores_json)
            self.live_cycle_ids = json.loads(await self.redis_service.get(LIVE_CYCLE_IDS_KEY) or "[]")

            # remove pod renting-in-progress status
            await self.redis_service.delete(PENDING_PODS_PREFIX)
        except Exception as e:
            logger.error(
                _m(
                    "[initiate_services] Failed to initialize miner_scores",
                    extra=get_extra_info({**self.default_extra, "error": str(e)}),
                ),
            )
            self.miner_scores = {}

        logger.info(
            _m(
                "[initiate_services] miner scores",
                extra=get_extra_info(
                    {
                        **self.default_extra,
                        **self.miner_scores,
                    }
                ),
            ),
        )

    def express_lane_cycle_inputs(self) -> CycleInputs | None:
        """DAH-2958: the express lane runs once the first cycle since start has begun (None before).
        The lane skips everything registered before `fleet_known_since` (that cycle's start, the inputs
        carry it), so it only ever takes executors no cycle since start could have known; one the running
        cycle does pick up is in `in_flight` under the cycle lane, which the lane skips. Waiting for that
        first cycle to finish instead kept new nodes out of the lane 8-14 minutes after every restart."""
        return self.cycle_inputs

    async def an_operator_asked_for_a_cycle_now(self) -> bool:
        """Whether an operator asked for a cycle. Reads only -- the request stays pending.

        DAH-2090, staging only. The connector process writes the request; it runs beside this
        one and shares no memory with it, so Redis carries it across. The request is cleared
        only once a cycle actually starts, so a tick that gives up early tries again instead
        of swallowing it.
        """
        # A production validator ignores the key entirely, so a stray one cannot start a cycle
        # there even if something wrote it.
        if settings.DEPLOY_ENV == "PROD":
            return False

        # This runs on every tick, before the cycle branch. Without the guard a Redis blip
        # would end the whole tick as a generic "[sync] Unknown error".
        try:
            return await self.redis_service.is_forced_validation_cycle_requested()
        except Exception as exc:
            logger.warning(
                _m(
                    "[sync] Could not read the forced validation cycle request",
                    extra=get_extra_info({**self.default_extra, "error": str(exc)}),
                ),
            )
            return False

    async def sync(self):
        try:
            logger.info(
                _m(
                    "[sync] Syncing at subtensor",
                    extra=get_extra_info(self.default_extra),
                ),
            )

            try:
                miners = await self.subtensor_client.get_miners()
            except ProviderPortalDataUnavailable as exc:
                logger.error(
                    _m(
                        "[sync] No reliable provider snapshot, skipping iteration",
                        extra=get_extra_info(
                            {**self.default_extra, "error": str(exc)}
                        ),
                    )
                )
                return

            try:
                if await self.subtensor_client.should_set_weights():
                    if self.completed_cycles_since_start < 1:
                        logger.warning(
                            _m(
                                "[set_weights] post-restart warm-up: skipping until first cycle completes",
                                extra=get_extra_info(
                                    {
                                        **self.default_extra,
                                        "completed_cycles_since_start": self.completed_cycles_since_start,
                                        "miner_scores_size": len(self.miner_scores),
                                    }
                                ),
                            ),
                        )
                    elif settings.DRY_RUN:
                        logger.info(
                            _m(
                                "[sync] DRY_RUN: Skipping set_weights to Bittensor",
                                extra=get_extra_info({**self.default_extra, "miner_scores": self.miner_scores}),
                            )
                        )
                        self.miner_scores = {}
                        self.live_cycle_ids = []
                    elif settings.SETTLEMENT_MODE == SETTLEMENT_ENFORCE:
                        # DAH-4001: the accumulator is scored but not submitted; the backend's settled window is
                        await self.submit_settled_window()
                        self.miner_scores = {}
                        self.live_cycle_ids = []
                        # a live report left unacknowledged when settlement switched to enforce still goes out
                        await self.drain_live_weights()
                    else:
                        live_scores, live_cycle_ids = self.miner_scores, self.live_cycle_ids
                        block_before = self._current_block_or_none()
                        accepted = await self.subtensor_client.set_weights(
                            miner_scores=live_scores,
                            active_hotkeys=self.active_hotkeys,
                            wait_for_inclusion=True,
                        )
                        self.miner_scores = {}
                        self.live_cycle_ids = []
                        if accepted:
                            # the block read after it landed, or before it when that read fails, as for a window
                            block = self._current_block_or_none()
                            block = block if block is not None else block_before
                            if block is not None:
                                await self.report_live_weights(block, live_cycle_ids)
                            else:
                                logger.warning(
                                    _m(
                                        "[settlement] live weights landed but no block could be read; not reported",
                                        extra=get_extra_info(self.default_extra),
                                    )
                                )
                        # after the live submission: a slow or failing backend must not delay or skip it
                        if settings.SETTLEMENT_MODE == SETTLEMENT_SHADOW:
                            await self.shadow_settled_window(live_scores)
            except Exception as e:
                logger.error(
                    _m(
                        "[sync] Error setting weights",
                        extra=get_extra_info(
                            {
                                **self.default_extra,
                                "error": str(e),
                            }
                        ),
                    ),
                )

            current_block = self.subtensor_client.get_current_block()
            logger.info(
                _m(
                    "[sync] Current block",
                    extra=get_extra_info(
                        {
                            **self.default_extra,
                            "current_block": current_block,
                        }
                    ),
                ),
            )

            # Kept out of last_job_run_blocks on purpose: that field is the throttle's memory of
            # the previous cycle, and sync() can still return early below. Zeroing it would leave
            # the gate open on every following tick instead of running one cycle.
            cycle_asked_for_now = await self.an_operator_asked_for_a_cycle_now()

            if (
                cycle_asked_for_now
                or current_block - self.last_job_run_blocks >= settings.BLOCKS_FOR_JOB
            ):
                job_block = (current_block // settings.BLOCKS_FOR_JOB) * settings.BLOCKS_FOR_JOB
                job_batch_id = await self.subtensor_client.get_time_from_block(job_block)

                # DAH-2380: fetch default cache-template digests from Docker Hub at the
                # start of each job cycle, so verification compares executors against the
                # current tags. Fail-open — a Docker Hub hiccup must never block the cycle;
                # an empty snapshot makes the digest check skip (never penalizes a miner).
                try:
                    default_image_digests = await fetch_default_image_digests()
                except Exception as exc:
                    default_image_digests = {}
                    logger.error(
                        _m(
                            "[sync] default docker image digest fetch failed; digest checks skip this cycle",
                            extra=get_extra_info({**self.default_extra, "error": str(exc)}),
                        ),
                    )

                executor_digest = await self.fetch_executor_digest_or_none()
                executor_image_snapshot = build_expected_image_snapshot(executor_digest)

                # Fetch all rented executors from backend API
                rented_executors = await self.backend_client.get_all_rented_executors(
                    cycle_snapshot_block=job_block
                )
                if rented_executors is None:
                    logger.error(
                        _m(
                            "[sync] Failed to fetch rented executors, skipping this iteration",
                            extra=get_extra_info(self.default_extra),
                        ),
                    )
                    return

                # A fresh job-files directory for this cycle; the ones an express verification
                # still reads are kept (DAH-2958). The express lane uses the new one from here on.
                # Prepared before the cycle and the rollout window count: a failed obfuscator run retries next tick.
                # DAH-5899: the binary is built later, only if a stdin scrape fails.
                encrypted_files = self.file_encrypt_service.prepare_cycle_job_files(
                    keep_directories=self.job_file_directories_in_use
                )

                # DAH-3405: a push between two cycles opens the grace window here, after the last
                # early return and before the first job of this cycle runs against the new digest,
                # so an aborted iteration does not count as a cycle of the window.
                rollout_window = await self.observe_executor_rollout(executor_digest, job_block)
                if rollout_window.previous_reads_current(job_block):
                    # DAH-6560: no OUTDATED mark for the release Watchtower is still rolling out (8 cycles;
                    # the verdict-withholding window above stays at its own 2-cycle cap)
                    executor_image_snapshot = dataclasses.replace(
                        executor_image_snapshot,
                        rollout_previous_digest=normalize_sha256_digest(rollout_window.previous_digest),
                    )
                earlier = rollout_window.earlier_reading_current(job_block)
                if earlier:
                    executor_image_snapshot = dataclasses.replace(
                        executor_image_snapshot,
                        rollout_earlier_digests=tuple(filter(None, map(normalize_sha256_digest, earlier))),
                    )

                wave_started_at = time.monotonic()
                wave_cpu_started_at = time.process_time()
                logger.info(
                    _m(
                        "[sync] Send jobs to miners",
                        extra=get_extra_info(
                            {
                                **self.default_extra,
                                "miners": len(miners),
                                "current_block": current_block,
                                "job_batch_id": job_batch_id,
                            }
                        ),
                    ),
                )

                self.last_job_run_blocks = current_block
                if cycle_asked_for_now:
                    # Cleared here and not at the read: every return above this line means no
                    # cycle started, and the operator's request must survive to the next tick.
                    try:
                        await self.redis_service.clear_forced_validation_cycle_request()
                    except Exception as exc:
                        # the cycle has started and its job files are built; a lost clear only means one more forced cycle
                        logger.error(
                            _m(
                                "[sync] Failed to clear the forced validation cycle request",
                                extra=get_extra_info({**self.default_extra, "error": str(exc)}),
                            ),
                        )

                first_cycle = self.first_cycle_started_at is None
                if first_cycle:
                    self.first_cycle_started_at = datetime.now(UTC)
                self.cycle_inputs = CycleInputs(
                    encrypted_files=encrypted_files,
                    default_image_digests=default_image_digests,
                    executor_image_snapshot=executor_image_snapshot,
                    job_batch_id=job_batch_id,
                    fleet_known_since=self.first_cycle_started_at,
                    job_block=job_block,
                    rollout_window=rollout_window,
                    maintenance_ends={
                        executor_id: window.expiring_at
                        for executor_id, window in (
                            rented_executors.maintenance_windows_by_executor if rented_executors else {}
                        ).items()
                    },
                )
                self.miner_service.start_awaiting_wave_lists(
                    job_batch_id, [miner.hotkey for miner in miners]
                )
                if first_cycle and not settings.DRY_RUN:
                    # Queue the nodes a restart cut off before this wave asks their miners, or the
                    # wave takes them (minutes slower). The lane launches once each list is in.
                    try:
                        await self.express_lane.tick()
                    except Exception as exc:
                        logger.error(
                            _m(
                                "[express] Restart queue pass failed",
                                extra=get_extra_info({**self.default_extra, "error": str(exc)}),
                            ),
                        )
                self.open_wave_tally_and_holds(job_batch_id, rollout_window, job_block, rented_executors)
                # every listed rented pod's SSH (any status), probed once while the miners work
                pod_ssh_probe = asyncio.create_task(self.probe_rented_pod_ssh(rented_executors, job_batch_id))

                task_info = {}

                # request jobs
                jobs = [
                    asyncio.create_task(
                        self.request_wave_job(
                            payload=MinerJobRequestPayload(
                                job_batch_id=job_batch_id,
                                miner_hotkey=miner.hotkey,
                                miner_coldkey=miner.coldkey,
                                miner_address=miner.axon_info.ip,
                                miner_port=miner.axon_info.port,
                            ),
                            encrypted_files=encrypted_files,
                            rented_data=rented_executors,
                            default_docker_image_digests=default_image_digests,
                            executor_image_snapshot=executor_image_snapshot,
                        )
                    )
                    for miner in miners
                ]

                for miner, job in zip(miners, jobs):
                    task_info[job] = {
                        "miner_hotkey": miner.hotkey,
                        "miner_address": miner.axon_info.ip,
                        "miner_port": miner.axon_info.port,
                        "job_batch_id": job_batch_id,
                    }

                try:
                    all_job_results = {}
                    miner_coldkeys = {}

                    # asyncio.wait rejects an empty set.
                    if jobs:
                        done, pending = await asyncio.wait(jobs, timeout=settings.JOB_TIME_OUT - 50)
                    else:
                        done, pending = set(), set()

                    # Process completed jobs
                    for task in done:
                        try:
                            result = task.result()
                            if result:
                                miner_hotkey = result.get("miner_hotkey")
                                job_results: list[JobResult] = result.get("results", [])
                                miner_coldkey = result.get("miner_coldkey")

                                logger.info(
                                    _m(
                                        "[sync] Job_Result",
                                        extra=get_extra_info(
                                            {
                                                **self.default_extra,
                                                "miner_hotkey": miner_hotkey,
                                                "results": len(job_results)
                                            }
                                        ),
                                    ),
                                )

                                all_job_results[miner_hotkey] = job_results
                                miner_coldkeys[miner_hotkey] = miner_coldkey

                            else:
                                info = task_info.get(task, {})
                                miner_hotkey = info.get("miner_hotkey", "unknown")
                                job_batch_id = info.get("job_batch_id", "unknown")
                                logger.error(
                                    _m(
                                        "[sync] No_Job_Result",
                                        extra=get_extra_info(
                                            {
                                                **self.default_extra,
                                                "miner_hotkey": miner_hotkey,
                                                "job_batch_id": job_batch_id,
                                            }
                                        ),
                                    ),
                                )

                        except Exception as e:
                            logger.error(
                                _m(
                                    "[sync] Error processing job result",
                                    extra=get_extra_info(
                                        {
                                            **self.default_extra,
                                            "job_batch_id": job_batch_id,
                                            "error": str(e),
                                        }
                                    ),
                                ),
                            )

                    # Handle pending jobs (those that did not complete within the timeout)
                    if pending:
                        for task in pending:
                            info = task_info.get(task, {})
                            miner_hotkey = info.get("miner_hotkey", "unknown")
                            job_batch_id = info.get("job_batch_id", "unknown")

                            logger.error(
                                _m(
                                    "[sync] Job_Timeout",
                                    extra=get_extra_info(
                                        {
                                            **self.default_extra,
                                            "miner_hotkey": miner_hotkey,
                                            "job_batch_id": job_batch_id,
                                        }
                                    ),
                                ),
                            )
                            task.cancel()
                    # DAH-6951: the cycle end publishes every node itself; an early publish still running would land after it
                    await self.stop_early_publishes()

                    # DAH-4658: before the duplicate pass and the GPU count, so a carried result counts in both
                    # DAH-6564: one cycle-end read of the rented list, shared by the carry and the rental-change rule
                    rented_at_end = await self.rented_at_cycle_end(all_job_results)
                    await self.carry_scores_over_renter_gpu_resets(
                        all_job_results, rented_executors, miner_coldkeys, rented_at_end, job_block=job_block
                    )
                    # DAH-3405: the registry read once more at cycle end, so a push landing mid-cycle opens the window on
                    # this cycle's results; the carry and the withhold both see that one window (review 6089251564)
                    rollout_window = await self.observe_executor_rollout(
                        await self.fetch_executor_digest_or_none(), job_block, fallback=rollout_window
                    )
                    # DAH-7118: after the reset carry, before duplicates and GPU counts are settled
                    tally = self.miner_service.outage_tally
                    would_credit = await carry_rental_change_passes(
                        all_job_results,
                        self.redis_service,
                        rented_executors,
                        rented_at_end,
                        miner_coldkeys,
                        tally.published_early if tally else set(),
                        rollout_window,
                        job_block=job_block,
                    )
                    total_gpu_model_count_map = settle_cycle_results(
                        all_job_results,
                        {**self.default_extra, "job_batch_id": job_batch_id},
                        rented_executors,
                    )

                    try:
                        open_fd_count = len(os.listdir('/proc/self/fd'))
                    except FileNotFoundError:
                        open_fd_count = -1
                        logger.error("Failed to get open file descriptor count. Defaulting to -1.")

                    logger.info(
                        _m(
                            "Total GPU model count",
                            extra=get_extra_info(
                                {
                                    **self.default_extra,
                                    "job_batch_id": job_batch_id,
                                    "data": total_gpu_model_count_map,
                                }
                            ),
                        ),
                    )
                    NETWORK_GATE_TALLY.log_and_reset(
                        MIN_VERIFYX_EMA_DOWNLOAD_SPEED_MBPS,
                        {**self.default_extra, "job_batch_id": job_batch_id},
                    )

                    all_job_results, withheld_results = await self.withhold_verdicts_for_rollout(
                        all_job_results,
                        job_block,
                        job_batch_id,
                        rollout_window,
                        rented_executors,
                        rented_at_end,
                        window_read_at_end=True,
                    )
                    await remember_rented_scored_results(all_job_results, self.redis_service, job_block=job_block)

                    # DAH-2622: a miner whose machine passed validation must keep its UID even
                    # when it earned nothing this cycle. Overwrite, never accumulate. A miner with a
                    # withheld result (DAH-3405) got no verdict on that executor this cycle, so it
                    # is treated as active as well, and so is one whose passed copy another
                    # hotkey kept the score for.
                    self.active_hotkeys = {
                        miner_hotkey
                        for miner_hotkey, results in all_job_results.items()
                        # DAH-7118: a credited pass alone does not keep the miner active, as a withheld cycle would not
                        if any(
                            (result.is_successful and not result.carried_for_rental_change) or result.duplicate_kept_by
                            for result in results
                        )
                    } | session_kept_hotkeys(withheld_results)

                    incentive = IncentiveFactory.create(
                        config=self.incentive,
                        redis_service=self.redis_service,
                        # pass results from synthetic job
                        jobs_results=all_job_results,
                        total_gpu_model_count_map=total_gpu_model_count_map,
                    )
                    await incentive.calculate_mining_scores()

                    snapshot = incentive.get_snapshot()
                    await log_would_credit(would_credit, self.incentive, self.redis_service, snapshot)
                    # a cycle with no TAO price has no emission to estimate from: the last published estimates stay
                    if snapshot is not None and not incentive.price_missing:
                        estimates_started_at = time.perf_counter()
                        try:
                            await self.redis_service.set_incentive_snapshot(snapshot)
                            estimates = await precompute_all_estimates(
                                config=self.incentive,
                                snapshot=snapshot,
                                redis_service=self.redis_service,
                            )
                            await self.redis_service.set_gpu_estimates(estimates)
                            await self.redis_service.publish(GPU_ESTIMATES_CHANNEL, {"updated": True})
                            logger.info(
                                _m(
                                    "[sync] GPU estimates calculated successfully",
                                    extra=get_extra_info(
                                        {
                                            **self.default_extra,
                                            "duration_ms": round(
                                                (time.perf_counter() - estimates_started_at) * 1000, 2
                                            ),
                                            "gpu_models_count": len(estimates),
                                        }
                                    ),
                                )
                            )
                        except Exception as e:
                            logger.error(
                                _m(
                                    "[sync] Failed to precompute GPU estimates",
                                    extra=get_extra_info({**self.default_extra, "error": str(e)}),
                                ),
                                exc_info=True,
                            )

                    # PHASE 2: Calculate final weights with burning logic per cycle, over the miners this cycle
                    # asked: a list refreshed meanwhile would drop a hotkey whose node rows the cycle still reports

                    # Current subnet epoch for the referral feed's staleness guard. This MUST use
                    # the SAME numbering as the backend feed's epoch_index — see
                    # lium-io-backend services/subtensor.py::get_current_epoch_index:
                    #   epoch_index = (block + netuid + 1) // (tempo + 1)
                    # A plain block // tempo diverges from it and the gap grows without bound, so
                    # the feed would read as permanently stale once REFERRAL_EMISSION_SHARE > 0.
                    # Defensive: any failure just disables the staleness check (the client still
                    # fails closed on transport/parse/empty), never the cycle.
                    try:
                        _tempo = self.subtensor_client.get_tempo()
                        _netuid = self.subtensor_client.netuid
                        current_epoch = (
                            (self.subtensor_client.get_current_block() + _netuid + 1) // (_tempo + 1)
                            if _tempo
                            else None
                        )
                    except Exception:
                        current_epoch = None

                    cycle_scores = await incentive.calculate_final_weights(
                        miners=miners,
                        current_epoch=current_epoch,
                    )

                    # A cycle can run across wall-clock boundaries. Stamp every executor
                    # once, after scoring is final, so accounting and UTC day bucketing use
                    # one stable boundary across all downstream views. A cycle with no TAO price is not scored:
                    # its specs go out spec-only (scored_at None), so the backend books no emission row or notice
                    scored_at = datetime.now(UTC)
                    if not incentive.price_missing:
                        for results in incentive.job_results.values():
                            for result in results:
                                result.scored_at = scored_at

                    if incentive.price_missing:
                        # with no TAO price, live or saved, skip this weight update and keep the previous weights,
                        # so a made-up price never moves pay
                        logger.error(
                            _m(
                                "[sync] No TAO price: this cycle is not scored into the weights",
                                extra=get_extra_info({**self.default_extra, "job_batch_id": job_batch_id}),
                            ),
                        )
                        if settings.SETTLEMENT_MODE != SETTLEMENT_OFF:
                            await self.deliver_kept_cycle_reports(
                                job_batch_id, asyncio.get_running_loop().time() + SETTLEMENT_REPORTING_BUDGET_SECONDS
                            )
                    else:
                        # PHASE 3: Accumulate scores with burning applied
                        for miner_hotkey, score in cycle_scores.items():
                            self.miner_scores[miner_hotkey] = self.miner_scores.get(miner_hotkey, 0) + score
                        self.live_cycle_ids.append(job_batch_id)

                        if settings.SETTLEMENT_MODE != SETTLEMENT_OFF:
                            await self.report_cycle_scores(
                                cycle_scores,
                                cycle_node_shares(incentive.job_results),
                                self._settlement_burner(miners),
                                job_batch_id,
                                job_block,
                                scored_at,
                            )

                    # DAH-2748: a cycle where most nodes failed at the connect is our own
                    # outage, not theirs; reporting it would empty the market in one cycle.
                    cycle_results = [result for results in incentive.job_results.values() for result in results]
                    silenced_count = silence_availability_errors_on_our_own_outage(cycle_results)
                    if silenced_count:
                        logger.error(
                            _m(
                                "[sync] Most of the cycle could not be reached; reporting no availability errors",
                                extra={"silenced_results": silenced_count},
                            )
                        )
                        # DAH-5635: a node published early gets back what the last cycle published for it
                        if self.miner_service.outage_tally is not None:
                            published = self.miner_service.cycle_published_availability
                            for miner_hotkey, results in incentive.job_results.items():
                                mine = {uuid: e for (hotkey, uuid), e in published.items() if hotkey == miner_hotkey}
                                self.miner_service.outage_tally.restore_published_early(results, mine)

                    # each node's pod SSH observations ride on its result; a probed rented
                    # node the cycle has no result for gets one carrying only them. A withheld
                    # executor has a result this cycle, held back, so it gets none.
                    pod_ssh = await pod_ssh_probe
                    with_result = attach_pod_ssh(incentive.job_results, pod_ssh)

                    # Publish machine specs
                    published_executor_ids: list[str] = []
                    for miner_hotkey, results in incentive.job_results.items():
                        miner_coldkey = miner_coldkeys.get(miner_hotkey)
                        if miner_coldkey:
                            await self.miner_service.publish_machine_specs(
                                specs_to_publish(results), miner_hotkey, miner_coldkey
                            )
                            # an unpublished duplicate copy is still handled by this cycle: the
                            # express lane must not run it as a new node
                            published_executor_ids.extend(
                                result.executor_info.uuid
                                for result in results
                                if result.executor_info.uuid != FAILED_MINER_EXECUTOR_UUID
                            )

                    # built after the spec publish awaits: an express pass landing meanwhile must count too
                    reported = (
                        with_result
                        | {str(withheld.result.executor_info.uuid).lower() for withheld in withheld_results}
                        # the express lane's result under this cycle's id stands: no observations-only one over it
                        | {
                            uuid
                            for uuid, batch in self.miner_service.express_published.items()
                            if batch == job_batch_id
                        }
                    )
                    result_missing = pod_ssh_only_results(rented_executors, pod_ssh, reported, job_batch_id)
                    # Not the whole miner's batch, not scored: no scored_at, and not "validated" for
                    # the express lane below.
                    await self.publish_result_missing(result_missing, miners, miner_coldkeys, job_batch_id)
                    await self.publish_session_lost_findings(withheld_results, miner_coldkeys, pod_ssh)
                    await self.publish_withheld_pod_states(withheld_results)

                    # DAH-3405: a withheld executor was handled by this cycle too — the express
                    # lane must not treat it as never validated and run a first pass on it.
                    published_executor_ids.extend(
                        withheld.result.executor_info.uuid for withheld in withheld_results
                    )

                    # DAH-2958: everything published by a cycle is "validated" for the
                    # express lane; only what the portal lists beyond this set is new.
                    # Never lets a Redis blip end the cycle: the next cycle seeds again, and
                    # the wave's CYCLE_DONE claims keep the lane off those executors until then.
                    try:
                        await self.redis_service.mark_executors_validated(published_executor_ids)
                        self.miner_service.forget_cycle_done()
                    except Exception as exc:
                        logger.error(
                            _m(
                                "[sync] Failed to record validated executors for the express lane",
                                extra=get_extra_info({**self.default_extra, "error": str(exc)}),
                            ),
                        )

                    # A cycle with no miners validated nobody, so it keeps the post-restart
                    # warm-up closed: set_weights and the express lane wait for a scored cycle.
                    if jobs:
                        self.completed_cycles_since_start += 1

                    logger.info(
                        _m(
                            "[sync] All Jobs finished",
                            extra=get_extra_info(
                                {
                                    **self.default_extra,
                                    "job_batch_id": job_batch_id,
                                    "cycle_scores": cycle_scores,
                                    "accumulated_miner_scores": self.miner_scores,
                                    "open_fd_count": open_fd_count,
                                    "total_executors": incentive.total_executors,
                                    "successful_executors": incentive.successful_executors,
                                    "failed_executors": incentive.failed_executors,
                                    "withheld_executors": len(withheld_results),
                                    "completed_cycles_since_start": self.completed_cycles_since_start,
                                    "wave_duration_seconds": round(time.monotonic() - wave_started_at, 1),
                                    "miners": len(miners),
                                    "timed_out_miners": len(pending),
                                    "wave_cpu_seconds": round(time.process_time() - wave_cpu_started_at, 1),
                                }
                            ),
                        ),
                    )

                except Exception as e:
                    logger.error(
                        _m(
                            "[sync] Unexpected error",
                            extra=get_extra_info(
                                {
                                    **self.default_extra,
                                    "job_batch_id": job_batch_id,
                                    "error": str(e),
                                }
                            ),
                        ),
                        exc_info=True,
                    )
                finally:
                    # DAH-6951: a cycle that raised before its withhold decides its held resets here, with the window
                    # it knew at start; nothing of this cycle is left for the next one. A no-op once the withhold ran.
                    await self.send_held_verified_job_resets(job_batch_id, rollout_window, job_block)
                    await self.stop_early_publishes()
            else:
                remaining_blocks = (
                    current_block // settings.BLOCKS_FOR_JOB + 1
                ) * settings.BLOCKS_FOR_JOB - current_block

                logger.info(
                    _m(
                        "[sync] Remaining blocks for next job",
                        extra=get_extra_info(
                            {
                                **self.default_extra,
                                "remaining_blocks": remaining_blocks,
                                "last_job_run_blocks": self.last_job_run_blocks,
                                "current_block": current_block,
                            }
                        ),
                    ),
                )
        except Exception as e:
            logger.error(
                _m(
                    "[sync] Unknown error",
                    extra=get_extra_info(
                        {
                            **self.default_extra,
                            "error": str(e),
                        }
                    ),
                ),
                exc_info=True,
            )
        finally:
            # Persist the current accumulator on every cycle so an unclean
            # restart (SIGKILL / OOM / liveness preempt) does not lose the
            # in-memory state — graceful stop() alone is not enough.
            try:
                await self.redis_service.set(
                    MINER_SCORES_KEY, json.dumps(self.miner_scores)
                )
                await self.redis_service.set(LIVE_CYCLE_IDS_KEY, json.dumps(self.live_cycle_ids))
            except Exception as e:
                logger.warning(
                    _m(
                        "[sync] Failed to persist miner_scores",
                        extra=get_extra_info(
                            {**self.default_extra, "error": str(e)}
                        ),
                    ),
                )

    async def report_cycle_scores(
        self,
        cycle_scores: dict[str, float],
        node_shares: list[dict],
        burner_hotkey: str | None,
        job_batch_id: str,
        job_block: int,
        scored_at: datetime,
    ) -> None:
        """DAH-4001: hand the cycle's vector and per-node rows to the backend for delayed settlement. Never fails
        the cycle.

        A report the backend does not acknowledge is kept in Redis and replayed at every later cycle, so a
        backend outage delays a cycle's settlement instead of dropping its scores: under enforce nothing else
        ever submits them.
        """
        if burner_hotkey is None:
            # withheld shares have nowhere safe to go; a substitute recipient is worse than a skipped cycle
            logger.error(
                _m(
                    "[settlement] no verified burner in this cycle's miners; cycle not reported",
                    extra=get_extra_info({**self.default_extra, "cycle_id": job_batch_id}),
                )
            )
            return
        try:
            cycle_started_at = datetime.strptime(job_batch_id, "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
        except ValueError:
            cycle_started_at = scored_at
        payload = {
            "cycle_id": job_batch_id,
            "cycle_started_at": cycle_started_at.isoformat(),
            "scored_at": scored_at.isoformat(),
            "block": job_block,
            "burn_hotkey": burner_hotkey,
            "hotkey_scores": cycle_scores,
            "mode": settings.SETTLEMENT_MODE,
            "node_shares": node_shares,
        }
        loop = asyncio.get_running_loop()
        deadline = loop.time() + SETTLEMENT_REPORTING_BUDGET_SECONDS
        # kept before any network wait: the budget below may cut a delivery off, and the replay then sends it
        if not await self._keep_cycle_report(payload):
            # Redis could not keep it, so this send is its only chance: before anything else that needs Redis
            try:
                delivered = await asyncio.wait_for(
                    self._deliver_cycle_report(payload), timeout=SETTLEMENT_REPORTING_BUDGET_SECONDS
                )
            except TimeoutError:
                delivered = False
            if not delivered:
                logger.error(
                    _m(
                        "[settlement] cycle report neither kept nor delivered; its scores are lost",
                        extra=get_extra_info({**self.default_extra, "cycle_id": job_batch_id}),
                    )
                )
        await self.deliver_kept_cycle_reports(job_batch_id, deadline)

    async def deliver_kept_cycle_reports(self, job_batch_id: str, deadline: float) -> None:
        """Send the reports kept from earlier cycles until the loop time `deadline`. Every cycle runs it, also one that
        reports nothing of its own: a kept report sent only after the backend froze its window counts in none."""
        loop = asyncio.get_running_loop()
        try:
            await asyncio.wait_for(self._deliver_kept_settlement_reports(), timeout=max(0.0, deadline - loop.time()))
        except TimeoutError:
            logger.warning(
                _m(
                    "[settlement] reporting budget spent; undelivered kept reports wait for the next cycle",
                    extra=get_extra_info({**self.default_extra, "cycle_id": job_batch_id}),
                )
            )
        await self._cap_kept_cycle_reports()

    async def _deliver_kept_settlement_reports(self) -> None:
        await self._retry_pending_inclusion()
        await self._replay_unacked_cycle_reports()

    async def _deliver_cycle_report(self, payload: dict) -> bool:
        try:
            receipt = await self.backend_client.report_cycle_scores(payload)
        except BackendRejected as exc:
            # a 4xx is the report itself being wrong; keeping it would block every later report behind it
            logger.error(
                _m(
                    "[settlement] cycle report rejected by the backend; dropped",
                    extra=get_extra_info({**self.default_extra, "cycle_id": payload["cycle_id"], "error": str(exc)}),
                )
            )
            return True
        except Exception as exc:
            receipt = None
            logger.error(
                _m(
                    "[settlement] cycle report failed",
                    extra=get_extra_info({**self.default_extra, "cycle_id": payload["cycle_id"], "error": str(exc)}),
                )
            )
        if receipt is None:
            return False
        logger.info(
            _m(
                "[settlement] cycle reported",
                extra=get_extra_info(
                    {
                        **self.default_extra,
                        "cycle_id": receipt.cycle_id,
                        "created": receipt.created,
                        "hotkeys": len(payload["hotkey_scores"]),
                    }
                ),
            )
        )
        return True

    async def _keep_cycle_report(self, payload: dict) -> bool:
        try:
            await self.redis_service.lpush(UNACKED_CYCLE_REPORTS_KEY, json.dumps(payload).encode())
        except Exception as exc:
            logger.error(
                _m(
                    "[settlement] could not keep the cycle report; sending it once without replay",
                    extra=get_extra_info({**self.default_extra, "cycle_id": payload["cycle_id"], "error": str(exc)}),
                )
            )
            return False
        return True

    async def _cap_kept_cycle_reports(self) -> None:
        """Trimmed only after the cycle's delivery pass: trimming before it would drop the oldest report even when the
        backend is back and could take it. Past the cap during a long outage the oldest are dropped, and logged."""
        try:
            kept_count = await self.redis_service.llen(UNACKED_CYCLE_REPORTS_KEY)
            if kept_count <= UNACKED_CYCLE_REPORTS_MAX:
                return
            await self.redis_service.ltrim(UNACKED_CYCLE_REPORTS_KEY, UNACKED_CYCLE_REPORTS_MAX)
        except Exception as exc:
            logger.warning(
                _m("[settlement] could not cap the kept cycle reports", extra=get_extra_info({**self.default_extra, "error": str(exc)}))
            )
            return
        logger.error(
            _m(
                "[settlement] kept cycle reports over the cap; the oldest are dropped and their scores lost",
                extra=get_extra_info({**self.default_extra, "dropped": kept_count - UNACKED_CYCLE_REPORTS_MAX}),
            )
        )

    async def _replay_unacked_cycle_reports(self) -> None:
        try:
            kept = await self.redis_service.lrange(UNACKED_CYCLE_REPORTS_KEY)
        except Exception as exc:
            logger.warning(
                _m("[settlement] could not read kept cycle reports", extra=get_extra_info({**self.default_extra, "error": str(exc)}))
            )
            return
        # oldest first (lpush puts the newest at the head); the first failure ends the pass, so a backend that is
        # still down costs one timeout per cycle, not one per kept report
        for raw in reversed(kept):
            if not await self._deliver_cycle_report(json.loads(raw)):
                break
            try:
                await self.redis_service.lrem(UNACKED_CYCLE_REPORTS_KEY, raw)
            except Exception:
                pass

    async def report_live_weights(self, inclusion_block: int, cycle_ids: list[str]) -> None:
        """DAH-4001: tell the backend where live weights landed and which cycles they summed, so it credits the epochs
        they pay to those cycles instead of the last settled window. Kept in Redis before it is sent: a lost report
        misattributes epochs. Never fails the tempo."""
        report = {"inclusion_block": inclusion_block, "cycle_ids": cycle_ids}
        try:
            await self.redis_service.lpush(UNACKED_LIVE_WEIGHTS_KEY, json.dumps(report).encode())
        except Exception as exc:
            logger.error(
                _m(
                    "[settlement] could not keep the live weights report; sending it once without replay",
                    extra=get_extra_info({**self.default_extra, "inclusion_block": inclusion_block, "error": str(exc)}),
                )
            )
            await self._send_live_weights(report)
            return
        await self.drain_live_weights()
        try:
            # one report per tempo: past the cap during a long outage the oldest go, as for the cycle reports
            await self.redis_service.ltrim(UNACKED_LIVE_WEIGHTS_KEY, UNACKED_CYCLE_REPORTS_MAX)
        except Exception:
            pass

    async def drain_live_weights(self) -> None:
        """Send the kept live weights reports, oldest first, until one is not taken: after every tempo's submission in
        every mode, so the first failure costs one request per tempo and never delays a submission."""
        try:
            kept = list(reversed(await self.redis_service.lrange(UNACKED_LIVE_WEIGHTS_KEY)))
        except Exception as exc:
            logger.warning(
                _m("[settlement] could not read kept live weights reports", extra=get_extra_info({**self.default_extra, "error": str(exc)}))
            )
            return
        for raw in kept:
            if not await self._send_live_weights(json.loads(raw)):
                return
            try:
                await self.redis_service.lrem(UNACKED_LIVE_WEIGHTS_KEY, raw)
            except Exception:
                pass

    async def _send_live_weights(self, report: dict) -> bool:
        """Whether the report is done with: taken, or rejected as wrong (keeping it would block every later one)."""
        try:
            # bounded like the cycle reports: a hung backend costs one budget per tempo and the report stays kept
            receipt = await asyncio.wait_for(
                self.backend_client.report_live_weights(report["inclusion_block"], report["cycle_ids"]),
                timeout=SETTLEMENT_REPORTING_BUDGET_SECONDS,
            )
            return receipt is not None
        except BackendRejected as exc:
            logger.error(
                _m(
                    "[settlement] live weights report rejected by the backend; dropped",
                    extra=get_extra_info({**self.default_extra, "error": str(exc), **report}),
                )
            )
            return True
        except Exception as exc:
            logger.warning(
                _m(
                    "[settlement] live weights report failed; kept for the next tempo",
                    extra=get_extra_info({**self.default_extra, "error": str(exc), "inclusion_block": report["inclusion_block"]}),
                )
            )
            return False

    def _settlement_burner(self, miners) -> str | None:
        """The verified burner. A test network has none, so our own hotkey stands in; on mainnet a burner that fails
        its check is None and nothing is reported or paid to a substitute."""
        burner = verified_burner_hotkey(miners)
        if burner is None and settings.BITTENSOR_NETWORK != "finney":
            return self.backend_client.keypair.ss58_address
        return burner

    def _current_tempo(self) -> tuple[int, int, int]:
        tempo = int(self.subtensor_client.get_tempo())
        block = int(self.subtensor_client.get_current_block())
        return tempo_index(block, tempo), tempo, block

    def _current_block_or_none(self) -> int | None:
        try:
            return self.subtensor_client.get_current_block()
        except Exception:
            return None

    async def _fetch_settled_window(self, index: int, tempo: int):
        try:
            return await self.backend_client.get_settled_weights(index, tempo)
        except Exception as exc:
            logger.error(
                _m(
                    "[settlement] settled weights request raised",
                    extra=get_extra_info({**self.default_extra, "tempo_index": index, "error": str(exc)}),
                )
            )
            return None

    async def _submit_vector(self, vector: dict[str, float]) -> bool:
        try:
            return await self.subtensor_client.set_weights(
                miner_scores=vector,
                active_hotkeys=self.active_hotkeys,
                wait_for_inclusion=True,
                include_registered_scored=True,
            )
        except Exception as exc:
            logger.error(
                _m("[settlement] set_weights raised", extra=get_extra_info({**self.default_extra, "error": str(exc)}))
            )
            return False

    async def submit_settled_window(self) -> bool:
        """DAH-4001 enforce: submit the backend's settled vector for this tempo. When the backend cannot serve one
        (unreachable, or nothing scored in its window) submit nothing: the chain keeps paying the weights already
        in force, and an unreachable backend is asked again on the next tick. Returns whether this tempo is settled
        on chain."""
        index, tempo, block_before = self._current_tempo()
        if index == getattr(self, "_settled_tempo_done", None):
            return True
        # a window that landed but is not reported reads as not landed, and the next one would decide its deposits
        # again: it waits, and the landed vector stays in force meanwhile
        if not await self._retry_pending_inclusion():
            logger.error(
                _m(
                    "[settlement] an accepted window is not reported yet; the next one waits",
                    extra=get_extra_info({**self.default_extra, "tempo_index": index}),
                )
            )
            self._alert_if_near_activity_cutoff()
            return False
        # unreported, a refused window reads as landed and its cycles are never paid: the next one waits for the report
        if not await self._resolve_unlanded_windows(index, block_before):
            logger.error(
                _m(
                    "[settlement] a window that was never accepted is not reported yet; the next one waits",
                    extra=get_extra_info({**self.default_extra, "tempo_index": index}),
                )
            )
            self._alert_if_near_activity_cutoff()
            return False
        window = await self._fetch_settled_window(index, tempo)
        if window is None or not any(window.hotkey_scores.values()):  # all zero would land as uniform weights
            if window is not None:
                self._settled_tempo_done = index  # frozen empty: asking again only gets the same answer
            logger.error(
                _m(
                    "[settlement] no settled window; the weights in force stay",
                    extra=get_extra_info(
                        {
                            **self.default_extra,
                            "tempo_index": index,
                            "reason": "backend unreachable" if window is None else "empty window",
                        }
                    ),
                )
            )
            self._alert_if_near_activity_cutoff()
            return False
        accepted = await self._submit_vector(window.hotkey_scores)
        block = self._current_block_or_none()
        # the block read before the submission when the read after it fails: the window's deposits are owed
        # back only once its inclusion is reported, so it is never left unreported
        block = block if block is not None else block_before
        if accepted:
            self._settled_tempo_done = index
            await self._keep_unlanded(index, None)
            await self._confirm_inclusion(index, block)
        else:
            await self._keep_unlanded(index, (block_before, block))
            self._alert_if_near_activity_cutoff()
        logger.info(
            _m(
                "[settlement] window submitted" if accepted else "[settlement] window submission failed",
                extra=get_extra_info(
                    {
                        **self.default_extra,
                        "tempo_index": index,
                        "cycles": len(window.cycle_ids),
                        "hotkeys": len(window.hotkey_scores),
                        "withheld_shares": window.withheld_count,
                        "withheld_total": window.withheld_total,
                        "refunded_shares": window.refunded_count,
                        "refunded_total": window.refunded_total,
                        "mass_inactive_skipped": window.mass_inactive_skipped,
                    }
                ),
            )
        )
        return accepted

    async def _pending_inclusions(self) -> dict[str, int] | None:
        """None when Redis cannot be read: the caller must not write the map back, or it erases older entries."""
        try:
            kept = await self.redis_service.get(PENDING_INCLUSION_KEY)
        except Exception:
            return None
        return {**(json.loads(kept) if kept else {}), **self._unacknowledged_inclusions}

    async def _confirm_inclusion(self, index: int, block: int) -> bool:
        """Tell the backend the block read right after the chain accepted the tempo's vector (the extrinsic landed
        at or just before it); kept before the report, so a restart while it is in flight does not lose it, and
        retried until the backend answers. Returns whether it answered."""
        await self._keep_pending_inclusion(index, block)
        try:
            confirmed = await self.backend_client.report_settled_weights_result(index, block)
        except Exception as exc:
            logger.warning(
                _m(
                    "[settlement] inclusion report raised",
                    extra=get_extra_info({**self.default_extra, "tempo_index": index, "error": str(exc)}),
                )
            )
            confirmed = None
        # kept again when unanswered: the keep above may have met a Redis that has recovered since
        await self._keep_pending_inclusion(index, block if confirmed is None else None)
        return confirmed is not None

    async def _keep_pending_inclusion(self, index: int, block: int | None) -> None:
        # None drops the tempo's entry. Each tempo's stays until its own acknowledgement: a later one never clears it
        if block is None:
            self._unacknowledged_inclusions.pop(str(index), None)
        else:
            self._unacknowledged_inclusions[str(index)] = block
        pending = await self._pending_inclusions()
        if pending is None:
            logger.warning(
                _m(
                    "[settlement] could not read the pending inclusions; left as they are",
                    extra=get_extra_info({**self.default_extra, "tempo_index": index}),
                )
            )
            return
        if block is None:
            pending.pop(str(index), None)
        else:
            pending[str(index)] = block
        try:
            await self.redis_service.set(PENDING_INCLUSION_KEY, json.dumps(pending))
        except Exception as exc:
            logger.warning(
                _m("[settlement] could not keep the pending inclusions", extra=get_extra_info({**self.default_extra, "error": str(exc)}))
            )

    async def _retry_pending_inclusion(self) -> bool:
        """Whether every kept inclusion is acknowledged now; stops at the first one the backend does not take."""
        pending = await self._pending_inclusions()
        if pending is None:
            return False
        for index, block in sorted(pending.items()):
            if not await self._confirm_inclusion(int(index), int(block)):
                return False
        return True

    async def _unlanded_windows(self) -> dict[str, list[int]] | None:
        """None when Redis cannot be read: the caller must not write the map back, or it erases older entries."""
        try:
            kept = await self.redis_service.get(UNLANDED_WINDOWS_KEY)
        except Exception:
            return None
        return {**(json.loads(kept) if kept else {}), **self._unlanded}

    async def _keep_unlanded(self, index: int, attempt: tuple[int, int] | None) -> None:
        """Keep the tempo's failed attempt (its first attempt block stays), or drop the tempo with None."""
        key = str(index)
        unlanded = await self._unlanded_windows()
        if attempt is None:
            self._unlanded.pop(key, None)
            if unlanded is not None and key not in unlanded:
                return
        else:
            first = (unlanded or self._unlanded).get(key, attempt)[0]
            self._unlanded[key] = [first, attempt[1]]
        if unlanded is None:
            logger.warning(
                _m(
                    "[settlement] could not read the unlanded windows; left as they are",
                    extra=get_extra_info({**self.default_extra, "tempo_index": index}),
                )
            )
            return
        if attempt is None:
            unlanded.pop(key, None)
        else:
            unlanded[key] = self._unlanded[key]
        try:
            await self.redis_service.set(UNLANDED_WINDOWS_KEY, json.dumps(unlanded))
        except Exception as exc:
            logger.warning(
                _m("[settlement] could not keep the unlanded windows", extra=get_extra_info({**self.default_extra, "error": str(exc)}))
            )

    async def _resolve_unlanded_windows(self, index: int, block: int) -> bool:
        """Whether every earlier window that was never accepted is reported now: as included at the block our weights
        last landed at when that is after its first attempt (a failed call's extrinsic can still land), else as
        refused. Stops at the first one that cannot be read or reported yet."""
        unlanded = await self._unlanded_windows()
        if unlanded is None:
            return False
        for key, (first, last) in sorted(unlanded.items(), key=lambda item: int(item[0])):
            if int(key) >= index:
                continue  # its tempo is not over: it is still retried
            if block < last + UNLANDED_SETTLE_BLOCKS:
                return False
            try:
                landed_at = self.subtensor_client.get_last_update_block()
            except Exception as exc:
                logger.warning(
                    _m(
                        "[settlement] could not read where our weights last landed",
                        extra=get_extra_info({**self.default_extra, "tempo_index": int(key), "error": str(exc)}),
                    )
                )
                return False
            if landed_at >= first:
                if not await self._confirm_inclusion(int(key), landed_at):
                    return False
            elif not await self._report_refused(int(key)):
                return False
            await self._keep_unlanded(int(key), None)
        return True

    async def _report_refused(self, index: int) -> bool:
        try:
            answered = await self.backend_client.report_settled_weights_refused(index)
        except Exception as exc:
            logger.warning(
                _m(
                    "[settlement] refusal report raised",
                    extra=get_extra_info({**self.default_extra, "tempo_index": index, "error": str(exc)}),
                )
            )
            answered = None
        return answered is not None

    def _alert_if_near_activity_cutoff(self) -> None:
        """Error-log when no weights of ours were accepted for more than half the subnet's activity cutoff."""
        try:
            current_block = self.subtensor_client.get_current_block()
            blocks_since_update = self.subtensor_client.get_last_update(current_block)
            hyperparameters = self.subtensor_client.subtensor.get_subnet_hyperparameters(self.subtensor_client.netuid)
            activity_cutoff = int(hyperparameters.activity_cutoff)
        except Exception as exc:
            logger.warning(
                _m("[settlement] could not read activity cutoff", extra=get_extra_info({**self.default_extra, "error": str(exc)}))
            )
            return
        if blocks_since_update * 2 < activity_cutoff:
            return
        logger.error(
            _m(
                "[settlement] no accepted weights for more than half the activity cutoff; the validator goes inactive at the cutoff",
                extra=get_extra_info(
                    {
                        **self.default_extra,
                        "blocks_since_update": blocks_since_update,
                        "activity_cutoff": activity_cutoff,
                    }
                ),
            )
        )

    async def shadow_settled_window(self, live_scores: dict[str, float]) -> None:
        """DAH-4001 shadow: fetch this tempo's settled vector and log how far it sits from the live one just
        submitted. Never raises: shadow is a comparison and must not end the sync tick."""
        try:
            await asyncio.wait_for(
                self._log_settled_window_against_live(live_scores), timeout=SHADOW_COMPARISON_BUDGET_SECONDS
            )
        except Exception as exc:
            logger.error(
                _m("[settlement] shadow comparison failed", extra=get_extra_info({**self.default_extra, "error": str(exc)}))
            )

    async def _log_settled_window_against_live(self, live_scores: dict[str, float]) -> None:
        index, tempo, _ = self._current_tempo()
        if index == getattr(self, "_settled_tempo_done", None):
            return
        window = await self._fetch_settled_window(index, tempo)
        if window is None:
            logger.warning(
                _m("[settlement] shadow: backend unreachable", extra=get_extra_info({**self.default_extra, "tempo_index": index}))
            )
            return
        self._settled_tempo_done = index
        logger.info(
            _m(
                "[settlement] shadow window",
                extra=get_extra_info(
                    {
                        **self.default_extra,
                        "tempo_index": index,
                        "cycles": len(window.cycle_ids),
                        "hotkeys": len(window.hotkey_scores),
                        "withheld_shares": window.withheld_count,
                        "withheld_total": window.withheld_total,
                        "refunded_shares": window.refunded_count,
                        "refunded_total": window.refunded_total,
                        "mass_inactive_skipped": window.mass_inactive_skipped,
                        "share_moved_vs_live": round(share_moved(live_scores, window.hotkey_scores), 6),
                    }
                ),
            )
        )

    async def request_wave_job(self, **kwargs) -> dict | None:
        """One miner's wave request; its new executors that passed are listed now, and its unrented nodes that
        failed with an availability error are hidden now (DAH-5635), not at the cycle's end."""
        job = await self.miner_service.request_job_to_miner(**kwargs, hold_rollout_resets=True)
        await self.miner_service.publish_new_executors_at_pass(job)
        # DAH-6951: off the job's path: its registry read must not hold the job's results past the cycle's wait
        publish = asyncio.create_task(self.miner_service.publish_unreachable_early(job))
        self.early_publishes.add(publish)
        publish.add_done_callback(self.early_publishes.discard)
        return job

    def open_wave_tally_and_holds(
        self, job_batch_id: str, rollout_window: RolloutWindow, job_block: int, rented_executors
    ) -> None:
        """The wave's running outage share and its reset holds, set at cycle start."""
        # DAH-5635: a fresh running share per cycle. None inside an executor rollout window,
        # where the cycle withholds an unreachable verdict that an early publish would leak.
        # DAH-6951: a window this cycle's end opens (a push mid-cycle) is caught by the tally's rollout_digest,
        # set only when the tracker would open one on a push now
        covered = rollout_window.covers(job_block)
        tally = self.miner_service.outage_tally = (
            None
            if covered
            else RunningOutageTally(
                job_batch_id,
                frozenset(
                    str(executor_id).lower()
                    for executor_id in (rented_executors.executors if rented_executors else {})
                ),
                rollout_digest=(
                    rollout_window.digest
                    if rollout_window.grace_cycles > 0 and rollout_window.a_new_window_may_open()
                    else None
                ),
            )
        )
        # DAH-6951: the wave holds its resets for the cycle end only when a rollout window could withhold this
        # cycle's verdicts; otherwise each is sent at once, as at base. No later run drops a held reset: the cycle
        # end sends it unless the window it decides with withholds that run's own failure
        self.miner_service.task_service.open_hold_batch = (
            job_batch_id if covered or tally.rollout_digest is not None else None
        )

    async def stop_early_publishes(self) -> None:
        for publish in self.early_publishes:
            publish.cancel()
        await asyncio.gather(*self.early_publishes, return_exceptions=True)

    async def probe_rented_pod_ssh(self, rented_executors, job_batch_id: str) -> dict:
        """The cycle's pod SSH observations (services/pod_ssh_probe.py); {} when off or on any error."""
        if not settings.RENTED_POD_SSH_PROBE_ENABLED:
            return {}
        try:
            return await probe_rented_pods(
                rented_executors,
                timeout=settings.RENTED_POD_SSH_PROBE_TIMEOUT_SECONDS,
                concurrency=settings.RENTED_POD_SSH_PROBE_CONCURRENCY,
                job_batch_id=job_batch_id,
            )
        except Exception as exc:
            logger.error(
                _m(
                    "[sync] rented pod SSH probe failed; this cycle reports no observations",
                    extra=get_extra_info(
                        {**self.default_extra, "job_batch_id": job_batch_id, "error_type": type(exc).__name__}
                    ),
                ),
                exc_info=True,
            )
            return {}

    async def publish_result_missing(
        self, result_missing: dict[str, list[JobResult]], miners, miner_coldkeys: dict, job_batch_id: str
    ) -> None:
        """Publish the observations-only results (EXECUTOR_RESULT_MISSING), one miner at a time.

        The coldkey is the miner's answer's when it answered, else the metagraph's; a hotkey that is
        in neither is not registered any more and its nodes are skipped.
        """
        if not result_missing:
            return
        metagraph_coldkeys = {miner.hotkey: miner.coldkey for miner in miners}
        skipped = []
        for miner_hotkey, results in result_missing.items():
            miner_coldkey = miner_coldkeys.get(miner_hotkey) or metagraph_coldkeys.get(miner_hotkey)
            if not miner_coldkey:
                skipped.extend(result.executor_info.uuid for result in results)
                continue
            await self.miner_service.publish_machine_specs(
                results, miner_hotkey, miner_coldkey, is_whole_miner_batch=False
            )
        logger.info(
            _m(
                "[sync] rented nodes without a result reported with their pod SSH observations",
                extra=get_extra_info(
                    {
                        **self.default_extra,
                        "job_batch_id": job_batch_id,
                        "executors": sum(len(results) for results in result_missing.values()),
                        "skipped_unregistered": skipped,
                    }
                ),
            )
        )

    async def fetch_executor_digest_or_none(self) -> str | None:
        """The registry digest of EXECUTOR_IMAGE_REF, or None when it cannot be read.

        None makes the image check skip this cycle and (DAH-3405) leaves the rollout window as it
        was. Called at cycle start and, since DAH-3405, once more at cycle end; each call is a
        token GET and a manifest HEAD against Docker Hub, each with a 30-s timeout.
        """
        try:
            return await fetch_executor_image_digest()
        except Exception as exc:
            logger.error(
                _m(
                    "[sync] executor image digest fetch failed; image check skips this cycle and "
                    "the rollout window is left as it was",
                    extra=get_extra_info({**self.default_extra, "error": str(exc)}),
                ),
            )
            return None

    async def observe_executor_rollout(
        self,
        executor_digest: str | None,
        job_block: int,
        fallback: RolloutWindow | None = None,
    ) -> RolloutWindow:
        """DAH-3405: tell the tracker what the registry says now, in cycle `job_block`.

        Called at cycle start (a push between cycles) and again at cycle end (a push during the
        cycle — the 11 Sep case) with the start's window as `fallback`. When Redis fails the
        cycle keeps what it already knew; without that, it behaves as before this change: every
        failure is a verdict.
        """
        try:
            return await self.rollout_tracker.observe(executor_digest, job_block)
        except Exception as exc:
            logger.error(
                _m(
                    "[rollout-grace] rollout state unreadable; "
                    + ("the window seen at cycle start stands" if fallback else "every verdict stands this cycle"),
                    extra=get_extra_info({**self.default_extra, "error": str(exc)}),
                ),
            )
            if fallback is not None:
                return fallback
            return RolloutWindow(
                digest=executor_digest,
                previous_digest=None,
                started_at=None,
                opened_job_block=None,
                cycles_seen=0,
                grace_cycles=0,
            )

    async def carry_scores_over_renter_gpu_resets(
        self,
        all_job_results: dict[str, list[JobResult]],
        rented_executors: RentedExecutorsResponse | None,
        miner_coldkeys: dict[str, str | None],
        rented_now: RentedExecutorsResponse | None,
        *,
        job_block: int,
    ) -> None:
        """DAH-4658: only a node the backend still lists as rented carries its score over a GPU reset: at the cycle end
        (`rented_now`), or in this cycle's snapshot when the backend did not answer. DAH-5933: a no-task-time hold carries
        an idle node's too, and only on the cycle-end read itself."""
        if not has_renter_gpu_reset_holds(all_job_results):
            return
        rented = rented_now or rented_executors
        rented_executor_ids = {str(executor_id).lower() for executor_id in rented.executors} if rented else set()
        await carry_renter_gpu_reset_results(
            all_job_results,
            self.redis_service,
            rented_executor_ids,
            rented_executors,
            miner_coldkeys,
            rented_now,
            job_block=job_block,
        )

    def job_file_directories_in_use(self) -> set[str]:
        """The job-file directories to keep: the express lane's, and the published inputs' one, which an express
        tick reads until the new inputs are published."""
        keep = set(self.express_lane.directories_in_use())
        if self.cycle_inputs is not None:
            keep.add(self.cycle_inputs.encrypted_files.tmp_directory)
        return keep

    async def rented_at_cycle_end(
        self, all_job_results: dict[str, list[JobResult]]
    ) -> RentedExecutorsResponse | None:
        """The rented list now, read only when a renter GPU reset hold or a rental-change rule failure needs it.
        None when not needed or when the backend gives no answer (an exception counts as none)."""
        if not (has_renter_gpu_reset_holds(all_job_results) or has_rental_change_candidates(all_job_results)):
            return None
        try:
            return await self.backend_client.get_rented_executors_now()
        except Exception as exc:
            logger.warning(
                _m("[sync] Cycle-end rented list unreadable", extra=get_extra_info({**self.default_extra, "error": str(exc)}))
            )
            return None

    async def withhold_verdicts_for_rollout(
        self,
        all_job_results: dict[str, list[JobResult]],
        job_block: int,
        job_batch_id: str,
        window_at_cycle_start: RolloutWindow,
        rented_at_start: RentedExecutorsResponse | None = None,
        rented_at_end: RentedExecutorsResponse | None = None,
        window_read_at_end: bool = False,
    ) -> tuple[dict[str, list[JobResult]], list[WithheldVerdict]]:
        """DAH-3405: at cycle end, take the results the rollout explains out of the cycle.

        The push that recreates the fleet's containers can land in the middle of a cycle (11 Sep
        07:50Z did), so the registry is read once more here and the window opens on THIS cycle's
        results, before scoring and publishing see them. With `window_read_at_end` the caller already made that
        read (before the rental-change carry, which must see the same window) and passes its window in.
        """
        window = (
            window_at_cycle_start
            if window_read_at_end
            else await self.observe_executor_rollout(
                await self.fetch_executor_digest_or_none(), job_block, fallback=window_at_cycle_start
            )
        )
        standing, withheld_results = withhold_rollout_verdicts(all_job_results, window, job_block)
        await self.record_withheld_verdicts(window, withheld_results, job_batch_id, job_block)
        # decided with the window that withholds the verdicts, before anything of this cycle is published
        await self.send_held_verified_job_resets(job_batch_id, window, job_block)
        standing, held_for_gpu_reset = withhold_renter_gpu_reset_verdicts(standing)
        standing, session_lost = withhold_session_lost_verdicts(standing)
        rental_changed = []
        if rented_at_start is not None:
            tally = self.miner_service.outage_tally
            standing, rental_changed = await withhold_rental_change_verdicts(
                standing, rented_at_start, rented_at_end, self.redis_service, tally.published_early if tally else set()
            )
        return standing, withheld_results + held_for_gpu_reset + session_lost + rental_changed

    async def send_held_verified_job_resets(self, job_batch_id: str, window: RolloutWindow, job_block: int) -> None:
        """DAH-3405: decide every verified-job reset cycle `job_batch_id`'s wave runs held back: a reset is dropped
        when the rollout window withholds its own result (rollout_grace_reason), and sent otherwise. Each result is
        judged on itself, whether or not it reached the cycle end (a miner job cancelled at the wait timeout, a
        session-lost verdict): what would withhold its verdict drops its reset, nothing else does. A run that raised
        after holding its reset is judged on its error result. A reset Redis cannot take (a connection or timeout
        error) makes its run VALIDATOR_REDIS_UNAVAILABLE, as the same error did at base: the next withhold step takes
        that verdict out of the cycle, so the node is neither scored nor published without its reset, and the next
        cycle checks it again. Any other error ends the run as base's generic pipeline error did."""
        for held in self.miner_service.task_service.take_held_resets(job_batch_id):
            if held.result is not None and rollout_grace_reason(held.result, window, job_block) is not None:
                continue
            try:
                # reconciled with the record as it is now, in one transaction: a later pass of the node this cycle
                # may have written it, an express pass may write it meanwhile (DAH-6951)
                await self.redis_service.clear_verified_job_info(**held.reset, held=True)
            except Exception as exc:
                if held.result is not None:
                    if isinstance(exc, (redis.exceptions.ConnectionError, redis.exceptions.TimeoutError)):
                        held.result.failure_reason_code = VALIDATOR_REDIS_UNAVAILABLE
                        held.result.availability_errors = None
                    else:
                        # any other error ends the run as base's generic pipeline error did: scored, not withheld
                        held.result.failure_reason_code = None
                        held.result.availability_errors = []
                        held.result.log_status = "error"
                logger.error(
                    _m(
                        "[rollout-grace] could not send a held verified-job reset",
                        extra=get_extra_info(
                            {**self.default_extra, "executor_uuid": held.executor_id, "error": str(exc)}
                        ),
                    ),
                )

    async def publish_withheld_pod_states(self, withheld_results: list[WithheldVerdict]) -> None:
        """DAH-7816: a withheld verdict still delivers what its run observed of the node's pods (a container the
        backend is deleting found gone), with no spec and so no verdict. The backend's write is idempotent, so the
        session-lost publish's copy of the same states changes nothing."""
        for withheld in withheld_results:
            await self.miner_service.publish_pod_states(withheld.result, withheld.miner_hotkey)

    async def publish_session_lost_findings(
        self,
        withheld_results: list[WithheldVerdict],
        miner_coldkeys: dict[str, str | None],
        pod_ssh: dict[str, list] | None = None,
    ) -> None:
        """DAH-5718: a run whose session died in the port check has no score, but what its finished checks found (a
        GPU safety failure) still hides the node, and its rented pods' SSH observations still go out (review
        4470167895: billing reads a silent pod from them). Unscored (scored_at None) and not the miner's whole batch,
        like an early publish; with no finding availability_errors stays None, so the stored reasons are left alone.
        A finding goes out alone: the backend merges a session-lost report by reason code, and a validator-side copy
        of the earlier list goes stale (an express recheck clears a hold; review 4510532986). A run with neither
        publishes nothing."""
        pod_ssh = pod_ssh or {}
        for withheld in withheld_results:
            result = withheld.result
            executor_uuid = str(result.executor_info.uuid).lower()
            miner_coldkey = miner_coldkeys.get(withheld.miner_hotkey)
            if not result.session_lost_in_port_check or not miner_coldkey:
                continue
            result.pod_ssh = pod_ssh.get(executor_uuid, result.pod_ssh)
            if not result.availability_errors:
                result.availability_errors = None  # no finding: None leaves the stored reasons alone
            # review 4482976707: a reaped container's state (StaleContainerCleanupCheck) goes out too
            if not result.availability_errors and not result.pod_ssh and not result.pod_states:
                continue
            await self.miner_service.publish_machine_specs(
                [result], withheld.miner_hotkey, miner_coldkey, is_whole_miner_batch=False
            )

    async def record_withheld_verdicts(
        self,
        window: RolloutWindow,
        withheld_results: list[WithheldVerdict],
        job_batch_id: str,
        job_block: int,
    ) -> None:
        """DAH-3405: one line per cycle inside the window, and the window's running total."""
        if not window.covers(job_block):
            return
        withheld_count = len(withheld_results)
        logger.warning(
            _m(
                "[rollout-grace] cycle inside the executor image rollout window",
                extra=get_extra_info(
                    {
                        **self.default_extra,
                        "outcome": ROLLOUT_GRACE,
                        "job_batch_id": job_batch_id,
                        "job_block": job_block,
                        "withheld_executors": withheld_count,
                        **window.as_extra(),
                    }
                ),
            ),
        )
        try:
            await self.rollout_tracker.record_withheld(withheld_count)
        except Exception as exc:
            logger.error(
                _m(
                    "[rollout-grace] could not record the withheld count",
                    extra=get_extra_info({**self.default_extra, "error": str(exc)}),
                ),
            )

    async def start(self):
        logger.info(
            _m(
                "[start] Starting Validator in background",
                extra=get_extra_info({**self.default_extra, "dry_run": settings.DRY_RUN}),
            ),
        )
        try:
            await self.initiate_services()

            if not settings.DRY_RUN:
                # DAH-2958: ticks beside the cycle on this loop; coordination through
                # MinerService.in_flight.
                self.express_lane_task = asyncio.create_task(
                    self.express_lane.run(lambda: self.should_exit)
                )
                if settings.RENTED_POD_WATCH_INTERVAL_SECONDS > 0:
                    self.rented_pod_watch_task = asyncio.create_task(
                        self.rented_pod_watch.run(lambda: self.should_exit)
                    )
                # which code saturates the loop the lane shares with the wave (core/loop_sampler.py)
                self.loop_sampler_stop = start_loop_sampler()

            while not self.should_exit:
                await self.sync()
                # DAH-6011: only set, never cleared here, so a shutdown that lands mid-cycle ends the loop
                if settings.DRY_RUN:
                    self.should_exit = True
                else:
                    await asyncio.sleep(SYNC_CYCLE)

        except KeyboardInterrupt:
            logger.info(
                _m(
                    "[start] Validator killed by keyboard interrupt",
                    extra=get_extra_info(self.default_extra),
                ),
            )
            exit()
        except Exception as e:
            logger.info(
                _m(
                    "[start] Unknown error",
                    extra=get_extra_info({**self.default_extra, "error": str(e)}),
                ),
            )

    async def finish_running_cycle(self, task: asyncio.Task, wait_seconds: float = STOP_CYCLE_WAIT_SECONDS) -> bool:
        """DAH-6011: no new cycle starts, and the running one (if any) finishes, within `wait_seconds`.
        Past it the cycle is cancelled. True when it finished."""
        self.should_exit = True
        try:
            await asyncio.wait_for(asyncio.shield(task), wait_seconds)
            return True
        except TimeoutError:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            logger.warning(
                _m(
                    "[stop] Running cycle did not finish in time; cancelled",
                    extra=get_extra_info({**self.default_extra, "wait_seconds": wait_seconds}),
                ),
            )
            return False

    async def stop(self):
        logger.info(
            _m(
                "[stop] Stopping Validator process",
                extra=get_extra_info(self.default_extra),
            ),
        )

        self.should_exit = True
        if getattr(self, "loop_sampler_stop", None) is not None:
            self.loop_sampler_stop.set()

        # Cleanup subtensor client
        if hasattr(self, 'subtensor_client'):
            await SubtensorClient.shutdown()

        try:
            await self.redis_service.set(MINER_SCORES_KEY, json.dumps(self.miner_scores))
            await self.redis_service.set(LIVE_CYCLE_IDS_KEY, json.dumps(self.live_cycle_ids))
        except Exception as e:
            logger.info(
                _m(
                    "[stop] Failed to save miner_scores",
                    extra=get_extra_info({**self.default_extra, "error": str(e)}),
                ),
            )
