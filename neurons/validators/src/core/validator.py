import asyncio
import contextlib
import json
import os
import time
from datetime import UTC, datetime

import bittensor
from clients.backend_client import BackendClient
from clients.referral_feed_client import ReferralFeedClient
from clients.subtensor_client import ProviderPortalDataUnavailable, SubtensorClient
from core.wave_rollout import WaveRollout, snapshot_with_rollout_digests
from core.wave_publisher import WavePublisher
from core.miner_wave import MinerWave, SettledWave, WaveResults, WaveStart
from core.loop_sampler import start_loop_sampler
from core.settlement_service import SettlementService, SETTLEMENT_REPORTING_BUDGET_SECONDS
from core.settlement import cycle_node_shares
from incentive.base import BaseIncentive
from incentive.eligibility import earns_spot_rental_incentive, is_missing_discord_after_cutoff
from incentive.estimates import precompute_all_estimates
from incentive.policy import ScoringPolicy
from incentive.price_provider import cycle_prices
from incentive.rates import ScoringRates
from incentive.scoring import ScoredWave, ScoringInputs, build_scored_wave, prepare_mining_scores
from incentive.utils import cycle_monitor
from services.attestation_service import AttestationService
from services.default_docker_image_digest_service import (
    fetch_default_image_digests,
    shared_config_image_refs,
)
from services.docker_service import DockerService
from services.executor_image_policy import (
    build_expected_image_snapshot,
)
from services.executor_rollout import (
    ExecutorRolloutTracker,
    RolloutWindow,
    carry_rental_change_passes,
    log_would_credit,
    carry_renter_gpu_reset_results,
    has_renter_gpu_reset_holds,
    remember_rented_scored_results,
    has_rental_change_candidates,
    session_kept_hotkeys,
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
from services.host_report_events import HostReportWatcher, HostSilenceDetector
from services.matrix_validation_service import ValidationService
from services.miner_service import MinerService
from services.storage_operations import start_a_new_wave
from services.redis_service import (
    CACHED_TEMPLATE_TARGET_TTL_SECONDS,
    GPU_ESTIMATES_CHANNEL,
    PENDING_PODS_PREFIX,
    RedisService,
)
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.pod_ssh_probe import cycle_ssh_probes, probe_rented_pods
from services.rented_pod_watch import RentedPodWatch
from services.returned_host_recheck import ReturnedHostRecheck
from services.task.availability import RunningOutageTally
from services.task.checks.duplicate_executor import keep_one_executor_per_gpu, keep_one_miner_per_executor
from services.task.checks.verifyx import MIN_VERIFYX_EMA_DOWNLOAD_SPEED_MBPS
from services.task.snapshot_backup import SnapshotBackup
from services.task_service import JobResult, TaskService
from services.telemetry_registry import TelemetryRegistry
from services.verifyx_validation_service import NETWORK_GATE_TALLY, VerifyXValidationService

from core.config import settings
from core.express_lane import CycleInputs, ExpressLane
from core.log_message import StructuredLogger
from core.utils import get_logger
from services.ssh_service import SSHService

logger = get_logger(__name__)

SYNC_CYCLE = 12
# a round starts every BLOCKS_FOR_JOB blocks (~15 min); this long after the last one the chain stands still
STALLED_CHAIN_ROUND_SECONDS = 20 * 60
# blocks come every 12 s: weights sent on an older head wait minutes for an inclusion that cannot happen
STOPPED_HEAD_SECONDS = 120
BLOCK_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
# DAH-6011: on a rollout's SIGTERM the running cycle may finish for this long; the pod's
# terminationGracePeriodSeconds must be longer, or the kubelet's SIGKILL still cuts the cycle.
STOP_CYCLE_WAIT_SECONDS = 25 * 60
WEIGHT_MAX_COUNTER = 6
MINER_SCORES_KEY = "miner_scores"
LIVE_CYCLE_IDS_KEY = "settlement_live_cycle_ids"
SETTLEMENT_OFF = "off"
SETTLEMENT_SHADOW = "shadow"
SETTLEMENT_ENFORCE = "enforce"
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
        StructuredLogger(logger, default_extra).error(
            "[sync] Duplicate-executor pass failed; results left as they are",
            error=str(exc),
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


def parse_block_time(block_time: str) -> float | None:
    """`get_time_from_block`'s text, also a round's id, as time.time(); None when the block could not be read."""
    try:
        return datetime.strptime(block_time, BLOCK_TIME_FORMAT).timestamp()
    except ValueError:
        return None


class Validator:
    def __init__(self):

        self.should_exit = False
        self.last_job_run_blocks = 0
        self.last_round_started_at: float | None = None  # time.time()
        self.last_completed_job_block: int | None = None
        self.last_round_block = 0
        self._score_restore_pending = False
        self.default_extra = {}
        self.log = StructuredLogger(logger, self.default_extra)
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
        self.subtensor_client = await SubtensorClient.initialize(chain_reads_in_thread=True)

        ssh_service = SSHService()
        self.redis_service = RedisService()
        self.file_encrypt_service = FileEncryptService(ssh_service=ssh_service)
        self.validation_service = ValidationService()
        self.verifyx_validation_service = VerifyXValidationService()
        self.attestation_service = AttestationService(redis_service=self.redis_service)
        # DAH-3405: remembers the authorized executor digest and when it last changed.
        rollout_tracker = ExecutorRolloutTracker(redis_service=self.redis_service)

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
        self.snapshot_backup = SnapshotBackup(self.redis_service, task_service.pipeline_factory.snapshot_store)
        self.miner_service = MinerService(
            ssh_service=ssh_service,
            task_service=task_service,
            redis_service=self.redis_service,
            attestation_service=self.attestation_service,
        )
        self.rollout = WaveRollout(rollout_tracker, task_service, self.default_extra)
        self.miner_wave = MinerWave(self.miner_service, self.default_extra)
        self.express_lane = ExpressLane(
            miner_service=self.miner_service,
            redis_service=self.redis_service,
            backend_client=self.backend_client,
            subtensor_client=self.subtensor_client,
            cycle_inputs=self.express_lane_cycle_inputs,
            registry_digest=self.rollout.fetch_executor_digest_or_none,
        )
        telemetry_registry = TelemetryRegistry(self.redis_service.redis)
        self.host_report_watcher = HostReportWatcher(
            telemetry_registry=telemetry_registry,
            silence_detector=HostSilenceDetector(),
            subscribers=[
                ReturnedHostRecheck(
                    express_lane=self.express_lane,
                    spec_publisher=self.miner_service.spec_publisher,
                    wave_results=self.miner_service.wave_results,
                    telemetry_registry=telemetry_registry,
                    redis_service=self.redis_service,
                    backend_client=self.backend_client,
                )
            ],
        )
        # DAH-5215: re-probes rented pods' SSH between cycles; observe only.
        self.rented_pod_watch = RentedPodWatch(backend_client=self.backend_client)

        self.settlement = SettlementService(
            self.backend_client, self.redis_service, self.subtensor_client, self.default_extra
        )
        await self.restore_miner_scores()
        await self.snapshot_backup.restore_store_from_redis()
        await self.snapshot_backup.seed_passes_from_old_redis_state()
        try:
            await self.redis_service.delete(PENDING_PODS_PREFIX)
        except Exception as e:
            self.log.error("[initiate_services] Failed to clear pending pods", error=str(e))

    async def restore_miner_scores(self) -> None:
        # Restore the checkpoint and its scores from the same Redis snapshot.
        self._score_restore_pending = True
        try:
            scores, cycle_ids, completed = await self.redis_service.mget(
                [MINER_SCORES_KEY, LIVE_CYCLE_IDS_KEY, self.completed_job_block_key]
            )
            self.miner_scores = json.loads(scores) if scores is not None else {}
            self.live_cycle_ids = json.loads(cycle_ids or "[]")
            if completed is not None and not settings.DRY_RUN:
                self.last_completed_job_block = self.last_round_block = int(completed)
            self._score_restore_pending = False
        except Exception as e:
            self.log.error("[initiate_services] Failed to initialize miner_scores", error=str(e))
            return

        self.log.info("[initiate_services] miner scores", **self.miner_scores)

    def express_lane_cycle_inputs(self) -> CycleInputs | None:
        """DAH-2958: the express lane runs once the first cycle since start has begun (None before).
        The lane skips everything registered before `fleet_known_since` (that cycle's start, the inputs
        carry it), so it only ever takes executors no cycle since start could have known; one the running
        cycle does pick up is under its lock or in the wave's results, which the lane skips. Waiting for that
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
            self.log.warning(
                "[sync] Could not read the forced validation cycle request", error=str(exc)
            )
            return False

    async def sync(self):
        try:
            self.log.info("[sync] Syncing at subtensor")

            if self._score_restore_pending:
                await self.restore_miner_scores()
                if self._score_restore_pending:
                    return

            miners = await self.get_miners_or_none()
            if miners is None:
                return

            await self.set_weights_if_due()

            current_block = await self.subtensor_client.run_chain_read(self.subtensor_client.get_current_block)
            self.log.info("[sync] Current block", current_block=current_block)

            # Kept out of last_job_run_blocks on purpose: that field is the throttle's memory of
            # the previous cycle, and sync() can still return early below. Zeroing it would leave
            # the gate open on every following tick instead of running one cycle.
            cycle_asked_for_now = await self.an_operator_asked_for_a_cycle_now()

            blocks_due = current_block - self.last_job_run_blocks >= settings.BLOCKS_FOR_JOB
            # nodes nobody checks count as silent, so a stopped chain must not stop the rounds
            chain_stalled = (
                not blocks_due
                and self.last_round_started_at is not None
                and time.time() - self.last_round_started_at >= STALLED_CHAIN_ROUND_SECONDS
            )
            if cycle_asked_for_now or blocks_due or chain_stalled:
                await self.run_cycle(miners, current_block, cycle_asked_for_now, chain_stalled)
            else:
                self.log_remaining_blocks(current_block)
        except Exception as e:
            self.log.error("[sync] Unknown error", error=str(e), exc_info=True)
        finally:
            await self.persist_miner_scores()

    async def get_miners_or_none(self) -> list[bittensor.NeuronInfo] | None:
        # None when the provider portal has no reliable snapshot: the tick is skipped
        try:
            return await self.subtensor_client.get_miners()
        except ProviderPortalDataUnavailable as exc:
            self.log.error(
                "[sync] No reliable provider snapshot, skipping iteration", error=str(exc)
            )
            return None

    async def set_weights_if_due(self) -> None:
        # the accumulated cycle scores, once the chain says weights are due; an error never stops the tick
        try:
            if not await self.subtensor_client.should_set_weights():
                return
            if await self.chain_stands_still():
                # the scores stay for the first tick after the chain moves, and a due round is not held up
                self.log.warning("[set_weights] the chain stands still: not submitting")
                return
            if self.completed_cycles_since_start < 1:
                self.log.warning(
                    "[set_weights] post-restart warm-up: skipping until first cycle completes",
                    completed_cycles_since_start=self.completed_cycles_since_start,
                    miner_scores_size=len(self.miner_scores),
                )
            elif settings.DRY_RUN:
                self.log.info(
                    "[sync] DRY_RUN: Skipping set_weights to Bittensor",
                    miner_scores=self.miner_scores,
                )
                self.miner_scores = {}
                self.live_cycle_ids = []
            elif settings.SETTLEMENT_MODE == SETTLEMENT_ENFORCE:
                # DAH-4001: the accumulator is scored but not submitted; the backend's settled window is
                await self.settlement.submit_settled_window(self.active_hotkeys)
                self.miner_scores = {}
                self.live_cycle_ids = []
                # a live report left unacknowledged when settlement switched to enforce still goes out
                await self.settlement.drain_live_weights()
            else:
                await self.submit_live_weights()
        except Exception as e:
            self.log.error("[sync] Error setting weights", error=str(e))

    async def chain_stands_still(self) -> bool:
        # an unreadable head is not a stopped one: the submission is tried as before
        head = await self.settlement.current_block_or_none()
        if head is None:
            return False
        head_time = parse_block_time(await self.subtensor_client.get_time_from_block(head))
        return head_time is not None and time.time() - head_time > STOPPED_HEAD_SECONDS

    async def submit_live_weights(self) -> None:
        # the accumulator goes on chain as is; the backend learns the block it landed in
        if not await self.settlement.prepare_live_submission():
            return
        live_scores, live_cycle_ids = self.miner_scores, self.live_cycle_ids
        block_before = await self.settlement.current_block_or_none()
        accepted, block = await self.subtensor_client.set_weights(
            miner_scores=live_scores,
            active_hotkeys=self.active_hotkeys,
            wait_for_inclusion=True,
        )
        self.miner_scores = {}
        self.live_cycle_ids = []
        if accepted:
            # the block read after it landed, or before it when that read fails, as for a window
            block = block if block is not None else block_before
            if block is not None:
                await self.settlement.report_live_weights(block, live_cycle_ids)
            else:
                self.log.warning(
                    "[settlement] live weights landed but no block could be read; not reported"
                )
        # after the live submission: a slow or failing backend must not delay or skip it
        await self.settlement.drain_pending_after_live()
        if settings.SETTLEMENT_MODE == SETTLEMENT_SHADOW:
            await self.settlement.shadow_settled_window(live_scores)

    def log_remaining_blocks(self, current_block: int) -> None:
        remaining_blocks = (
            current_block // settings.BLOCKS_FOR_JOB + 1
        ) * settings.BLOCKS_FOR_JOB - current_block

        self.log.info(
            "[sync] Remaining blocks for next job",
            remaining_blocks=remaining_blocks,
            last_job_run_blocks=self.last_job_run_blocks,
            current_block=current_block,
        )

    @property
    def completed_job_block_key(self) -> str:
        return f"completed_job_block:{self.subtensor_client.netuid}:{self.subtensor_client.wallet.hotkey.ss58_address}"

    async def persist_miner_scores(self) -> None:
        # Persist the current accumulator on every cycle so an unclean
        # restart (SIGKILL / OOM / liveness preempt) does not lose the
        # in-memory state — graceful stop() alone is not enough.
        if self._score_restore_pending:
            return
        try:
            state = {
                MINER_SCORES_KEY: json.dumps(self.miner_scores),
                LIVE_CYCLE_IDS_KEY: json.dumps(self.live_cycle_ids),
            }
            # A restart must never skip a cycle whose scores were not saved.
            if self.last_completed_job_block is not None:
                state[self.completed_job_block_key] = str(self.last_completed_job_block)
            await self.redis_service.mset(state)
        except Exception as e:
            self.log.warning("[sync] Failed to persist miner_scores", error=str(e))

    async def run_cycle(
        self,
        miners: list[bittensor.NeuronInfo],
        current_block: int,
        cycle_asked_for_now: bool,
        chain_stalled: bool = False,
    ) -> None:
        # one validation cycle: every miner's nodes are checked, then settled, scored and published
        start = await self.open_cycle(miners, current_block, cycle_asked_for_now, chain_stalled)
        if start is None:
            return

        job_batch_id = start.inputs.job_batch_id
        job_block = start.inputs.job_block
        rollout_window = start.inputs.rollout_window
        # every listed rented pod's SSH (any status), probed once while the miners work
        token = cycle_ssh_probes.set({})
        try:
            pod_ssh_probe = asyncio.create_task(self.probe_rented_pod_ssh(start.rented_executors, job_batch_id))
            self.miner_service.wave_results.open(job_batch_id, start.rented_executors)
            jobs = self.miner_wave.launch_jobs(start)
        finally:
            cycle_ssh_probes.reset(token)

        try:
            wave = await self.miner_wave.collect_results(jobs, start)
            reader_hash = None if settings.DRY_RUN else settings.TELEMETRY_READER_PASSWORD_HASH
            if reader_hash:
                # Score carries replace list entries. Keep both sides of any shared-key conflict.
                observed = {miner: list(rows) for miner, rows in wave.results_by_hotkey.items()}

            # DAH-4658: before the duplicate pass and the GPU count, so a carried result counts in both
            # DAH-6564: one cycle-end read of the rented list, shared by the carry and the rental-change rule
            rented_at_end = await self.rented_at_cycle_end(wave.results_by_hotkey)
            await self.carry_scores_over_renter_gpu_resets(
                wave.results_by_hotkey, start.rented_executors, wave.coldkeys, rented_at_end, job_block=job_block
            )
            # DAH-3405: the registry read once more at cycle end, so a push landing mid-cycle opens the window on
            # this cycle's results; the carry and the withhold both see that one window (review 6089251564)
            rollout_window = await self.rollout.observe_executor_rollout(
                await self.rollout.fetch_executor_digest_or_none(), job_block, fallback=rollout_window
            )
            settled, open_fd_count = await self.settle_wave(start, wave, rented_at_end, rollout_window)
            scored = await self.score_cycle(start.miners, settled)
            # One accounting boundary for the cycle report and every published executor.
            scored_at = None if scored.price_missing else datetime.now(UTC)
            await self.book_cycle_scores(start, scored, scored_at)
            publisher = WavePublisher(self.miner_service.spec_publisher, self.default_extra)
            handled = await publisher.publish_cycle(
                start, wave, settled, scored, scored_at, pod_ssh_probe, self.miner_service.outage_tally
            )
            await self.mark_executors_validated(handled)
            if reader_hash:
                carried = frozenset(
                    str(row.executor_info.uuid)
                    for rows in wave.results_by_hotkey.values()
                    for row in rows
                    if row.carried_for_renter_gpu_reset or row.carried_for_rental_change
                )
                await TelemetryRegistry(self.redis_service.redis).publish(observed, reader_hash, carried=carried)

            # A cycle with no miners validated nobody, so it keeps the post-restart
            # warm-up closed: set_weights and the express lane wait for a scored cycle.
            if jobs:
                self.completed_cycles_since_start += 1
                if not settings.DRY_RUN and not scored.price_missing:
                    self.last_completed_job_block = job_block

            self.log_cycle_finished(start, wave, settled, scored, open_fd_count)

        except Exception as e:
            self.log.error(
                "[sync] Unexpected error", job_batch_id=job_batch_id, error=str(e), exc_info=True
            )
        finally:
            self.miner_service.wave_results.close()
            # DAH-6951: a cycle that raised before its withhold decides its held resets here, with the window
            # it knew at start; nothing of this cycle is left for the next one. A no-op once the withhold ran.
            await self.rollout.send_held_verified_job_resets(job_batch_id, rollout_window, job_block)
            await self.miner_wave.stop_early_publishes()
            # a dry run measures nothing: its empty store must not replace the copy a real validator left
            if not settings.DRY_RUN:
                # scores first: a slow write of the copy must not hold them back
                await self.persist_miner_scores()
                await self.snapshot_backup.save_store_to_redis()

    async def open_cycle(
        self,
        miners: list[bittensor.NeuronInfo],
        current_block: int,
        cycle_asked_for_now: bool,
        chain_stalled: bool = False,
    ) -> WaveStart | None:
        # A missing rented list skips this cycle and leaves a forced request pending.
        job_block = (current_block // settings.BLOCKS_FOR_JOB) * settings.BLOCKS_FOR_JOB
        completed_bucket = (
            None
            if self.last_completed_job_block is None
            else self.last_completed_job_block // settings.BLOCKS_FOR_JOB * settings.BLOCKS_FOR_JOB
        )
        if not cycle_asked_for_now and not chain_stalled and job_block == completed_bucket:
            # Wait for the next bucket, without counting a restored cycle as warm-up.
            self.last_job_run_blocks = job_block
            # after a restart on a stopped chain the next round is due by the start of the restored one: its id
            restored_id = (
                self.live_cycle_ids[-1]
                if self.live_cycle_ids
                else await self.subtensor_client.get_time_from_block(job_block)
            )
            self.last_round_started_at = parse_block_time(restored_id) or time.time()
            return None
        if chain_stalled:
            # the job block is the last round's: its time as id again would make the backend drop this round
            job_batch_id = datetime.now().strftime(BLOCK_TIME_FORMAT)
            # and its own number inside the bucket, the same for a retry: the backend's resume hold and the rollout
            # window count rounds by it. shortcut: 74 rounds (a day) per bucket, then the last number repeats
            job_block = min(max(job_block, self.last_round_block) + 1, job_block + settings.BLOCKS_FOR_JOB - 1)
        else:
            job_batch_id = await self.subtensor_client.get_time_from_block(job_block)

        digests_read_at = time.time()
        default_image_digests = await self.fetch_default_image_digests_or_empty()
        await self.note_default_image_refs_or_warn()
        await self.note_default_image_targets_or_warn(default_image_digests, digests_read_at)
        executor_digest = await self.rollout.fetch_executor_digest_or_none()
        executor_image_snapshot = build_expected_image_snapshot(executor_digest)

        # Fetch all rented executors from backend API
        rented_executors = await self.backend_client.get_all_rented_executors(
            cycle_snapshot_block=job_block
        )
        if rented_executors is None:
            self.log.error("[sync] Failed to fetch rented executors, skipping this iteration")
            return None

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
        rollout_window = await self.rollout.observe_executor_rollout(executor_digest, job_block)
        executor_image_snapshot = snapshot_with_rollout_digests(executor_image_snapshot, rollout_window, job_block)

        started_at = time.monotonic()
        cpu_started_at = time.process_time()
        self.log.info(
            "[sync] Send jobs to miners",
            miners=len(miners),
            current_block=current_block,
            job_batch_id=job_batch_id,
            chain_stalled=chain_stalled,
        )

        self.last_job_run_blocks = current_block
        self.last_round_block = job_block
        self.last_round_started_at = time.time()
        start_a_new_wave()
        if cycle_asked_for_now:
            # Cleared here and not at the read: every return above this line means no
            # cycle started, and the operator's request must survive to the next tick.
            await self.clear_forced_cycle_request()

        first_cycle = self.first_cycle_started_at is None
        if first_cycle:
            self.first_cycle_started_at = datetime.now(UTC)
        start = WaveStart(
            miners=miners,
            rented_executors=rented_executors,
            inputs=CycleInputs(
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
            ),
            started_at=started_at,
            cpu_started_at=cpu_started_at,
        )
        await self.open_wave(start, first_cycle)
        return start

    async def fetch_default_image_digests_or_empty(self) -> dict[str, str]:
        # DAH-2380: fetch default cache-template digests from Docker Hub at the
        # start of each job cycle, so verification compares executors against the
        # current tags. Fail-open — a Docker Hub hiccup must never block the cycle;
        # an empty snapshot makes the digest check skip (never penalizes a miner).
        try:
            return await fetch_default_image_digests()
        except Exception as exc:
            self.log.error(
                "[sync] default docker image digest fetch failed; digest checks skip this cycle",
                error=str(exc),
            )
            return {}

    async def note_default_image_refs_or_warn(self) -> None:
        # a default image that left the list and came back gets a new pre-pull window
        try:
            await self.redis_service.note_default_image_refs(shared_config_image_refs())
        except Exception as exc:
            self.log.warning(
                "[sync] default image refs not recorded; a returning default keeps its old window",
                error=str(exc),
            )

    async def note_default_image_targets_or_warn(
        self, default_image_digests: dict[str, str], digests_read_at: float
    ) -> None:
        # one write per default image per cycle; the cached-template checks then only read the switch window
        try:
            for image_ref, digest in default_image_digests.items():
                await self.redis_service.target_current_since(
                    image_ref,
                    f"{image_ref}@{digest}",
                    time.time(),
                    CACHED_TEMPLATE_TARGET_TTL_SECONDS,
                    digests_read_at,
                )
        except Exception as exc:
            self.log.warning("[sync] default image switch windows not recorded this cycle", error=str(exc))

    async def open_wave(self, start: WaveStart, first_cycle: bool) -> None:
        # The express lane and miner wave share the inputs published here.
        job_batch_id = start.inputs.job_batch_id
        self.cycle_inputs = start.inputs
        self.miner_service.start_awaiting_wave_lists(
            job_batch_id, [miner.hotkey for miner in start.miners]
        )
        if first_cycle and not settings.DRY_RUN:
            # Queue the nodes a restart cut off before this wave asks their miners, or the
            # wave takes them (minutes slower). The lane launches once each list is in.
            try:
                await self.express_lane.tick()
            except Exception as exc:
                self.log.error("[express] Restart queue pass failed", error=str(exc))
        self.open_wave_tally_and_holds(
            job_batch_id, start.inputs.rollout_window, start.inputs.job_block, start.rented_executors
        )

    async def clear_forced_cycle_request(self) -> None:
        try:
            await self.redis_service.clear_forced_validation_cycle_request()
        except Exception as exc:
            # the cycle has started and its job files are built; a lost clear only means one more forced cycle
            self.log.error(
                "[sync] Failed to clear the forced validation cycle request", error=str(exc)
            )

    async def settle_wave(
        self,
        start: WaveStart,
        wave: WaveResults,
        rented_at_end: RentedExecutorsResponse | None,
        rollout_window: RolloutWindow,
    ) -> tuple[SettledWave, int]:
        # the wave's results after the cycle-end carries, the duplicate pass and the rollout withhold
        job_batch_id = start.inputs.job_batch_id
        job_block = start.inputs.job_block
        # DAH-7118: after the reset carry, before duplicates and GPU counts are settled
        tally = self.miner_service.outage_tally
        would_credit = await carry_rental_change_passes(
            wave.results_by_hotkey,
            self.redis_service,
            start.rented_executors,
            rented_at_end,
            wave.coldkeys,
            tally.published_early if tally else set(),
            rollout_window,
            job_block=job_block,
        )
        total_gpu_model_count_map = settle_cycle_results(
            wave.results_by_hotkey,
            {**self.default_extra, "job_batch_id": job_batch_id},
            start.rented_executors,
        )

        try:
            open_fd_count = len(os.listdir("/proc/self/fd"))
        except FileNotFoundError:
            open_fd_count = -1
            logger.error("Failed to get open file descriptor count. Defaulting to -1.")

        self.log.info(
            "Total GPU model count", job_batch_id=job_batch_id, data=total_gpu_model_count_map
        )
        NETWORK_GATE_TALLY.log_and_reset(
            MIN_VERIFYX_EMA_DOWNLOAD_SPEED_MBPS,
            {**self.default_extra, "job_batch_id": job_batch_id},
        )

        all_job_results, withheld_results = await self.rollout.withhold_verdicts_for_rollout(
            wave.results_by_hotkey,
            job_block,
            job_batch_id,
            rollout_window,
            start.rented_executors,
            rented_at_end,
            tally=self.miner_service.outage_tally,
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

        settled = SettledWave(
            results_by_hotkey=all_job_results,
            withheld_results=withheld_results,
            total_gpu_model_count_map=total_gpu_model_count_map,
            would_credit=would_credit,
        )
        return settled, open_fd_count

    async def prepare_scoring(
        self, miners: list[bittensor.NeuronInfo], settled: SettledWave
    ) -> tuple[ScoringInputs, BaseIncentive]:
        # Freeze rates and eligibility for the miners this cycle asked, even across a refresh.
        policy = ScoringPolicy.current()
        config = self.incentive.model_copy(deep=True)
        portions = {
            model: await self.redis_service.get_portion_per_gpu_type(model)
            for model in settled.total_gpu_model_count_map
        }
        uptime_minutes = {}
        if not policy.skip_collateral_penalty:
            for rows in settled.results_by_hotkey.values():
                for row in rows:
                    if row.collateral_deposited or not row.score or row.gpu_model not in portions:
                        continue
                    executor = row.executor_info
                    key = ScoringRates.uptime_key(executor)
                    if key not in uptime_minutes:
                        uptime_minutes[key] = await self.redis_service.get_executor_uptime(executor)

        inputs = ScoringInputs(
            config=config,
            policy=policy,
            rates=ScoringRates(
                gpu_portions=portions,
                uptime_minutes=uptime_minutes,
                tao_price=None,
                alpha_rate=None,
                miner_pool_ratio=None,
                referral_weights={},
            ),
            miners=miners,
            results_by_hotkey=settled.results_by_hotkey,
            total_gpu_model_count_map=settled.total_gpu_model_count_map,
        )

        incentive = prepare_mining_scores(inputs)
        if config.algorithm == "rental_price":
            # A cached price can expire while the rental cost is being calculated.
            rates = inputs.rates.model_copy(
                update={
                    "tao_price": await cycle_prices.get_tao_price(self.redis_service),
                    "alpha_rate": await cycle_prices.get_alpha_rate(self.redis_service),
                    "miner_pool_ratio": await cycle_prices.get_miner_pool_ratio(self.redis_service),
                }
            )
            inputs = inputs.model_copy(update={"rates": rates})
        return inputs, incentive

    async def score_cycle(self, miners: list[bittensor.NeuronInfo], settled: SettledWave) -> ScoredWave:
        # Publishing estimates can cross an epoch boundary, so read the epoch afterwards.
        inputs, incentive = await self.prepare_scoring(miners, settled)
        incentive.finish_mining_scores(inputs.rates, observe_portions=cycle_monitor())
        snapshot = incentive.get_snapshot()
        await log_would_credit(settled.would_credit, self.incentive, self.redis_service, snapshot)
        if snapshot is not None and not incentive.price_missing:
            await self.publish_gpu_estimates(snapshot)

        epoch = await self.current_epoch_or_none()
        cycle_scores, burn_scores = incentive.weights_before_referrals(inputs.miners)
        inputs = await self.read_referral_weights(inputs, epoch)
        incentive.apply_referral_pool(cycle_scores, burn_scores, inputs.miners, inputs.rates.referral_weights)
        return build_scored_wave(inputs, incentive, snapshot, cycle_scores)

    async def read_referral_weights(self, inputs: ScoringInputs, epoch: int | None) -> ScoringInputs:
        # The completed inputs can be replayed without contacting the feed.
        if not (inputs.policy.referral_emission_share > 0):
            return inputs
        weights = await ReferralFeedClient().get_weights(current_epoch=epoch)
        rates = inputs.rates.model_copy(update={"referral_weights": weights})
        return inputs.model_copy(update={"rates": rates})

    async def publish_gpu_estimates(self, snapshot) -> None:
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
            self.log.info(
                "[sync] GPU estimates calculated successfully",
                duration_ms=round((time.perf_counter() - estimates_started_at) * 1000, 2),
                gpu_models_count=len(estimates),
            )
        except Exception as e:
            self.log.error("[sync] Failed to precompute GPU estimates", error=str(e), exc_info=True)

    async def current_epoch_or_none(self) -> int | None:
        # Current subnet epoch for the referral feed's staleness guard. This MUST use
        # the SAME numbering as the backend feed's epoch_index — see
        # lium-io-backend services/subtensor.py::get_current_epoch_index:
        #   epoch_index = (block + netuid + 1) // (tempo + 1)
        # A plain block // tempo diverges from it and the gap grows without bound, so
        # the feed would read as permanently stale once REFERRAL_EMISSION_SHARE > 0.
        # Defensive: any failure just disables the staleness check (the client still
        # fails closed on transport/parse/empty), never the cycle.
        try:
            _, tempo, block = await self.settlement.current_tempo()
            return (block + self.subtensor_client.netuid + 1) // (tempo + 1) if tempo else None
        except Exception:
            return None

    async def book_cycle_scores(self, start: WaveStart, scored: ScoredWave, scored_at: datetime | None) -> None:
        # the cycle's weights go into the accumulator and the settlement report, unless the TAO price, alpha rate or miner pool was missing
        job_batch_id = start.inputs.job_batch_id
        if scored_at is None:
            # with no TAO price, alpha rate or miner pool, skip this weight update and keep the previous weights,
            # so a made-up price never moves pay
            self.log.error(
                "[sync] No TAO price, alpha rate or miner pool: this cycle is not scored into the weights",
                job_batch_id=job_batch_id,
            )
            if settings.SETTLEMENT_MODE != SETTLEMENT_OFF:
                await self.settlement.deliver_kept_cycle_reports(
                    job_batch_id, asyncio.get_running_loop().time() + SETTLEMENT_REPORTING_BUDGET_SECONDS
                )
            return

        # PHASE 3: Accumulate scores with burning applied
        for miner_hotkey, score in scored.cycle_scores.items():
            self.miner_scores[miner_hotkey] = self.miner_scores.get(miner_hotkey, 0) + score
        self.live_cycle_ids.append(job_batch_id)

        if settings.SETTLEMENT_MODE != SETTLEMENT_OFF:
            await self.settlement.report_cycle_scores(
                scored.cycle_scores,
                cycle_node_shares(scored.results_by_hotkey),
                self.settlement.settlement_burner(start.miners),
                job_batch_id,
                # a block the chain has reached: a stalled round's own number can lie past the head
                start.inputs.job_block // settings.BLOCKS_FOR_JOB * settings.BLOCKS_FOR_JOB,
                scored_at,
            )

    async def mark_executors_validated(self, published_executor_ids: list[str]) -> None:
        # DAH-2958: everything published by a cycle is "validated" for the
        # express lane; only what the portal lists beyond this set is new.
        # Never lets a Redis blip end the cycle: the next cycle seeds again, and
        # the wave's recorded results keep the lane off those executors until the next wave opens.
        try:
            await self.redis_service.mark_executors_validated(published_executor_ids)
            self.miner_service.wave_results.note_cycle_recorded()
        except Exception as exc:
            self.log.error(
                "[sync] Failed to record validated executors for the express lane", error=str(exc)
            )

    def log_cycle_finished(
        self,
        start: WaveStart,
        wave: WaveResults,
        settled: SettledWave,
        scored: ScoredWave,
        open_fd_count: int,
    ) -> None:
        self.log.info(
            "[sync] All Jobs finished",
            job_batch_id=start.inputs.job_batch_id,
            cycle_scores=scored.cycle_scores,
            accumulated_miner_scores=self.miner_scores,
            open_fd_count=open_fd_count,
            total_executors=scored.total_executors,
            successful_executors=scored.successful_executors,
            failed_executors=scored.failed_executors,
            withheld_executors=len(settled.withheld_results),
            completed_cycles_since_start=self.completed_cycles_since_start,
            wave_duration_seconds=round(time.monotonic() - start.started_at, 1),
            miners=len(start.miners),
            timed_out_miners=wave.timed_out_miners,
            wave_cpu_seconds=round(time.process_time() - start.cpu_started_at, 1),
        )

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

    async def probe_rented_pod_ssh(self, rented_executors, job_batch_id: str) -> dict:
        """The cycle's pod SSH observations (services/pod_ssh_probe.py); {} when off or on any error."""
        if not settings.RENTED_POD_SSH_PROBE_ENABLED:
            return {}
        try:
            observations = await probe_rented_pods(
                rented_executors,
                timeout=settings.RENTED_POD_SSH_PROBE_TIMEOUT_SECONDS,
                concurrency=settings.RENTED_POD_SSH_PROBE_CONCURRENCY,
                job_batch_id=job_batch_id,
            )
            self.miner_service.is_rented_fleet_reachable = all(
                seen.fleet_ok for node_observations in observations.values() for seen in node_observations
            )
            return observations
        except Exception as exc:
            self.log.error(
                "[sync] rented pod SSH probe failed; this cycle reports no observations",
                job_batch_id=job_batch_id,
                error_type=type(exc).__name__,
                exc_info=True,
            )
            return {}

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
            self.log.warning("[sync] Cycle-end rented list unreadable", error=str(exc))
            return None

    async def start(self):
        self.log.info("[start] Starting Validator in background", dry_run=settings.DRY_RUN)
        try:
            await self.initiate_services()

            if not settings.DRY_RUN:
                # DAH-2958: ticks beside the cycle on this loop; coordination through
                # MinerService.node_locks.
                self.express_lane_task = asyncio.create_task(
                    self.express_lane.run(lambda: self.should_exit)
                )
                self.host_report_watcher_task = asyncio.create_task(
                    self.host_report_watcher.run(lambda: self.should_exit)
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
            self.log.info("[start] Validator killed by keyboard interrupt")
            exit()
        except Exception as e:
            self.log.info("[start] Unknown error", error=str(e))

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
            self.log.warning(
                "[stop] Running cycle did not finish in time; cancelled", wait_seconds=wait_seconds
            )
            return False

    async def stop(self):
        self.log.info("[stop] Stopping Validator process")

        self.should_exit = True
        if getattr(self, "loop_sampler_stop", None) is not None:
            self.loop_sampler_stop.set()

        # Cleanup subtensor client
        if hasattr(self, 'subtensor_client'):
            await SubtensorClient.shutdown()

        await self.persist_miner_scores()
        # the express lane drops measurements between cycles; a stop in that gap must not bring them back
        if getattr(self, "snapshot_backup", None) is not None and not settings.DRY_RUN:
            await self.snapshot_backup.save_store_to_redis()
