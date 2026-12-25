"""DAH-2958: verify and publish never-validated executors ahead of the 15-min cycle.

A new node is published only by the fleet-wide scored cycle, so it waits for the cycle boundary
(BLOCKS_FOR_JOB = 75 blocks, uniform 0–15 min) and then for the slowest miner in the fleet
(publish_machine_specs runs after asyncio.wait over every miner: +2–9 min). Node add → AVAILABLE
was p50 21.4 / p90 63.5 min over 175 onboardings, floor 8.2 min (RECOVERY report, 6 Sep 2026).

This lane runs beside Validator.sync() in the same process. Every tick it reads the portal's bulk
executor snapshot, picks the executors assigned to this validator that registered after the first
cycle since start began and that no cycle has published yet, and runs the SAME pipeline the cycle
runs — same job files, digests and image snapshot, same checks, as a first pass (DAH-3011) — on
each one, alone, then publishes the result spec-only (scored_at stays None, so the backend creates
the executor row but writes no incentive ledger row) under that cycle's job_batch_id, so its
prod_executors row lands on the cycle's time. The next scored cycle overwrites it as today.

The portal snapshot lists a self-hosted miner's node only after its first publish, so every
SELF_HOSTED_LIST_SECONDS the lane also asks each serving miner that is not routed through the
central miner for its executor list (the miner's POST /executors, a DB read) and adds the nodes
that appeared since its first answer to the snapshot.
"""

import asyncio
import logging
import os
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import bittensor
from clients.validator_portal_api import PortalExecutor, ValidatorPortalAPI, start_owner_hotkeys_read
from payload_models.payloads import MinerJobEnryptedFiles, MinerJobRequestPayload
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.executor_image_policy import ExpectedImageSnapshot, normalize_sha256_digest
from services.executor_rollout import RolloutWindow, rollout_grace_reason
from services.miner_service import MinerService
from services.node_check_locks import CheckOwner, NodeCheckLease, NodeOfMiner
from services.redis_service import EXPRESS_REDIS_SLOT
from services.task.messages import CYCLE_END_READ_REASONS, RENTED_AFTER_START_REASONS, ExecutorImageMessages
from services.task.models import VALIDATOR_REDIS_UNAVAILABLE
from services.task_service import JobResult

from core.config import settings
from core.utils import _m, get_extra_info
from core.wave_node_results import has_verdict_of_a_full_check

logger = logging.getLogger(__name__)

# One line per express verification; its registration_to_publish_s is the deploy metric.
EXPRESS_PUBLISHED_EVENT = "[express] Executor verified and published ahead of the cycle"
# Same line for a first pass that ran to a failed result (published so the provider sees why).
EXPRESS_FAILED_EVENT = "[express] Executor failed its first check, result published ahead of the cycle"
# A restart drops the in-memory queue and an express check in flight. Nodes registered this long
# before the first cycle since start and still not in the validated set get the lane again.
RESTART_LOOKBACK = timedelta(minutes=30)
# The miner did not return the executor (its portal snapshot is not refreshed yet, or the node is
# unreachable): try again later, a bounded number of times, then leave it to the normal cycle.
MAX_ATTEMPTS = 3
RETRY_SECONDS = 120
# The one deferral the validation fast path shortens (settings.EXPRESS_LANE_MINER_SNAPSHOT_RETRY_SECONDS):
# the central miner serves executors from a portal snapshot it refreshes every 30 s, so a node this
# validator's snapshot already lists is often one refresh away on the miner's side. Every other
# deferral keeps RETRY_SECONDS.
MINER_DID_NOT_RETURN_EXECUTOR = "miner did not return the executor"
# A first pass that failed is published (the provider sees why) and, with
# EXPRESS_LANE_FAILED_FIRST_PASS_RETRY_ENABLED, run again after this long instead of waiting for
# the next cycle (0–15 min to its boundary, then the wave): a node still pulling its images or
# drawing a cold bandwidth sample often passes a minute later. Same pipeline, same verdict rules.
FIRST_PASS_FAILED = "first pass failed"
FIRST_PASS_FAILED_RETRY_SECONDS = 60
FIRST_PASS_MAX_RUNS = 3
SESSION_LOST_IN_PORT_CHECK = "the validator's SSH session closed during the port check"
# A lost session is the validator's, not the node's, so it spends none of MAX_ATTEMPTS (which the
# miner's snapshot misses may already have used). Its own bound keeps a node whose session always
# drops from staying queued, and hidden from the wave, for good: ~20 min at RETRY_SECONDS.
SESSION_LOST_MAX_RUNS = 10
NO_TASK_TIME_FOR_THE_RENTAL_PROBE = "the task had no time left for the rental probe or VerifyX"
RENTED_DURING_THE_CHECK = "the backend found the node rented during the check"
# Self-hosted miners' executor lists: how often, how many miners at once, and the longest a miner
# that keeps not answering is skipped (one miss skips one interval, doubling per further miss).
# Each ask is bounded by REST_EXECUTOR_LIST_TIMEOUT (miner_service).
SELF_HOSTED_LIST_SECONDS = 60
SELF_HOSTED_LIST_CONCURRENCY = 8
SELF_HOSTED_LIST_FAILURE_BACKOFF_SECONDS = 600
# job_batch_id format the backend parses into the prod_executors row's time.
JOB_BATCH_ID_FORMAT = "%Y-%m-%d %H:%M:%S"
# DAH-5716, DAH-8886: a requested recheck of a validated node the wave measures itself (rented, or a RoCE or
# EFA host) runs only between two waves. The next cycle starts no earlier than BLOCKS_FOR_JOB blocks after
# this one; such a recheck starts only with at least RECHECK_MIN_SECONDS left, and is cut off
# RECHECK_MARGIN_SECONDS before that start. Any other recheck runs at once and its verdict counts for the
# wave open when it ends (WaveNodeResults).
SECONDS_PER_BLOCK = 12
RECHECK_MIN_SECONDS = 300
RECHECK_MARGIN_SECONDS = 60
# A request stays queued until its run publishes, for at most this many runs.
RECHECK_MAX_RUNS = 2


def _cycle_batch_id_or_clock(cycle_batch_id: str) -> str:
    """The cycle's id, or the clock when the cycle could not read its block time
    (SubtensorClient.get_time_from_block gives "Unknown"): the backend's write of a spec whose id
    does not parse fails before it lists the node, and a node checked ahead of the cycle must
    still be published."""
    try:
        datetime.strptime(cycle_batch_id, JOB_BATCH_ID_FORMAT)
    except (TypeError, ValueError):
        return datetime.now(UTC).strftime(JOB_BATCH_ID_FORMAT)
    return cycle_batch_id


@dataclass
class CycleInputs:
    """What the cycle prepared for its wave. The express lane reuses it verbatim, so an express
    verification is the cycle's pipeline with the cycle's job files, digests and image snapshot."""

    encrypted_files: MinerJobEnryptedFiles
    default_image_digests: dict[str, str]
    executor_image_snapshot: ExpectedImageSnapshot | None
    # The cycle's own job_batch_id. The backend parses it into the prod_executors row's time, and
    # the fleet charts group rows by that time, so an express publish carries it: with an id of
    # its own the node plots as a 1-2 node point between two fleet points.
    job_batch_id: str
    # When the first cycle since this process started began. That cycle asked every serving miner
    # for its executors, so an executor registered before it is long-known even when its miner
    # failed or was offline that cycle and it never reached the validated set; only executors
    # registered after this instant can be new to this validator.
    fleet_known_since: datetime
    # When this cycle's inputs were made (monotonic), the earliest base for the next cycle's start.
    started_at: float = field(default_factory=time.monotonic)
    # DAH-6013: executor id -> end (UTC) of the provider maintenance window the backend still holds it for. The
    # lane rechecks each node once its window has ended instead of leaving it to the next cycle.
    maintenance_ends: dict[str, datetime] = field(default_factory=dict)
    # The cycle's job block and the rollout window the cycle read for it (lio#2389 review): the lane reads this
    # window, never the registry, so an express result neither counts a cycle again nor waits on Docker Hub
    job_block: int | None = None
    rollout_window: RolloutWindow | None = None


@dataclass
class _Pending:
    executor: PortalExecutor
    miner_hotkey: str
    first_seen_at: datetime
    # first_seen_at replaced by the stamp in Redis, which outlives a validator restart
    first_seen_restored: bool = False
    attempts: int = 0
    not_before: float = 0.0  # monotonic
    # First passes that ran to a failed result; counted apart from attempts, which the miner's
    # snapshot misses may already have spent.
    failed_runs: int = 0
    # Runs whose validator session closed during the port check (no verdict).
    lost_sessions: int = 0
    # DAH-5716: monotonic end of a recheck that must end before the next wave (_cycle_bound_recheck_deadline).
    recheck_deadline: float | None = None
    # DAH-8886: a requested recheck of a validated node: the full check the wave runs, and its verdict counts
    # for the cycle.
    is_recheck_of_validated_node: bool = False
    # the wave that was current when the lane first saw this recheck request; a later wave's check of the node
    # serves the request
    wave_at_first_sight: str | None = None
    # the wave was asked to yield the node: its slot stays reserved until the wave lets go of the node
    asked_wave_to_yield: bool = False
    # the validator lost this recheck's session and repeats it at once: the wave still waits for its verdict
    runs_again_at_once: bool = False
    # Taken only because it was requested: never queued in _pending, so the wave never leaves it out.
    recheck_only: bool = False
    # Picked this tick because a recheck was requested; its run spends the request's budget.
    requested: bool = False
    # The request generation this run started from; ending it leaves a newer request queued (review 4510532999).
    recheck_generation: int | None = None


class _LaneOwnedNodes:
    """What the wave leaves to the lane (MinerService.express_queued): the lane's queue, minus a
    node whose failed-first-pass retry is due. The lane launches nothing for a miner the wave has
    not listed yet, and each cycle start marks every miner so, so a due retry could wait cycle
    after cycle while the wave kept leaving the node to the lane (DAH-6185); the wave runs it.
    A live view of the queue, never a copy."""

    def __init__(self, pending: dict[str, _Pending]):
        self._pending: dict[str, _Pending] = pending

    def _is_lane_owned(self, executor_id: str, now: float) -> bool:
        pending = self._pending.get(executor_id)
        return pending is not None and not (pending.failed_runs and pending.not_before <= now)

    def __contains__(self, executor_id: object) -> bool:
        return isinstance(executor_id, str) and self._is_lane_owned(executor_id, time.monotonic())

    def __iter__(self) -> Iterator[str]:
        now = time.monotonic()
        return iter([e for e in self._pending if self._is_lane_owned(e, now)])


class ExpressLane:
    def __init__(
        self,
        *,
        miner_service: MinerService,
        redis_service,
        backend_client,
        subtensor_client,
        cycle_inputs: Callable[[], CycleInputs | None],
        portal_api=ValidatorPortalAPI,
        registry_digest: Callable[[], Awaitable[str | None]] | None = None,
    ):
        self.miner_service = miner_service
        self.redis_service = redis_service
        self.backend_client = backend_client
        self.subtensor_client = subtensor_client
        # None until the first cycle since start has completed: that cycle publishes every
        # executor of every miner that answered and produces the job files, so nothing runs
        # before it.
        self.cycle_inputs = cycle_inputs
        self.portal_api = portal_api
        # The validator's read-only registry digest fetch (no rollout state is touched by it)
        self.registry_digest = registry_digest
        self._pending: dict[str, _Pending] = {}
        # The wave leaves what this lane has queued to it (MinerService._claim_for_cycle), through
        # a view of this dict, never rebound, so the wave always reads the current queue.
        self.miner_service.express_queued = _LaneOwnedNodes(self._pending)
        self._tasks: set[asyncio.Task] = set()
        self._my_hotkey: str | None = None
        # Given up on this process's watch (MAX_ATTEMPTS without the miner returning them); the
        # normal cycle owns them from here. In memory on purpose: a restart may try again.
        self._left_to_cycle: set[str] = set()
        # Job-files directory -> running verifications reading it. The validator keeps these
        # directories when it prepares the next cycle's files (FileEncryptService).
        self._directories_in_use: Counter[str] = Counter()
        # Self-hosted miner hotkey -> {executor id: when this lane first saw it listed}. None for
        # what the miner's first answer listed: known before this lane looked, the cycle's.
        self._self_hosted: dict[str, dict[str, datetime | None]] = {}
        self._self_hosted_backoff: dict[str, float] = {}  # miner hotkey -> monotonic
        self._self_hosted_misses: Counter[str] = Counter()  # miner hotkey -> misses in a row
        self._next_self_hosted_listing = 0.0  # monotonic
        self._listing: asyncio.Task | None = None
        self._owner_refresh: asyncio.Future | None = None  # DAH-6740
        # DAH-5716: runs started per queued recheck request.
        # shortcut: in memory, so a restart restarts the budget; the request's TTL still bounds it.
        self._recheck_runs: Counter[str] = Counter()
        # DAH-6013: (executor id, window end) already queued for a recheck, so a window is queued once.
        self._maintenance_end_rechecks: set[tuple[str, datetime]] = set()
        # Recheck-only runs kept between ticks, so a deferral and the lost-session count outlive one tick.
        self._recheck_pending: dict[str, _Pending] = {}

    def directories_in_use(self) -> set[str]:
        """Job-files directories a running express verification still reads."""
        return {path for path, count in self._directories_in_use.items() if count > 0}

    async def run(self, should_exit: Callable[[], bool]) -> None:
        logger.info(
            _m(
                "[express] Express lane started",
                extra=get_extra_info(
                    {
                        "tick_seconds": settings.express_lane_tick_seconds(),
                        "fast_path": settings.VALIDATION_FAST_PATH_ENABLED,
                        "max_in_flight": settings.EXPRESS_LANE_MAX_IN_FLIGHT,
                        "max_in_flight_per_miner": settings.EXPRESS_LANE_MAX_IN_FLIGHT_PER_MINER,
                    }
                ),
            )
        )
        while not should_exit():
            try:
                await self.tick()
            except Exception as exc:
                logger.error(
                    _m("[express] Tick failed", extra=get_extra_info({"error": str(exc)})),
                    exc_info=True,
                )
            await asyncio.sleep(settings.express_lane_tick_seconds())

    def _hotkey(self) -> str:
        if self._my_hotkey is None:
            self._my_hotkey = settings.get_bittensor_wallet().get_hotkey().ss58_address
        return self._my_hotkey

    async def tick(self) -> int:
        """One pass: discover, select under the caps, launch. Returns how many were launched."""
        # DAH-6740: every upload this validator signs reads the owner map, so it refreshes even when no wave runs; in the
        # background, so a slow portal never holds discovery
        if self._owner_refresh is None or self._owner_refresh.done():
            self._owner_refresh = start_owner_hotkeys_read()  # the same read the upload gate waits on
        inputs = self.cycle_inputs()
        if inputs is None:
            return 0

        self._start_self_hosted_listing()
        snapshot = await self.portal_api.get_all_executors()
        if snapshot is None:
            return 0
        snapshot = self._with_self_hosted(snapshot)

        validated = await self.redis_service.get_validated_executors()
        await self._request_rechecks_at_maintenance_end(inputs.maintenance_ends, snapshot)
        rechecks = await self.redis_service.get_executor_recheck_requests()
        candidates = self._select(snapshot, validated, inputs.fleet_known_since, rechecks)
        await self._restore_first_seen()
        for pending in candidates:
            pending.requested = pending.executor.id in rechecks
            if pending.requested:
                recheck_generation = await self.redis_service.get_executor_recheck_generation(pending.executor.id)
                if recheck_generation != pending.recheck_generation:
                    pending.recheck_generation = recheck_generation
                    pending.wave_at_first_sight = self._current_wave_job_batch_id()
            pending.is_recheck_of_validated_node = pending.requested and pending.executor.id in validated
        if not candidates:
            return 0
        # after a restart each run's upload waits for the first owner read (first_owner_hotkeys_read), in every lane
        return await self._launch(candidates)

    async def _restore_first_seen(self) -> None:
        """Newly queued executors take their first sighting from Redis (written now when there is none),
        so a restart neither resets first_seen_to_publish_s nor the logged discovery wait."""
        new = [p for p in self._pending.values() if not p.first_seen_restored]
        if not new:
            return
        stored = await self.redis_service.express_first_seen(
            [p.executor.id for p in new], datetime.now(UTC).timestamp()
        )
        for pending in new:
            pending.first_seen_restored = True
            if pending.executor.id in stored:
                pending.first_seen_at = datetime.fromtimestamp(stored[pending.executor.id], UTC)

    async def _request_rechecks_at_maintenance_end(
        self, maintenance_ends: dict[str, datetime], snapshot: dict[str, list[PortalExecutor]]
    ) -> None:
        """DAH-6013: queue a recheck of each node whose maintenance window has ended. The backend keeps such a node
        off the market until a pass that started after the window's end; the cycle's own pass may be up to a cycle
        away. Queued through the same Redis set as a provider's request, so a request that cannot run before the
        next wave waits there."""
        now = datetime.now(UTC)
        my_hotkey = self._hotkey()
        mine = {e.id for executors in snapshot.values() for e in executors if e.validator_hotkey == my_hotkey}
        current = {(executor_id, ends_at) for executor_id, ends_at in maintenance_ends.items() if executor_id in mine}
        self._maintenance_end_rechecks &= current
        for executor_id, ends_at in current - self._maintenance_end_rechecks:
            if ends_at <= now:
                await self.redis_service.request_executor_recheck(executor_id)
                self._maintenance_end_rechecks.add((executor_id, ends_at))

    def _start_self_hosted_listing(self) -> None:
        """Every SELF_HOSTED_LIST_SECONDS, in the background so a slow miner never holds a tick."""
        if (self._listing is not None and not self._listing.done()) or (
            time.monotonic() < self._next_self_hosted_listing
        ):
            return
        self._next_self_hosted_listing = time.monotonic() + SELF_HOSTED_LIST_SECONDS
        self._listing = asyncio.create_task(self._list_self_hosted_miners())

    async def _list_self_hosted_miners(self) -> None:
        try:
            central = self.subtensor_client.hotkeys_routed_via_central_miner
            now = time.monotonic()
            miners = [
                miner
                for miner in await self.subtensor_client.get_miners()
                if miner.axon_info.is_serving
                and miner.hotkey not in central
                and self._self_hosted_backoff.get(miner.hotkey, 0.0) <= now
            ]
            limit = asyncio.Semaphore(SELF_HOSTED_LIST_CONCURRENCY)

            async def list_one(miner: bittensor.NeuronInfo) -> None:
                async with limit:
                    executor_ids = await self.miner_service.list_executor_ids(miner)
                if executor_ids is None:
                    self._self_hosted_misses[miner.hotkey] += 1
                    # From the listing's start, so a one-interval skip ends at the next listing.
                    self._self_hosted_backoff[miner.hotkey] = now + min(
                        SELF_HOSTED_LIST_SECONDS
                        * 2 ** (self._self_hosted_misses[miner.hotkey] - 1),
                        SELF_HOSTED_LIST_FAILURE_BACKOFF_SECONDS,
                    )
                    return
                self._self_hosted_misses.pop(miner.hotkey, None)
                known = self._self_hosted.get(miner.hotkey)
                seen_at = datetime.now(UTC) if known is not None else None
                self._self_hosted[miner.hotkey] = {
                    executor_id: (known or {}).get(executor_id, seen_at)
                    for executor_id in executor_ids
                }

            await asyncio.gather(*(list_one(miner) for miner in miners))
        except Exception as exc:
            logger.error(
                _m(
                    "[express] Self-hosted miner listing failed",
                    extra=get_extra_info({"error": str(exc)}),
                ),
                exc_info=True,
            )

    def _with_self_hosted(
        self, snapshot: dict[str, list[PortalExecutor]]
    ) -> dict[str, list[PortalExecutor]]:
        """The snapshot plus the self-hosted miners' listed nodes it lacks, registered (as far as
        _select goes) when this lane first saw them; None keeps the cycle's ones out."""
        merged = dict(snapshot)
        my_hotkey = self._hotkey()
        for miner_hotkey, listed in self._self_hosted.items():
            in_snapshot = {executor.id for executor in snapshot.get(miner_hotkey, [])}
            merged[miner_hotkey] = [
                *snapshot.get(miner_hotkey, []),
                *(
                    PortalExecutor(id=executor_id, validator_hotkey=my_hotkey, created_at=seen_at)
                    for executor_id, seen_at in listed.items()
                    if executor_id not in in_snapshot
                ),
            ]
        return merged

    def _select(
        self,
        snapshot: dict[str, list[PortalExecutor]],
        validated: set[str],
        fleet_known_since: datetime,
        rechecks: set[str] = frozenset(),
    ) -> list[_Pending]:
        """Track this validator's never-validated executors; return the ones that may launch now, oldest
        registration first.

        An executor in rechecks (DAH-5716: its provider asked for a check) is taken even when
        validated before.
        """
        locks = self.miner_service.locks
        wave_results = self.miner_service.recheck_verdicts.wave_results
        my_hotkey = self._hotkey()
        now = time.monotonic()
        now_wall = datetime.now(UTC)

        present: set[str] = set()
        candidates: list[_Pending] = []
        for miner_hotkey, executors in snapshot.items():
            for executor in executors:
                if executor.validator_hotkey != my_hotkey:
                    continue
                new_to_lane = not (
                    executor.id in validated
                    or executor.id in self._left_to_cycle
                    # Registered well before the first cycle since start (or with no registration
                    # time to go by; RESTART_LOOKBACK covers what a restart cut off): long-known to this validator even if never published since
                    # the flag went on — its miner failed or was offline. The cycle owns it.
                    or executor.created_at is None
                    or executor.created_at < fleet_known_since - RESTART_LOOKBACK
                )
                recheck_requested = executor.id in rechecks
                if not new_to_lane and not recheck_requested:
                    continue
                present.add(executor.id)
                pending = self._pending.get(executor.id) or self._recheck_pending.get(executor.id)
                if pending is None:
                    pending = _Pending(
                        executor=executor,
                        miner_hotkey=miner_hotkey,
                        first_seen_at=now_wall,
                        recheck_only=not new_to_lane,
                        wave_at_first_sight=self._current_wave_job_batch_id(),
                    )
                    if new_to_lane:
                        self._pending[executor.id] = pending
                    else:
                        self._recheck_pending[executor.id] = pending
                owner = locks.owner_of(executor.id)
                if owner is CheckOwner.RECHECK or pending.not_before > now:
                    continue
                # DAH-8886: a requested recheck goes on to _launch, which asks the wave to yield the node
                if not recheck_requested and (
                    owner is CheckOwner.WAVE
                    or (
                        wave_results is not None
                        and (
                            wave_results.has_check_the_cycle_has_not_recorded_as_validated(miner_hotkey, executor.id)
                            or wave_results.has_verdict(miner_hotkey, executor.id)
                        )
                    )
                ):
                    continue
                # The wave has not received this miner's list yet (a cycle started seconds ago):
                # wait a tick, no attempt spent. See MinerService.miners_awaiting_wave_list.
                if miner_hotkey in self.miner_service.miners_awaiting_wave_list:
                    continue
                candidates.append(pending)

        # Removed from the portal (or validated by the cycle) before this lane got to it.
        for executor_id in [e for e in self._pending if e not in present and locks.owner_of(e) is None]:
            self._tell_wave_recheck_of_node_ended(self._pending.pop(executor_id), recheck_did_not_run=True)
        for executor_id in [e for e in self._recheck_pending if e not in present and locks.owner_of(e) is None]:
            self._tell_wave_recheck_of_node_ended(self._recheck_pending.pop(executor_id), recheck_did_not_run=True)

        # Oldest registration first; _launch applies the two caps that bound a registration flood.
        candidates.sort(key=lambda p: p.executor.created_at or p.first_seen_at)
        return candidates

    async def _launch(self, candidates: list[_Pending]) -> int:
        """Start one verification per candidate on the cycle's current job files, under the global in-flight cap
        and, for a self-hosted miner, the per-miner cap. A candidate that does not start spends no slot.

        Returns how many were started.
        """
        locks = self.miner_service.locks
        miners = {miner.hotkey: miner for miner in await self.subtensor_client.get_miners()}
        rented_data = await self.backend_client.get_all_rented_executors()
        if rented_data is None:
            logger.error(
                _m(
                    "[express] Failed to fetch rented executors, skipping this tick",
                    extra=get_extra_info({}),
                )
            )
            return 0

        # Read the inputs again, after the last await: a cycle that started during the awaits
        # above replaced them and removed the earlier job-files directory (nothing held it yet).
        # The validator's prep is synchronous and there is no await between here and the holds
        # below, so the directory these inputs name is the current one and each hold keeps it
        # until its verification ends.
        inputs = self._cycle_inputs_whose_job_files_exist()
        if inputs is None:
            return 0

        running_rechecks = locks.recheck_leases()
        waiting_for_the_wave_to_yield = [
            pending
            for pending in candidates
            if pending.asked_wave_to_yield and locks.owner_of(pending.executor.id) is CheckOwner.WAVE
        ]
        room = settings.EXPRESS_LANE_MAX_IN_FLIGHT - len(running_rechecks) - len(waiting_for_the_wave_to_yield)
        per_miner: Counter[str] = Counter(lease.miner_hotkey for lease in running_rechecks) + Counter(
            pending.miner_hotkey for pending in waiting_for_the_wave_to_yield
        )
        # The per-miner cap guards a self-hosted miner's one process. A hotkey routed through the
        # central miner can carry many providers' nodes on a shared service; only the global cap
        # bounds it (5 of the 10 longest first-pass waits on 5 Nov sat behind its 2 slots).
        central = self.subtensor_client.hotkeys_routed_via_central_miner
        rented_executor_ids = frozenset(str(rented_id).lower() for rented_id in rented_data.executors)
        rechecks_a_later_wave_served: list[_Pending] = []
        launched = 0
        rechecks_the_wave_may_wait_for = [
            pending for pending in candidates if pending.asked_wave_to_yield or pending.runs_again_at_once
        ]
        # a node the wave yielded goes first, so no other node takes the slot reserved for it
        for pending in sorted(candidates, key=lambda candidate: not candidate.asked_wave_to_yield):
            if pending in waiting_for_the_wave_to_yield:
                continue
            if room <= 0:
                break
            # the wave let go of the node, or was replaced by a new one: the reservation ended with it
            pending.asked_wave_to_yield = False
            pending.runs_again_at_once = False
            if (
                pending.miner_hotkey not in central
                and per_miner[pending.miner_hotkey] >= settings.EXPRESS_LANE_MAX_IN_FLIGHT_PER_MINER
            ):
                continue
            if pending.miner_hotkey in self.miner_service.miners_awaiting_wave_list:
                # A cycle started during the awaits above and its wave has not listed this miner.
                continue
            miner = miners.get(pending.miner_hotkey)
            if miner is None:
                pending.attempts += 1
                self._defer(pending, "miner is not among the serving opted-in miners")
                continue
            pending.recheck_deadline = None
            if pending.is_recheck_of_validated_node and self._wave_measures_node_itself(
                pending, rented_executor_ids
            ):
                if self._a_later_wave_checked_the_node(pending):
                    # the wave's own full check after the request is the recheck its provider asked for
                    rechecks_a_later_wave_served.append(pending)
                    continue
                pending.recheck_deadline = self._cycle_bound_recheck_deadline(inputs)
                if pending.recheck_deadline is None:
                    continue  # left in Redis: it runs once the wave has closed
            if locks.owner_of(pending.executor.id) is CheckOwner.WAVE:
                # The wave is on the node: it publishes a new node at its end, and yields a validated one to
                # its recheck between two steps; a later tick takes the freed node. Asked only with a slot
                # free for it, which stays reserved; no run is spent.
                # another miner's copy under the wave: its duplicate pass needs both rows, so the wave is not asked
                if pending.is_recheck_of_validated_node and not locks.is_checked_by_wave_for_another_miner(
                    pending.executor.id, pending.miner_hotkey
                ):
                    locks.ask_wave_to_yield(pending.executor.id, pending.miner_hotkey)
                    pending.asked_wave_to_yield = True
                    room -= 1
                    per_miner[pending.miner_hotkey] += 1
                continue
            lease = locks.take_for_recheck(pending.executor.id, pending.miner_hotkey)
            if lease is None:
                continue
            room -= 1
            per_miner[pending.miner_hotkey] += 1
            self._start_verification(pending, miner, inputs, rented_data, lease)
            launched += 1
        for pending in rechecks_the_wave_may_wait_for:
            was_reached = not (pending.asked_wave_to_yield or pending.runs_again_at_once)
            if was_reached and locks.owner_of(pending.executor.id) is not CheckOwner.RECHECK:
                self._tell_wave_recheck_of_node_ended(pending, recheck_did_not_run=True)
        # only here: an await inside the loop would let a new cycle remove the job files the runs above start on
        for pending in rechecks_a_later_wave_served:
            with suppress(Exception):
                await self._end_recheck(pending)
        return launched

    def _cycle_inputs_whose_job_files_exist(self) -> CycleInputs | None:
        inputs = self.cycle_inputs()
        if inputs is None:
            return None
        directory = inputs.encrypted_files.tmp_directory
        if not os.path.isdir(directory):
            # Something outside the validator removed the current cycle's files. A verification
            # without them fails as if the node had; skip the tick instead.
            logger.warning(
                _m(
                    "[express] Job files directory is missing, skipping this tick",
                    extra=get_extra_info({"directory": directory}),
                )
            )
            return None
        return inputs

    def _start_verification(
        self,
        pending: _Pending,
        miner: bittensor.NeuronInfo,
        inputs: CycleInputs,
        rented_data: RentedExecutorsResponse,
        lease: NodeCheckLease,
    ) -> None:
        # no await here: the hold on the job files directory is taken before a new cycle can remove it
        if pending.requested:
            self._recheck_runs[pending.executor.id] += 1
        self._directories_in_use[inputs.encrypted_files.tmp_directory] += 1
        task = asyncio.create_task(self._verify(pending, miner, inputs, rented_data, lease))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _tell_wave_recheck_of_node_ended(self, pending: _Pending, recheck_did_not_run: bool = False) -> None:
        # the wave waits for a node it left to a recheck, and checks one whose recheck gave it no verdict; a new
        # node's first pass records none, so only one that did not run goes back to the wave
        self.miner_service.recheck_verdicts.note_recheck_of_node_ended(
            NodeOfMiner.of(pending.miner_hotkey, pending.executor.id),
            wave_checks_node_left_without_verdict=recheck_did_not_run or pending.is_recheck_of_validated_node,
        )

    def _current_wave_job_batch_id(self) -> str | None:
        wave_results = self.miner_service.recheck_verdicts.wave_results
        return wave_results.job_batch_id if wave_results is not None else None

    def _wave_measures_node_itself(self, pending: _Pending, rented_executor_ids: frozenset[str]) -> bool:
        # the wave's row of such a node carries what a recheck has not: the renter's pod checks, the measured links
        executor_id = pending.executor.id.lower()
        wave_results = self.miner_service.recheck_verdicts.wave_results
        return (
            executor_id in rented_executor_ids
            or executor_id in self.miner_service.roce_or_efa_host_executor_ids
            or (wave_results is not None and wave_results.keeps_node_for_the_wave(executor_id))
        )

    def _a_later_wave_checked_the_node(self, pending: _Pending) -> bool:
        wave_results = self.miner_service.recheck_verdicts.wave_results
        return (
            wave_results is not None
            and wave_results.job_batch_id != pending.wave_at_first_sight
            and wave_results.was_checked_by_wave(pending.miner_hotkey, pending.executor.id)
        )

    def _cycle_bound_recheck_deadline(self, inputs: CycleInputs) -> float | None:
        """Monotonic end of a recheck that must not run into a wave; None while the wave is open or too little
        time is left before the next one."""
        wave_results = self.miner_service.recheck_verdicts.wave_results
        if wave_results is None or not wave_results.is_closed:
            return None
        deadline = inputs.started_at + settings.BLOCKS_FOR_JOB * SECONDS_PER_BLOCK - RECHECK_MARGIN_SECONDS
        return deadline if deadline - time.monotonic() >= RECHECK_MIN_SECONDS else None

    async def _verify(
        self,
        pending: _Pending,
        miner: bittensor.NeuronInfo,
        inputs: CycleInputs,
        rented_data: RentedExecutorsResponse,
        lease: NodeCheckLease,
    ) -> None:
        # this task's Redis commands (and its children's) use the express slot, not the wave's queue
        EXPRESS_REDIS_SLOT.set(True)
        executor_id = pending.executor.id
        directory = inputs.encrypted_files.tmp_directory
        # Counted against the node once the outcome is the node's (below); a verification the
        # validator itself spoiled is retried without spending one of MAX_ATTEMPTS.
        attempt = pending.attempts + 1
        started = time.monotonic()
        check_started_at = datetime.now(UTC)
        extra: dict[str, object] = {
            "executor_uuid": executor_id,
            "miner_hotkey": miner.hotkey,
            "attempt": attempt,
        }
        try:
            payload = MinerJobRequestPayload(
                # The cycle whose job files this run uses, even when the next cycle starts
                # before it publishes: that cycle's wave may publish the node under its own id.
                job_batch_id=_cycle_batch_id_or_clock(inputs.job_batch_id),
                miner_hotkey=miner.hotkey,
                miner_coldkey=miner.coldkey,
                miner_address=miner.axon_info.ip,
                miner_port=miner.axon_info.port,
            )
            job_timeout = (
                settings.JOB_TIME_OUT
                if pending.recheck_deadline is None
                else min(settings.JOB_TIME_OUT, max(0.0, pending.recheck_deadline - started))
            )
            job = await asyncio.wait_for(
                self.miner_service.request_job_to_miner(
                    payload=payload,
                    encrypted_files=inputs.encrypted_files,
                    rented_data=rented_data,
                    default_docker_image_digests=inputs.default_image_digests,
                    executor_image_snapshot=inputs.executor_image_snapshot,
                    executor_id=executor_id,
                    # A never scored node gets right-sized probes (DAH-3011), a validated one the wave's check.
                    first_pass=not pending.is_recheck_of_validated_node,
                    job_timeout=job_timeout,
                    express_lease=lease,
                ),
                timeout=job_timeout,
            )
            if not os.path.isdir(directory):
                # The hold keeps this directory across cycles, so it went away by another hand.
                # The pipeline reports a missing upload (UploadFilesCheck, the scrape's binary
                # fallback) as the node's failure; the node did nothing. Discard, retry later.
                logger.warning(
                    _m(
                        "[express] Job files were removed during the verification, result discarded",
                        extra=get_extra_info({**extra, "directory": directory}),
                    )
                )
                pending.not_before = time.monotonic() + RETRY_SECONDS
                return
            pending.attempts = attempt
            # Only this executor's own result: a miner-level failure comes back under the
            # failed-miner sentinel uuid and a manual rental elsewhere on the miner is not ours.
            results = [
                result
                for result in (job or {}).get("results", [])
                if result.executor_info.uuid == executor_id
            ]
            if not results:
                self._defer(pending, MINER_DID_NOT_RETURN_EXECUTOR)
                return
            for result in results:
                # published under the cycle's id; the backend reads this against a maintenance window's end
                result.check_started_at = check_started_at
            await self._publish(pending, miner, results, extra, started)
        except Exception as exc:
            pending.attempts = attempt
            logger.error(
                _m(
                    "[express] Verification failed before a result could be published",
                    extra=get_extra_info({**extra, "error": str(exc)}),
                ),
                exc_info=True,
            )
            self._defer(pending, str(exc))
        finally:
            # The budget's last run ended, whatever its outcome: so does the request. Before the
            # in-flight entry goes, so no tick starts a further run in between.
            try:
                if pending.requested and self._recheck_runs.get(executor_id, 0) >= RECHECK_MAX_RUNS:
                    with suppress(Exception):
                        await self._end_recheck(pending)
            finally:
                # a cancel during the await above must not keep the node, the wave or the job files held
                # told once the node is free: a wave that learns earlier would find the recheck still on it
                self.miner_service.release_lease_once_probe_container_is_gone(
                    lease,
                    on_released=None
                    if pending.runs_again_at_once
                    else lambda: self._tell_wave_recheck_of_node_ended(pending),
                )
                self._directories_in_use[directory] -= 1
                if self._directories_in_use[directory] <= 0:
                    del self._directories_in_use[directory]

    async def _publish(
        self,
        pending: _Pending,
        miner: bittensor.NeuronInfo,
        results: list[JobResult],
        extra: dict[str, object],
        started: float,
    ) -> None:
        """Publish the executor's own result spec-only, record it as validated, log the metric.

        Published as the pipeline produced it — no incentive, scored_at None — so the backend
        creates/updates the executor row (AVAILABLE when the score is positive) but writes no
        incentive_per_validator_cycle row: is_provider_emission_cycle_eligible needs scored_at.
        The next scored cycle overwrites the row as today.
        """
        executor_id = pending.executor.id
        result = results[0]
        if not (result.score > 0 or result.job_score > 0) or result.session_lost_in_port_check:
            # An earlier pass in this batch must not keep the fallback off (review 4558893416).
            self.miner_service.spec_publisher.express_published.pop(executor_id.lower(), None)
            self.miner_service.spec_publisher.express_published_miner.pop(executor_id.lower(), None)
            self.miner_service.spec_publisher.express_passed_at.pop(executor_id.lower(), None)
        if result.session_lost_in_port_check:
            # The run has no verdict: its findings still go out, and it is retried without spending one of
            # MAX_ATTEMPTS (bounded by SESSION_LOST_MAX_RUNS), neither a failed first pass nor validated.
            if result.availability_errors or result.pod_states:
                await self.miner_service.spec_publisher.publish_machine_specs(
                    results, miner.hotkey, miner.coldkey, is_whole_miner_batch=False
                )
            pending.attempts -= 1  # _verify counted this run
            pending.lost_sessions += 1
            if pending.requested:
                # review 4491025356: a lost session spends none of the recheck's runs; its own bound ends it
                self._recheck_runs[executor_id] -= 1
                if pending.lost_sessions >= SESSION_LOST_MAX_RUNS:
                    with suppress(Exception):
                        await self._end_recheck(pending)
            self._defer(pending, SESSION_LOST_IN_PORT_CHECK)
            return
        if result.failure_reason_code in CYCLE_END_READ_REASONS:
            # DAH-5933: a result the scored cycle holds for its cycle-end rented read (a budget stop, a rental the
            # backend found during the check, a renter's create since cycle start) has no verdict: no failed first
            # pass goes out; asked again within MAX_ATTEMPTS, then the cycle carries or withholds it
            rented = result.failure_reason_code in RENTED_AFTER_START_REASONS
            # DAH-7816: no verdict, but what it observed of the node's pods still goes out
            await self.miner_service.spec_publisher.publish_pod_states(result, miner.hotkey)
            self._defer(pending, RENTED_DURING_THE_CHECK if rented else NO_TASK_TIME_FOR_THE_RENTAL_PROBE)
            return
        if result.failure_reason_code == VALIDATOR_REDIS_UNAVAILABLE:
            # DAH-5805: the validator's own Redis ended the run, so it has no verdict; the cycle withholds such a run
            # (withhold_renter_gpu_reset_verdicts), and published here it would be a zero the node never earned
            self._left_to_cycle.add(executor_id)
            self._pending.pop(executor_id, None)
            logger.info(
                _m(
                    "[express] Executor left to the normal cycle: the validator's Redis ended its run",
                    extra=get_extra_info({"executor_uuid": executor_id, "attempt": pending.attempts}),
                )
            )
            return
        passed = result.score > 0 or result.job_score > 0
        if not passed and await self._rollout_explains(result):
            # lio#2389 review: a failure the executor-image rollout explains gets no verdict in the cycle; published
            # here it would be a zero that takes a node updating right after the push off the rent list
            self._left_to_cycle.add(executor_id)
            self._pending.pop(executor_id, None)
            logger.info(
                _m(
                    "[express] Executor left to the normal cycle: the rollout explains its failure",
                    extra=get_extra_info(
                        {"executor_uuid": executor_id, "reason_code": result.failure_reason_code, "attempt": pending.attempts}
                    ),
                )
            )
            return
        if pending.is_recheck_of_validated_node and not has_verdict_of_a_full_check(result):
            # a withheld verdict is no zero: published, it would replace the wave's pass of the node
            self._defer(pending, result.failure_reason_code)
            return
        if pending.is_recheck_of_validated_node and result.run_id is not None:
            # DAH-8886: only a run with a verdict; one without (above) never replaces the wave's own check
            self.miner_service.recheck_verdicts.record(result, miner.hotkey, miner.coldkey)
            if passed and self.miner_service.open_wave_decides_who_holds_the_gpus_of(result, miner.hotkey):
                self.miner_service.count_passed_recheck_in_the_waves_outage_share(result, miner.hotkey)
                with suppress(Exception):
                    await self._end_recheck(pending)
                logger.info(
                    _m(
                        "[express] Passed recheck with other GPUs than published left to the wave's duplicate pass",
                        extra=get_extra_info(extra),
                    )
                )
                return
            failed_recheck_of_the_open_wave = (
                None
                if passed
                else self.miner_service.failed_recheck_the_open_waves_outage_rule_decides(result, miner.hotkey)
            )
            if failed_recheck_of_the_open_wave is not None:
                await self.miner_service.publish_unreachable_early(
                    {
                        "miner_hotkey": miner.hotkey,
                        "miner_coldkey": miner.coldkey,
                        "results": [failed_recheck_of_the_open_wave],
                    },
                    wave_results=self.miner_service.recheck_verdicts.wave_results,
                )
                with suppress(Exception):
                    await self._end_recheck(pending)
                logger.info(
                    _m(
                        "[express] Failed recheck left to the wave's rule for early availability failures",
                        extra=get_extra_info({**extra, "reason_code": result.failure_reason_code}),
                    )
                )
                return
        should_run_first_pass_again = (
            not passed
            and settings.EXPRESS_LANE_FAILED_FIRST_PASS_RETRY_ENABLED
            and pending.failed_runs + 1 < FIRST_PASS_MAX_RUNS
        )
        # One node under the cycle's id: never the miner's batch for that id, the wave's is. Its list is whole, so
        # the outage restore starts from it (review 4510532986: a recheck that cleared a hold).
        await self.miner_service.spec_publisher.publish_machine_specs(
            results,
            miner.hotkey,
            miner.coldkey,
            is_whole_miner_batch=False,
            remember_availability=True,
            is_express_lane_run=True,
        )
        if passed:
            self.miner_service.count_passed_recheck_in_the_waves_outage_share(result, miner.hotkey)
        pending.recheck_deadline = None
        if not should_run_first_pass_again:
            # A failed first pass that runs again keeps the request: the next tick selects it.
            with suppress(Exception):
                await self._end_recheck(pending)
        if should_run_first_pass_again:
            # Not recorded as validated, so the lane runs it again; a wave that lists its miner
            # once the retry is due takes it instead (_LaneOwnedNodes) and its publish records it.
            pending.failed_runs += 1
            pending.not_before = time.monotonic() + FIRST_PASS_FAILED_RETRY_SECONDS
            self._log_published(pending, result, passed, extra, started)
            logger.info(
                _m(
                    "[express] Executor not verified yet, will retry",
                    extra=get_extra_info(
                        {
                            **extra,
                            "reason": FIRST_PASS_FAILED,
                            "failed_runs": pending.failed_runs,
                            "retry_seconds": FIRST_PASS_FAILED_RETRY_SECONDS,
                        }
                    ),
                )
            )
            return
        if not passed:
            # DAH-5723: attempts used up, the cycle owns it. Not recorded as validated, or
            # publish_new_executors_at_pass would skip its wave pass and it would wait for the
            # cycle's end (6-7 min); the cycle's publish records it.
            self._left_to_cycle.add(executor_id)
            self._pending.pop(executor_id, None)
            self._log_published(pending, result, passed, extra, started)
            return
        try:
            await self.redis_service.mark_executors_validated([executor_id])
        except Exception as exc:
            # The result is published; a Redis blip must not run the node again. The cycle
            # owns it from here (its next seed records it), like a node that used up its
            # attempts.
            self._left_to_cycle.add(executor_id)
            logger.error(
                _m(
                    "[express] Published, but could not record the executor as validated; left to the cycle",
                    extra=get_extra_info({**extra, "error": str(exc)}),
                ),
            )
        self._pending.pop(executor_id, None)
        self._log_published(pending, result, passed, extra, started)

    async def _end_recheck(self, pending: _Pending) -> None:
        if not pending.requested:
            return  # review 4523252174: this run selected no request, so one that arrived during it stays
        executor_id = pending.executor.id
        # Redis first: local state goes only once the request is gone or a newer one is confirmed (review 4523252183)
        await self.redis_service.pop_executor_recheck_request(executor_id, pending.recheck_generation)
        self._recheck_runs.pop(executor_id, None)
        self._recheck_pending.pop(executor_id, None)

    def _log_published(
        self,
        pending: _Pending,
        result: JobResult,
        passed: bool,
        extra: dict[str, object],
        started: float,
    ) -> None:
        published_at = datetime.now(UTC)
        registered_at = pending.executor.created_at
        logger.info(
            _m(
                EXPRESS_PUBLISHED_EVENT if passed else EXPRESS_FAILED_EVENT,
                extra=get_extra_info(
                    {
                        **extra,
                        "outcome": "passed" if passed else "failed",
                        "score": result.score,
                        "log_status": result.log_status,
                        "registered_at": registered_at.isoformat() if registered_at else None,
                        "first_seen_at": pending.first_seen_at.isoformat(),
                        "published_at": published_at.isoformat(),
                        "registration_to_publish_s": round(
                            (published_at - registered_at).total_seconds(), 1
                        )
                        if registered_at
                        else None,
                        "first_seen_to_publish_s": round(
                            (published_at - pending.first_seen_at).total_seconds(), 1
                        ),
                        "verification_s": round(time.monotonic() - started, 1),
                    }
                ),
            )
        )

    async def _rollout_explains(self, result: JobResult) -> bool:
        """Whether the rollout grace withholds this failure, as `withhold_rollout_verdicts` does at the cycle end.

        The window the cycle holds decides first. An OUTDATED failure it does not cover asks the registry once (a
        read, never `observe`, so no cycle is counted): a digest other than the window's is a push since the cycle
        started, and the cycle end's own read opens a window on this cycle that withholds it (lio#2389 review)."""
        inputs = self.cycle_inputs()
        if inputs is None or inputs.rollout_window is None or inputs.job_block is None:
            return False
        window = inputs.rollout_window
        if rollout_grace_reason(result, window, inputs.job_block) is not None:
            return True
        if result.failure_reason_code != ExecutorImageMessages.OUTDATED.reason or self.registry_digest is None:
            return False
        held = normalize_sha256_digest(window.digest)
        if held is None:  # the first digest ever seen opens no window at the cycle end either
            return False
        now = normalize_sha256_digest(await self.registry_digest())
        return now is not None and now != held

    def _defer(self, pending: _Pending, reason: str) -> None:
        """Try again after retry_seconds_for(reason), or after max_attempts_for(reason) asks leave
        the executor to the cycle.

        The caller has already counted the attempt.
        """
        extra = {
            "executor_uuid": pending.executor.id,
            "miner_hotkey": pending.miner_hotkey,
            "attempt": pending.attempts,
            "reason": reason,
        }
        if (
            pending.lost_sessions >= SESSION_LOST_MAX_RUNS
            if reason == SESSION_LOST_IN_PORT_CHECK
            else pending.attempts >= max_attempts_for(reason)
        ):
            self._left_to_cycle.add(pending.executor.id)
            self._pending.pop(pending.executor.id, None)
            logger.warning(
                _m("[express] Executor left to the normal cycle", extra=get_extra_info(extra))
            )
            return
        # DAH-8886: the wave left the node to this recheck, so a run the validator itself lost is repeated at once
        validator_lost_the_recheck = reason == SESSION_LOST_IN_PORT_CHECK and pending.is_recheck_of_validated_node
        retry_seconds = 0 if validator_lost_the_recheck else retry_seconds_for(reason)
        pending.runs_again_at_once = validator_lost_the_recheck
        pending.not_before = time.monotonic() + retry_seconds
        logger.info(
            _m(
                "[express] Executor not verified yet, will retry",
                extra=get_extra_info({**extra, "retry_seconds": retry_seconds}),
            )
        )


def retry_seconds_for(reason: str) -> int:
    """How long a deferred executor waits before the lane asks its miner again.

    Validation fast path: a miner that did not list the node yet is asked again once its portal
    snapshot has had time to refresh (EXPRESS_LANE_MINER_SNAPSHOT_RETRY_SECONDS, default 35 s >
    the central miner's 30-s TTL) instead of after RETRY_SECONDS, and max_attempts_for gives that
    reason more asks so the window the lane covers stays at least the serial one (the miner serves
    a stale snapshot while its portal refresh fails, and a blip longer than the window sends the
    node to the wave). Every other reason, and the flag off, keep RETRY_SECONDS and MAX_ATTEMPTS.
    """
    if settings.VALIDATION_FAST_PATH_ENABLED and reason == MINER_DID_NOT_RETURN_EXECUTOR:
        return settings.EXPRESS_LANE_MINER_SNAPSHOT_RETRY_SECONDS
    return RETRY_SECONDS


def max_attempts_for(reason: str) -> int:
    """How many asks a deferred executor gets before the lane leaves it to the cycle (see retry_seconds_for)."""
    if settings.VALIDATION_FAST_PATH_ENABLED and reason == MINER_DID_NOT_RETURN_EXECUTOR:
        return max(MAX_ATTEMPTS, settings.EXPRESS_LANE_MINER_SNAPSHOT_MAX_ATTEMPTS)
    return MAX_ATTEMPTS
